import * as THREE from './vendor/three.module.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import { OpenMapLayer } from './open-map.js';

const MINIMUM_COLOUR_DEPTH_M = 0.01;
const REFERENCE_COLOUR_DEPTH_M = 0.05;
const element = (id) => document.getElementById(id);
const state = { index: -1, request: 0, playing: false, frame: null, cache: new Map(), cacheLimit: 6,
  timer: null, ready: false, minimumDisplayedDepth: 0 };
let manifest, renderer, scene, camera, controls, water, terrainCentres, waterCentres, depthAttribute;
let canvasWidth = 1, canvasHeight = 1, modelBounds, terrainColourAttribute, baseTerrainColours, aerialTerrainColours;
let terrainRiserCount = 0;
let mapLayer;
function nearestIndex(times,seconds){let best=0;for(let i=1;i<times.length;i++)if(Math.abs(times[i]-seconds)<Math.abs(times[best]-seconds))best=i;return best;}
function frameAtTime(seconds){return nearestIndex(manifest.frames.map((frame)=>frame.time_s),seconds);}
function diagnosticAtTime(seconds){return nearestIndex(manifest.diagnostics.time_s,seconds);}
function durationSeconds(){return Math.max(manifest.duration_s,1);}

const chartPadding = { left: 34, right: 9, top: 8, bottom: 23 };

async function loadAerialMetadata() {
  try {
    const response=await fetch('./api/imagery');
    if (!response.ok) return;
    const result=await response.json();
    if (result.available) state.aerial=result.metadata;
    else if(result.message)element('aerial-status').textContent=result.message;
  } catch (error) { /* An ordinary static host can still show hillshading. */ }
}
function updateImageryCredit() {
  const credit=element('imagery-credit');
  if (element('terrain-style').value==='osm') {
    credit.hidden=false;
    const link=document.createElement('a');link.href='https://www.openstreetmap.org/copyright';
    link.target='_blank';link.rel='noopener';link.textContent='OpenStreetMap';
    const report=document.createElement('a');report.href='https://www.openstreetmap.org/fixthemap';
    report.target='_blank';report.rel='noopener';report.textContent='Report a map issue';
    credit.replaceChildren('© ',link,' contributors · ',report);
    return;
  }
  const selected=state.aerial && element('terrain-style').value==='aerial';
  credit.hidden=!selected;
  credit.textContent=selected ? state.aerial.attribution : '';
}
function changeTerrain() {
  mapLayer?.disable();
  if (terrainColourAttribute) {
    terrainColourAttribute.array.set(element('terrain-style').value==='aerial' && aerialTerrainColours ? aerialTerrainColours : baseTerrainColours);
    terrainColourAttribute.needsUpdate=true; drawScene();
  }
  if (element('terrain-style').value==='osm') mapLayer?.enable();
  updateImageryCredit();
}

function createBrowserRenderer() {
  try {
    const canvas = document.createElement('canvas');
    const context = canvas.getContext('webgl2', { antialias: true, alpha: true, preserveDrawingBuffer: true });
    if (!context) return false;
    renderer = new THREE.WebGLRenderer({ canvas, context, antialias: true, alpha: true,
      preserveDrawingBuffer: true, reversedDepthBuffer: true, logarithmicDepthBuffer: true });
    return true;
  } catch (error) { return false; }
}
function setLoading(message) {
  if (state.ready && message) { element('loading').hidden = true; return; }
  element('loading').textContent = message;
  element('loading').hidden = !message;
}
function fail(error) {
  console.error(error);
  setLoading('');
  element('fatal').hidden = false;
  element('fatal').textContent = `Unable to open the saved 3D results: ${error.message}. Restart FloodWarp, then reopen this viewer from the completed model. Your saved model results are unchanged; no simulation needs to be rerun.`;
}
async function loadBinary(resource, signal) {
  const response = await fetch(resource.path, { signal });
  if (!response.ok) throw new Error(`HTTP ${response.status} loading ${resource.path}`);
  let buffer = await response.arrayBuffer();
  const magic = new Uint8Array(buffer, 0, Math.min(2, buffer.byteLength));
  if (magic[0] === 0x1f && magic[1] === 0x8b) {
    const stream = new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'));
    buffer = await new Response(stream).arrayBuffer();
  }
  if (buffer.byteLength !== resource.raw_bytes) throw new Error('Unexpected data length');
  const digest = await crypto.subtle.digest('SHA-256', buffer);
  const hash = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('');
  if (hash !== resource.raw_sha256) throw new Error('Display data checksum differs');
  return buffer;
}
function cellGeometry(dx, dy) {
  const x = dx / 2, z = dy / 2;
  const geometry = new THREE.InstancedBufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute([
    -x, 0, z, x, 0, z, -x, 0, -z, x, 0, -z,
  ], 3));
  geometry.setIndex([0, 1, 2, 1, 3, 2]);
  return geometry;
}
function visitTerrainRisers(valid, nx, dx, dy, visit) {
  for (let cell = 0; cell < valid.length; cell++) {
    if (!valid[cell]) continue;
    const first = cell * 3;
    if (cell % nx < nx - 1 && valid[cell + 1] &&
        terrainCentres[first + 1] !== terrainCentres[first + 4]) {
      visit(first, first + 3, 0, dy / 2);
    }
    if (valid[cell + nx] && terrainCentres[first + 1] !== terrainCentres[first + nx * 3 + 1]) {
      visit(first, first + nx * 3, dx / 2, 0);
    }
  }
}
function createTerrainRisers(valid, nx, dx, dy) {
  let count = 0;
  function countRiser() { count++; }
  visitTerrainRisers(valid, nx, dx, dy, countRiser);
  terrainRiserCount = count;
  const positions = new Float32Array(terrainRiserCount * 12);
  const indices = new Uint32Array(terrainRiserCount * 6);
  let index = 0;
  function writeRiser(first, second, offsetX, offsetZ) {
    const x = (terrainCentres[first] + terrainCentres[second]) / 2;
    const z = (terrainCentres[first + 2] + terrainCentres[second + 2]) / 2;
    const low = Math.min(terrainCentres[first + 1], terrainCentres[second + 1]);
    const high = Math.max(terrainCentres[first + 1], terrainCentres[second + 1]);
    const vertex = index * 4;
    positions.set([
      x - offsetX, low, z - offsetZ, x + offsetX, low, z + offsetZ,
      x - offsetX, high, z - offsetZ, x + offsetX, high, z + offsetZ,
    ], index * 12);
    indices.set([vertex, vertex + 1, vertex + 2, vertex + 1, vertex + 3, vertex + 2], index * 6);
    index++;
  }
  visitTerrainRisers(valid, nx, dx, dy, writeRiser);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  return new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({color:0x596752, side:THREE.DoubleSide}));
}
function showWetCells(depth, wet) {
  let count = 0;
  // Frame depths are stored as Float32. Use that precision at the inclusive boundary.
  const minimum = Math.fround(state.minimumDisplayedDepth);
  const centres = waterCentres.array, depths = depthAttribute.array;
  for (let i = 0; i < wet.length; i++) {
    if (!wet[i] || depth[i] < minimum) continue;
    const from = 3 * i, to = 3 * count;
    centres[to] = terrainCentres[from];
    centres[to + 1] = terrainCentres[from + 1];
    centres[to + 2] = terrainCentres[from + 2];
    depths[count++] = depth[i];
  }
  waterCentres.needsUpdate = true;
  depthAttribute.needsUpdate = true;
  water.geometry.instanceCount = count;
  return count;
}
function displayWaterFrame(buffer) {
  const {shape:[rows, columns], dx, dy} = manifest.grid;
  const count = rows * columns;
  const visible = showWetCells(new Float32Array(buffer, 0, count), new Uint8Array(buffer, count * 4, count));
  const minimum = Math.max(manifest.configuration.wet_threshold_m, state.minimumDisplayedDepth);
  element('wet-area-label').textContent = `Wet area ≥ ${minimum} m`;
  const area = visible * dx * dy;
  element('wet-area').textContent = area < 1000
    ? `${area.toLocaleString(undefined, {maximumFractionDigits:3})} m²`
    : `${(area / 1e6).toFixed(3)} km²`;
}
function changeMinimumDisplayedDepth(event) {
  const input = event.target;
  if (!input.reportValidity()) return;
  const minimum = input.value === '' ? 0 : input.valueAsNumber;
  if (minimum === state.minimumDisplayedDepth) return;
  state.minimumDisplayedDepth = minimum;
  const buffer = state.cache.get(state.index);
  if (buffer) {
    displayWaterFrame(buffer);
    drawScene();
  }
}
function setupScene(buffer) {
  const {shape:[ny, nx], dx, dy} = manifest.grid;
  const count = ny * nx;
  terrainCentres = new Float32Array(buffer, 0, count * 3);
  const colours = new Uint8Array(buffer, count * 12, count * 3);
  const valid = new Uint8Array(buffer, count * 15, count);
  // Matching cell tops keep the interpolated height of a dry neighbour
  // from hiding water inside a wet footprint.
  const geometry = cellGeometry(dx, dy);
  geometry.instanceCount = count;
  geometry.setAttribute('cellCenter', new THREE.InstancedBufferAttribute(terrainCentres, 3));
  geometry.setAttribute('cellValid', new THREE.InstancedBufferAttribute(valid, 1));
  baseTerrainColours=colours.slice();
  if (state.aerialBuffer) {
    const rgb=new Uint8Array(state.aerialBuffer,0,count*3), covered=new Uint8Array(state.aerialBuffer,count*3,count);
    aerialTerrainColours=colours.slice();
    for(let i=0;i<count;i++) if(covered[i]) {aerialTerrainColours[i*3]=rgb[i*3];aerialTerrainColours[i*3+1]=rgb[i*3+1];aerialTerrainColours[i*3+2]=rgb[i*3+2];}
  }
  terrainColourAttribute=new THREE.InstancedBufferAttribute(colours,3,true);
  geometry.setAttribute('color',terrainColourAttribute);
  const [low, high] = manifest.elevation_range_m;
  modelBounds = new THREE.Box3(new THREE.Vector3(-nx*dx/2, low, -ny*dy/2),
    new THREE.Vector3(nx*dx/2, high, ny*dy/2)).getBoundingSphere(new THREE.Sphere());
  const terrainMaterial = new THREE.ShaderMaterial({
    uniforms: { mapEnabled:{value:0}, mapTexture:{value:null}, mapTransform:{value:new THREE.Vector4(1,1,0,0)} },
    vertexShader: `#include <common>
      #include <logdepthbuf_pars_vertex>
      attribute vec3 color; attribute vec3 cellCenter; attribute float cellValid;
      attribute vec2 mapUv; varying vec3 vColor; varying vec2 vMapUv;
      void main(){vColor=color;vMapUv=mapUv;
      gl_Position=cellValid>0.5?projectionMatrix*modelViewMatrix*vec4(position+cellCenter,1.0):vec4(2.,2.,2.,1.);
      #include <logdepthbuf_vertex>
      }`,
    fragmentShader: `#include <logdepthbuf_pars_fragment>
      varying vec3 vColor; varying vec2 vMapUv;
      uniform float mapEnabled; uniform sampler2D mapTexture; uniform vec4 mapTransform;
      void main(){vec3 colour=vColor;
      vec2 uv=vMapUv*mapTransform.xy+mapTransform.zw;
      if(mapEnabled>.5 && all(greaterThanEqual(uv,vec2(0.))) && all(lessThanEqual(uv,vec2(1.)))) {
        vec4 tile=texture2D(mapTexture,uv);colour=mix(colour,tile.rgb,tile.a);
      }
      gl_FragColor=vec4(colour,1.0);
      #include <logdepthbuf_fragment>
      }`
  });
  terrainMaterial.defaultAttributeValues.mapUv=[0,0];
  scene = new THREE.Scene();
  const land = new THREE.Mesh(geometry, terrainMaterial);
  land.frustumCulled = false;
  scene.add(land);
  scene.add(createTerrainRisers(valid, nx, dx, dy));
  const waterGeometry = cellGeometry(dx, dy);
  waterCentres = new THREE.InstancedBufferAttribute(new Float32Array(count * 3), 3).setUsage(THREE.DynamicDrawUsage);
  depthAttribute = new THREE.InstancedBufferAttribute(new Float32Array(count), 1).setUsage(THREE.DynamicDrawUsage);
  waterGeometry.setAttribute('cellCenter', waterCentres);
  waterGeometry.setAttribute('depth', depthAttribute);
  waterGeometry.instanceCount = 0;
  const waterMaterial = new THREE.ShaderMaterial({
    uniforms: {
      opacity: { value: Number(element('opacity').value) },
      minimum: { value: MINIMUM_COLOUR_DEPTH_M },
      maximum: { value: Math.max(REFERENCE_COLOUR_DEPTH_M, manifest.configuration.depth_maximum_m) },
    },
    vertexShader: `#include <common>
      #include <logdepthbuf_pars_vertex>
      attribute vec3 cellCenter; attribute float depth; varying float vDepth;
      void main(){vec3 p=position+cellCenter;p.y+=depth;vDepth=depth;gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.0);
      #include <logdepthbuf_vertex>
      }`,
    fragmentShader: `#include <logdepthbuf_pars_fragment>
      varying float vDepth;uniform float opacity;uniform float minimum;uniform float maximum;
      void main(){float t=clamp(log(max(vDepth,minimum)/minimum)/log(maximum/minimum),0.0,1.0);
      vec3 a=vec3(88.,223.,235.)/255.;vec3 b=vec3(43.,173.,224.)/255.;vec3 c=vec3(22.,119.,198.)/255.;vec3 d=vec3(9.,59.,140.)/255.;
      vec3 color=t<1./3.?mix(a,b,t*3.):t<2./3.?mix(b,c,t*3.-1.):mix(c,d,t*3.-2.);gl_FragColor=vec4(color,opacity);
      #include <logdepthbuf_fragment>
      }`,
    transparent: true, depthWrite: false, depthTest: true
  });
  water = new THREE.Mesh(waterGeometry, waterMaterial);
  water.frustumCulled = false;
  scene.add(water);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x000000, 0);
  element('scene').appendChild(renderer.domElement);
  camera = new THREE.PerspectiveCamera(38, 1, 2, 40000);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.12;
  controls.minDistance = Math.max(0.2, Math.min(30, modelBounds.radius * 0.06));
  controls.maxDistance = Math.max(1000,modelBounds.radius*15);
  controls.maxPolarAngle = Math.PI / 2 - 0.025;
  mapLayer=new OpenMapLayer({geometry,material:terrainMaterial,camera,renderer,valid,loadBinary,draw:drawScene,
    status:message=>{element('map-status').textContent=message;}});
  controls.addEventListener('change', () => {drawScene();mapLayer.schedule();});
  resetView(false);
  new ResizeObserver(resizeScene).observe(element('scene'));
  renderer.setAnimationLoop(() => { if (controls.update()) drawScene(); });
  renderer.domElement.addEventListener('webglcontextlost', (event) => { event.preventDefault(); fail(new Error('3D graphics context was lost. Close other GPU-heavy windows and reload this viewer. Saved model results are unchanged.')); });
  resizeScene();
}
function resetView(plan) {
  const elevation = manifest.elevation_range_m;
  const target = new THREE.Vector3(0, elevation[0] + .2 * (elevation[1] - elevation[0]), 0);
  controls.target.copy(target);
  const span=Math.max(manifest.grid.shape[0]*manifest.grid.dy,manifest.grid.shape[1]*manifest.grid.dx,1);
  if(plan)camera.position.copy(target).add(new THREE.Vector3(0,span*1.6,1));
  else camera.position.copy(target).add(new THREE.Vector3(0,.95*span,1.4*span));
  controls.update();
  drawScene();
}
function resizeScene() {
  const rectangle = element('scene').getBoundingClientRect();
  canvasWidth = Math.max(1, rectangle.width); canvasHeight = Math.max(1, rectangle.height);
  renderer.setSize(canvasWidth, canvasHeight);
  camera.aspect = canvasWidth / canvasHeight;
  camera.updateProjectionMatrix();
  drawScene();
  mapLayer?.schedule();
  if (state.frame) drawCharts(state.frame.time_s);
}
function drawScene() {
  const distance = camera.position.distanceTo(modelBounds.center);
  camera.near = Math.max(.1, distance - modelBounds.radius * 1.05);
  camera.far = Math.max(camera.near + 100, distance + modelBounds.radius * 1.05);
  camera.updateProjectionMatrix();
  renderer.render(scene, camera);
  const bearing = Math.atan2(camera.position.x - controls.target.x, camera.position.z - controls.target.z);
  element('north-arrow').style.transform = `rotate(${bearing * 180 / Math.PI}deg)`;
}
function padTime(value) { return String(value).padStart(2, '0'); }
function formatClock(seconds) {
  return [Math.floor(seconds / 3600), Math.floor(seconds % 3600 / 60), Math.floor(seconds % 60)].map(padTime).join(':');
}
function drawChart(id, values, seconds, colour) {
  if(manifest.diagnostics_available===false)return;
  const canvas = element(id), bounds = canvas.getBoundingClientRect(), ratio = Math.min(devicePixelRatio, 2);
  canvas.width = Math.round(bounds.width * ratio); canvas.height = Math.round(bounds.height * ratio);
  const context = canvas.getContext('2d');
  context.scale(ratio, ratio);
  const { left, right, top, bottom } = chartPadding;
  const width = bounds.width - left - right, height = bounds.height - top - bottom;
  const maximum = Math.max(1, ...values) * 1.08, minimum=Math.min(0,...values)*1.08;
  const x = (s) => left + s / durationSeconds() * width;
  const y = (v) => top + height * (1 - (v-minimum) / (maximum-minimum));
  context.fillStyle = '#10212b'; context.fillRect(left, top, width, height);
  context.lineWidth = 1; context.font = '9px system-ui';
  for (let tick = 0; tick <= 3; tick++) {
    const v = minimum+(maximum-minimum)*tick/3, py = y(v);
    context.strokeStyle = '#29414b'; context.beginPath(); context.moveTo(left, py); context.lineTo(left + width, py); context.stroke();
    context.fillStyle = '#91adb9'; context.textAlign = 'right'; context.fillText(v >= 10 ? v.toFixed(0) : v.toFixed(1), left - 6, py + 3);
  }
  for (let hour = 0; hour <= durationSeconds()/3600+.000001; hour += durationSeconds()/3600/6) {
    const px = x(hour * 3600);
    context.strokeStyle = '#203640'; context.beginPath(); context.moveTo(px, top); context.lineTo(px, top + height); context.stroke();
    context.fillStyle = '#91adb9'; context.textAlign = 'center'; context.fillText(`${hour}`, px, top + height + 15);
  }
  const times = manifest.diagnostics.time_s;
  context.beginPath(); context.moveTo(x(0), y(0));
  for (let i = 0; i < values.length; i++) context.lineTo(x(times[i]), y(values[i]));
  context.lineTo(x(durationSeconds()), y(0)); context.closePath(); context.fillStyle = `${colour}18`; context.fill();
  context.beginPath();
  for (let i = 0; i < values.length; i++) { if (!i) context.moveTo(x(times[i]), y(values[i])); else context.lineTo(x(times[i]), y(values[i])); }
  context.strokeStyle = colour; context.lineWidth = 1.5; context.stroke();
  context.strokeStyle = '#f0c67b'; context.lineWidth = 1.3; context.beginPath(); context.moveTo(x(seconds), top); context.lineTo(x(seconds), top + height); context.stroke();
  const selected = values[diagnosticAtTime(seconds)];
  context.beginPath(); context.arc(x(seconds), y(selected), 3, 0, 2 * Math.PI); context.fillStyle = '#f0c67b'; context.fill();
  canvas.setAttribute('aria-valuenow', String(seconds / 3600));
  canvas.setAttribute('aria-valuetext', `${formatClock(seconds)} elapsed`);
}
function drawCharts(seconds) {
  drawChart('hydrograph', manifest.diagnostics.discharge_m3_s, seconds, '#63c7ed');
  drawChart('hyetograph', manifest.diagnostics.rainfall_mm_h, seconds, '#76bdb1');
}
async function selectFrame(index) {
  index = Math.max(0, Math.min(manifest.frames.length - 1, Math.round(index)));
  const request = ++state.request;
  if (state.abort) state.abort.abort();
  if (index === state.index && state.frame) {
    element('time').value = String(index);
    element('hours').value = Number((state.frame.time_s / 3600).toFixed(6));
    setLoading('');
    return true;
  }
  state.abort = new AbortController();
  const record = manifest.frames[index];
  setLoading(`Loading ${formatClock(record.time_s)}…`);
  try {
    let buffer = state.cache.get(index);
    if (!buffer) buffer = await loadBinary(record, state.abort.signal);
    if (request !== state.request) return false;
    state.cache.delete(index); state.cache.set(index, buffer);
    while (state.cache.size > state.cacheLimit) state.cache.delete(state.cache.keys().next().value);
    displayWaterFrame(buffer);
    state.index = index; state.frame = record;
    const second = record.time_s, diagnostic = diagnosticAtTime(second);
    element('clock').textContent = formatClock(second);
    element('time').value = String(index);
    element('hours').value = Number((second / 3600).toFixed(6));
    element('discharge').textContent = manifest.diagnostics_available===false?'Not saved':`${manifest.diagnostics.discharge_m3_s[diagnostic].toFixed(2)} m³/s`;
    element('rainfall').textContent = manifest.diagnostics_available===false?'Not saved':`${manifest.diagnostics.rainfall_mm_h[diagnostic].toFixed(2)} mm/h`;
    element('maximum-depth').textContent = `${record.native_maximum_depth_m.toFixed(3)} m`;
    drawCharts(second); drawScene(); setLoading('');
    element('back').disabled = index === 0; element('forward').disabled = index === manifest.frames.length - 1;
    history.replaceState(null, '', `#t=${second}`);
    return true;
  } catch (error) {
    if (request !== state.request || error.name === 'AbortError') return false;
    pause(); setLoading(''); fail(error); return false;
  }
}
function pause() {
  state.playing = false; clearTimeout(state.timer);
  element('play').textContent = '▶ Play'; element('play').setAttribute('aria-label', 'Play the event');
}
async function playback() {
  if (!state.playing) return;
  if (state.index >= manifest.frames.length - 1) { pause(); return; }
  await selectFrame(state.index + 1);
  if (state.playing) state.timer = setTimeout(playback, 1000 / Number(element('speed').value));
}
function selectUserFrame(index) { pause(); selectFrame(index); }
function bindChart(id) {
  const canvas = element(id);
  function choose(event) {
    const rect = canvas.getBoundingClientRect();
    const fraction = (event.clientX - rect.left - chartPadding.left) / (rect.width - chartPadding.left - chartPadding.right);
    selectUserFrame(frameAtTime(fraction * manifest.duration_s));
  }
  canvas.addEventListener('pointerdown', (event) => { canvas.setPointerCapture(event.pointerId); choose(event); });
  canvas.addEventListener('pointermove', (event) => { if (canvas.hasPointerCapture(event.pointerId)) choose(event); });
  canvas.addEventListener('pointerup', (event) => { if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId); });
  canvas.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') { event.preventDefault(); selectUserFrame(state.index + (event.key === 'ArrowLeft' ? -1 : 1)); }
    if (event.key === 'Home' || event.key === 'End') { event.preventDefault(); selectUserFrame(event.key === 'Home' ? 0 : manifest.frames.length - 1); }
  });
}
function bindControls() {
  element('time').max = manifest.frames.length - 1;
  element('time').addEventListener('input', (event) => selectUserFrame(Number(event.target.value)));
  element('hours').addEventListener('change', (event) => { const hour = Number(event.target.value); if (Number.isFinite(hour)) selectUserFrame(frameAtTime(hour * 3600)); });
  element('back').addEventListener('click', () => selectUserFrame(state.index - 1));
  element('forward').addEventListener('click', () => selectUserFrame(state.index + 1));
  element('start').addEventListener('click', () => selectUserFrame(0));
  element('end').addEventListener('click', () => selectUserFrame(manifest.frames.length - 1));
  element('discharge-peak').addEventListener('click', () => selectUserFrame(manifest.initial_frame));
  element('inundation-peak').addEventListener('click', () => selectUserFrame(manifest.peak_inundation_frame));
  element('play').addEventListener('click', () => { if (state.playing) pause(); else { state.playing = true; element('play').textContent = 'Ⅱ Pause'; element('play').setAttribute('aria-label', 'Pause the event'); if (state.index === manifest.frames.length - 1) selectFrame(0).then(playback); else playback(); } });
  element('reset').addEventListener('click', () => resetView(false));
  element('overhead').addEventListener('click', () => resetView(true));
  const zoom = (factor) => { camera.position.sub(controls.target).multiplyScalar(factor).add(controls.target); controls.update(); drawScene(); };
  element('zoom-in').addEventListener('click', () => zoom(.8)); element('zoom-out').addEventListener('click', () => zoom(1.25));
  element('opacity').addEventListener('input', (event) => { water.material.uniforms.opacity.value = Number(event.target.value); drawScene(); });
  element('minimum-displayed-depth').addEventListener('input', changeMinimumDisplayedDepth);
  element('fullscreen').addEventListener('click', async () => { try { if (document.fullscreenElement) await document.exitFullscreen(); else await document.documentElement.requestFullscreen(); } catch (error) { console.warn(error); } });
  element('terrain-style').querySelector('[value="aerial"]').disabled=!state.aerial;
  element('terrain-style').value='hillshade';
  element('terrain-style').addEventListener('change',changeTerrain);
  updateImageryCredit();
  element('refresh-aerial').addEventListener('click',refreshLocalAerial);
  bindChart('hydrograph'); bindChart('hyetograph');
}
function setupLegend() {
  const minimum = water.material.uniforms.minimum.value;
  const maximum = water.material.uniforms.maximum.value;
  function withinScale(value) { return value > minimum && value < maximum; }
  const values = [minimum, ...[REFERENCE_COLOUR_DEPTH_M, 0.1, 1].filter(withinScale), maximum];
  const container = document.querySelector('.legend-ticks');
  container.replaceChildren();
  values.forEach((value, index) => {
    const tick = document.createElement('span');
    tick.textContent = String(value);
    tick.style.left = `${100 * Math.log(value / minimum) / Math.log(maximum / minimum)}%`;
    tick.style.transform = index === 0 ? 'none' : index === values.length - 1 ? 'translateX(-100%)' : 'translateX(-50%)';
    container.appendChild(tick);
  });
}

async function start() {
  let response;
  try{response=await fetch('./data/manifest.json');}catch(error){throw new Error('The local server did not return the saved animation manifest ('+error.message+')');}
  if(!response.ok)throw new Error('Saved animation manifest request failed: HTTP '+response.status);
  manifest = await response.json();
  document.title=manifest.title+' · FloodWarp 3D';
  document.querySelector('.project-label').textContent=manifest.title;
  const terrainNote = manifest.terrain_provenance === 'checksum_verified' ?
    'Terrain identity verified by checksum.' : manifest.terrain_warning;
  document.querySelector('.scene-heading p').textContent =
    [manifest.interpretation, manifest.animation_issue, terrainNote].filter(Boolean).join(' ');
  element('viewer-charts').hidden = manifest.diagnostics_available === false;
  element('event-duration').textContent = formatClock(manifest.duration_s);
  element('hours').max=manifest.duration_s/3600;
  for(const id of ['hydrograph','hyetograph'])element(id).setAttribute('aria-valuemax',String(manifest.duration_s/3600));
  const snapshot = manifest.frames.length === 1;
  element('sample-label').textContent = snapshot ? 'Final snapshot · one saved state' : 'Saved instantaneous depths';
  document.querySelector('.status-dot').textContent = manifest.solver_method || 'Saved results';
  element('aerial-controls').hidden = !new URLSearchParams(location.search).has('nz-imagery');
  element('grid-description').textContent=manifest.grid.shape.join(' × ')+' grid · '+manifest.grid.active_cells.toLocaleString()+' active cells · '+manifest.grid.dx+' m resolution.';
  element('datum-description').textContent=manifest.crs+' · '+manifest.vertical_datum+'.';
  for (const id of ['play','speed','time','hours','start','discharge-peak','inundation-peak','end']) element(id).disabled = snapshot;
  await loadAerialMetadata();
  if (createBrowserRenderer()) {
    if (state.aerial) state.aerialBuffer=await loadBinary(state.aerial.resource);
    const terrain = await loadBinary(manifest.terrain);
    setupScene(terrain);
  } else throw new Error('This 3D viewer requires WebGL2. Enable browser hardware acceleration or use a WebGL2-capable browser; no simulation has been started.');
  bindControls(); setupLegend();
  element('precision').textContent = `Measured maximum browser depth rounding: ${manifest.maximum_display_depth_error_m.toExponential(2)} m. Native FP64 wet/dry classification is preserved.`;
  element('data-credit').textContent = manifest.attribution;
  const bookmark = new URLSearchParams(location.hash.slice(1)).get('t');
  const initial = bookmark !== null && Number.isFinite(Number(bookmark)) ? frameAtTime(Number(bookmark)) : manifest.initial_frame;
  if (!await selectFrame(initial)) throw new Error('Initial result could not be loaded');
  state.ready = true;
  document.documentElement.dataset.viewerReady = 'true';
  window.addEventListener('pagehide', () => mapLayer?.disable());
  // Read-only diagnostics support repeatable browser QA without exposing solver actions.
  window.floodwarpViewer = {inspect: inspectViewer};
}
function inspectViewer() {
  const footprint = water.geometry.attributes.position.array;
  const cellArea = (footprint[3] - footprint[0]) * (footprint[2] - footprint[8]);
  return {ready:state.ready, index:state.index, time_s:state.frame?.time_s, backend:'webgl',
    wet_triangles:water.geometry.instanceCount * 2, wet_cells:water.geometry.instanceCount,
    terrain_risers:terrainRiserCount,
    wet_area_m2:water.geometry.instanceCount * cellArea,
    cached_frames:state.cache.size, camera:camera.position.toArray(), target:controls.target.toArray(),
    rendered_frames:renderer.info.render.frame,
    depth_buffer:renderer.capabilities.reversedDepthBuffer ? 'reversed' : 'logarithmic'};
}
function inspectViewerMap() { return mapLayer?.inspect(); }
function exposeMapDiagnostics() { window.floodwarpViewer.inspectMap = inspectViewerMap; }
start().then(exposeMapDiagnostics).catch(fail);

async function refreshLocalAerial(){
  const button=element('refresh-aerial');button.disabled=true;
  element('aerial-status').textContent='Preparing local imagery for this model. This does not run the hydraulic solver.';
  try{
    const bootstrap=await fetch('/bootstrap');if(!bootstrap.ok)throw new Error('Local app unavailable');const session=await bootstrap.json();
    const identifier=location.pathname.split('/')[2];
    const response=await fetch('/viewer/aerial',{method:'POST',headers:{'Content-Type':'application/json','X-FloodWarp-Token':session.token},body:JSON.stringify({viewer_id:identifier,resolution_m:Number(element('aerial-detail').value)})});
    const result=await response.json();if(!response.ok)throw new Error(result.error||'Imagery download failed');
    if(!result.available)throw new Error(result.message||'Imagery coverage unavailable');
    state.aerial=result.metadata;
    const buffer=await loadBinary(state.aerial.resource),count=manifest.grid.shape[0]*manifest.grid.shape[1];
    const rgb=new Uint8Array(buffer,0,count*3),covered=new Uint8Array(buffer,count*3,count);
    aerialTerrainColours=baseTerrainColours.slice();
    for(let i=0;i<count;i++)if(covered[i]){aerialTerrainColours[i*3]=rgb[i*3];aerialTerrainColours[i*3+1]=rgb[i*3+1];aerialTerrainColours[i*3+2]=rgb[i*3+2];}
    element('terrain-style').querySelector('[value="aerial"]').disabled=false;
    element('terrain-style').value='aerial';changeTerrain();
    element('aerial-status').textContent='Local imagery ready · '+(100*state.aerial.active_domain_coverage_fraction).toFixed(1)+'% active-area coverage. Uncovered areas retain hillshade.';
  }catch(error){element('aerial-status').textContent=error.message;}
  finally{button.disabled=false;}
}
