'use strict';

let savedMap = null, savedFootprints = null, savedImage = null, savedBoundaries = null;
let catalogueFeatures = [], savedRun = null, savedLayers = {}, savedOpenSequence = 0;

function initializeSavedMap() {
  byId('saved-map-panel').hidden = false;
  if (!savedMap) {
    savedMap = makeLocalMap('saved-map', 'saved-basemap').setView([0, 0], 2);
    savedMap.on('click', selectFootprintRuns);
  }
  savedMap.invalidateSize();
}
function ringContains(point, ring) {
  let inside = false;
  const {lat, lng} = point;
  for (let i=0, j=ring.length-1; i<ring.length; j=i++) {
    const [x1,y1] = ring[i], [x2,y2] = ring[j];
    if ((y1>lat)!==(y2>lat) && lng < (x2-x1)*(lat-y1)/(y2-y1)+x1) inside = !inside;
  }
  return inside;
}
function polygonContains(point, rings) {
  return ringContains(point, rings[0]) && !rings.slice(1).some(function inHole(ring) {
    return ringContains(point, ring);
  });
}
function featureContains(feature, point) {
  const geometry = feature.geometry;
  if (geometry.type === 'Polygon') return polygonContains(point, geometry.coordinates);
  return geometry.type === 'MultiPolygon' && geometry.coordinates.some(function inPart(polygon) {
    return polygonContains(point, polygon);
  });
}
function runDescription(summary) {
  const parts = [summary.solver_method || 'Unrecorded solver'];
  if (summary.duration_s != null) parts.push(formatRunDuration(summary.duration_s));
  return parts.join(' · ');
}
function formatRunDuration(seconds) {
  if (seconds < 3600) return `${Number(seconds).toLocaleString()} s`;
  return `${Number((seconds/3600).toFixed(4))} h`;
}
function selectFootprintRuns(event) {
  const matches = catalogueFeatures.filter(function coversPoint(feature) {
    return featureContains(feature, event.latlng);
  });
  if (!matches.length) return;
  const container = document.createElement('div');
  container.className = 'footprint-choices';
  container.append(textNode('strong', matches.length === 1 ? 'Completed run' : `${matches.length} runs at this location`));
  for (const {properties} of matches) {
    const button = textNode('button', properties.name+' · '+runDescription(properties));
    button.type = 'button';
    button.onclick = function openFootprint() {
      savedMap.closePopup();
      openSavedRun(properties.directory, true);
    };
    container.append(button);
  }
  L.popup({maxHeight:300}).setLatLng(event.latlng).setContent(container).openOn(savedMap);
}
async function findSavedRuns() {
  try {
    const result = await api('/runs/catalogue', {parent:byId('saved-parent').value});
    catalogueFeatures = result.features;
    initializeSavedMap();
    if (savedFootprints) savedMap.removeLayer(savedFootprints);
    savedFootprints = L.geoJSON(result, {interactive:false,
      style:{color:'#6d4297', weight:2, fillColor:'#a182c0', fillOpacity:0.24}}).addTo(savedMap);
    if (catalogueFeatures.length) savedMap.fitBounds(savedFootprints.getBounds(), {padding:[16,16], maxZoom:17});
    byId('saved-message').textContent = `${catalogueFeatures.length} mapped runs`
      +(catalogueFeatures.length ? ' · click a footprint to choose a run' : '')
      +(result.limited ? ' · search limit reached' : '')
      +(result.skipped ? ` · ${result.skipped} unreadable or incomplete records` : '');
  } catch(error) { byId('saved-message').textContent = error.message; }
}
function savedFile(id, name) {
  return '/runs/file?id='+encodeURIComponent(id)+'&name='+encodeURIComponent(name);
}
function showSavedLayer() {
  const layer = savedLayers[byId('saved-layer').value];
  if (savedImage) { savedMap.removeLayer(savedImage); savedImage = null; }
  if (!layer) return;
  const url = layer.png ? 'data:image/png;base64,'+layer.png : savedFile(savedRun.id, layer.file);
  savedImage = L.imageOverlay(url, layer.bounds, {opacity:0.72}).addTo(savedMap);
  if (savedFootprints) savedFootprints.bringToFront();
  if (savedBoundaries) savedBoundaries.bringToFront();
}
function fillDataList(element, entries) {
  element.replaceChildren();
  for (const [label, value] of entries) {
    if (value == null) continue;
    element.append(textNode('dt', label), textNode('dd', value));
  }
  if (!element.childElementCount) element.append(textNode('dd', 'Unavailable in this run'));
}
function chartNode(tag, attributes, label) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, val] of Object.entries(attributes)) node.setAttribute(key, val);
  if (label != null) node.textContent = label;
  return node;
}
function plotOutlet(hydrograph) {
  const times = hydrograph.time_s || [];
  const lines = [
    [hydrograph.aggregate_boundary_outflow_m3_s || [], '#167d9a'],
    [hydrograph.aggregate_boundary_inflow_m3_s || [], '#c36920']
  ];
  byId('saved-hydrograph').hidden = !times.length || !lines.some(function hasFlow(line) { return line[0].length; });
  if (byId('saved-hydrograph').hidden) return;
  const svg = byId('outlet-chart'), end = times.at(-1);
  let maximum = 0, minimum = 0;
  for (const [values] of lines) for (const value of values) {
    if (value == null) continue;
    maximum = Math.max(maximum, value); minimum = Math.min(minimum, value);
  }
  const spread = maximum - minimum || 1;
  const y = function ordinate(v) { return 199-170*(v-minimum)/spread; };
  svg.replaceChildren(chartNode('path', {d:`M 55 24 V 200 H 480`, fill:'none', stroke:'#56706a'}));
  svg.append(chartNode('text', {x:5,y:20}, formatMapValue(maximum)+' m³/s'));
  if (minimum < 0) svg.append(chartNode('text',{x:5,y:200}, formatMapValue(minimum)));
  svg.append(chartNode('text', {x:55,y:225}, '0 s'), chartNode('text', {x:385,y:225}, formatRunDuration(end)));
  for (const [values, stroke] of lines) {
    const points = [];
    for (let i=0;i<values.length;i++) {
      if (times[i] == null || values[i] == null) continue;
      if (i===0) points.push(`55,${y(values[i])}`);
      else if (values[i-1] != null) points.push(`${55+425*times[i-1]/end},${y(values[i])}`);
      points.push(`${55+425*times[i]/end},${y(values[i])}`);
    }
    svg.append(chartNode('polyline', {points:points.join(' '), fill:'none', stroke, 'stroke-width':2}));
  }
}
function savedNumber(value, unit) {
  return typeof value === 'number' && Number.isFinite(value)
    ? Number(value.toPrecision(6)).toLocaleString(undefined, {maximumSignificantDigits:6}) + (unit ? ' '+unit : '')
    : null;
}
async function openSavedRun(directory, focus) {
  const sequence = ++savedOpenSequence;
  const animation = byId('saved-animation');
  animation.hidden = true;
  animation.removeAttribute('src');
  try {
    const result = await api('/runs/open', {directory});
    if (sequence !== savedOpenSequence) return;
    savedRun = result;
    byId('saved-directory').value = result.summary.directory;
    byId('saved-title').textContent = result.summary.name;
    byId('saved-summary').textContent = runDescription(result.summary);
    const terrainStatus = byId('saved-terrain-status');
    const terrainNote = result.terrain_provenance === 'checksum_verified' ? 'Terrain identity verified by checksum.' : result.terrain_issue;
    terrainStatus.textContent = [terrainNote, result.viewer_issue].filter(Boolean).join(' ');
    terrainStatus.hidden = !terrainStatus.textContent;
    const openViewer = byId('open-3d');
    openViewer.hidden = !result.viewer_available;
    openViewer.textContent = result.recorded_animation ? 'Open 3D animation' : 'Open final 3D snapshot';
    byId('saved-message').textContent = '';
    byId('saved-details').hidden = false;
    savedLayers = {};
    for (const key of ['terrain', 'maximum', 'final']) if (result.maps[key]) savedLayers[key] = result.maps[key];
    const select = byId('saved-layer');
    select.replaceChildren();
    for (const [name, layer] of Object.entries(savedLayers)) select.add(new Option(layer.label, name));
    if (savedBoundaries) { savedMap.removeLayer(savedBoundaries); savedBoundaries = null; }
    if (select.options.length) {
      initializeSavedMap();
      select.value = savedLayers.maximum ? 'maximum' : select.options[0].value;
      if (result.maps.boundaries) savedBoundaries = L.geoJSON(result.maps.boundaries, {style:boundaryStyle,
        onEachFeature:describeBoundary}).addTo(savedMap);
      showSavedLayer();
      savedMap.fitBounds(savedLayers[select.value].bounds, {padding:[15,15], maxZoom:18});
    } else if (savedMap) showSavedLayer();
    byId('inundation-controls').hidden = !result.inundation_available;
    byId('saved-area').textContent = '';
    plotOutlet(result.hydrograph);
    const water = result.balance, metrics = result.runtime, timings = result.runtime_series;
    fillDataList(byId('saved-water'), [
      ['Rain', savedNumber(water.rain?.at(-1),'m³')], ['Infiltration', savedNumber(water.infiltration?.at(-1),'m³')],
      ['Storage', savedNumber(water.storage_m3?.at(-1),'m³')], ['Boundary inflow', savedNumber(water.boundary_inflow?.at(-1),'m³')],
      ['Boundary outflow', savedNumber(water.boundary_outflow?.at(-1),'m³')],
      ...(water.pump_outflow ? [['Pumped out of domain', savedNumber(water.pump_outflow.at(-1),'m³')]] : []),
      ['Residual', savedNumber(water.residual_m3?.at(-1),'m³')]
    ]);
    fillDataList(byId('saved-runtime'), [
      ['Worker wall time', savedNumber(metrics.worker_wall_seconds ?? result.summary.elapsed_s,'s')],
      ['Hydraulic time', savedNumber(metrics.hydraulic_seconds ?? timings.hydraulic_seconds_cumulative?.at(-1),'s')],
      ['Accepted steps', savedNumber(metrics.accepted_steps ?? timings.accepted_steps?.at(-1))]
    ]);
    const downloads = byId('saved-downloads');
    downloads.replaceChildren();
    for (const name of result.files) {
      if (name.endsWith('.png') || name === 'map.json') continue;
      const link = textNode('a', name);
      link.href = savedFile(result.id, name);
      downloads.append(link);
    }
    if (focus) byId('saved-title').scrollIntoView({block:'nearest'});
    if (result.recorded_animation) {
      const url = await savedViewerURL(result.id);
      if (sequence !== savedOpenSequence) return;
      animation.src = url;
      animation.hidden = false;
    }
  } catch(error) {
    if (sequence === savedOpenSequence) byId('saved-message').textContent = error.message;
  }
}
async function savedViewerURL(identifier) {
  const result = await api('/viewer/open', {id:identifier});
  return result.url + (result.local_nz_imagery ? '?nz-imagery=1' : '');
}
async function showInundation() {
  const run = savedRun;
  if (!run || !byId('saved-threshold').reportValidity()) return;
  try {
    const result = await api('/runs/inundation', {id:run.id, threshold_m:Number(byId('saved-threshold').value)});
    if (run !== savedRun) return;
    const select = byId('saved-layer');
    if (!savedLayers.inundation) select.add(new Option('Thresholded inundation', 'inundation'));
    savedLayers.inundation = result.overlay;
    select.value = 'inundation';
    showSavedLayer();
    byId('saved-area').textContent = `${result.area_m2.toLocaleString()} m² · ${result.cells.toLocaleString()} cells`;
  } catch(error) { byId('saved-message').textContent = error.message; }
}
async function openSaved3D() {
  if (!savedRun) return;
  const run = savedRun;
  const tab = window.open('about:blank', '_blank');
  if (tab) tab.opener = null;
  try {
    const url = await savedViewerURL(run.id);
    if (tab) tab.location = url;
    else window.location.assign(url);
  } catch(error) {
    if (tab) tab.close();
    byId('saved-message').textContent = error.message;
  }
}
function initializeResults(parent) {
  byId('saved-parent').value = parent;
  byId('saved-search').onclick = findSavedRuns;
  byId('saved-open').onclick = function openFromField() { openSavedRun(byId('saved-directory').value, true); };
  byId('saved-layer').onchange = showSavedLayer;
  byId('saved-inundation').onclick = showInundation;
  byId('open-3d').onclick = openSaved3D;
}
