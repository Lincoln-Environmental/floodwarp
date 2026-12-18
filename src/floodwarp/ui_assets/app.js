'use strict';
let token = '', pickerTarget = '', browseDirectory = '', busy = false, ordinaryDefaults = null, exampleInputs = null;
let currentReview = null, reviewRevision = 0, reviewSource = null, displayedResult = '', workerRunning = false;
let activeOutput = '', stopPending = false, progressRevision = 0;
function byId(id) { return document.getElementById(id); }
const numeric = ['duration_s', 'manning_n', 'infiltration_mm_h', 'interval_s', 'checkpoint_interval_s'];
function config() {
  const data = Object.fromEntries(new FormData(byId('run-form')));
  for (const name of numeric) data[name] = Number(data[name]);
  data.record_frames = byId('record_frames').checked;
  data.animation_interval_s = data.record_frames && data.animation_interval_s ? Number(data.animation_interval_s) : null;
  return data;
}
async function api(path, data) {
  const options = data === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json','X-FloodWarp-Token':token},body:JSON.stringify(data)};
  const response = await fetch(path, options), result = await response.json();
  if (!response.ok) throw new Error(result.error || response.statusText);
  return result;
}
const animationFields = {
  manual: {toggle:'record_frames', interval:'animation_interval_s', section:'animation-field', diagnostic:'interval_s'},
  nz: {toggle:'nz-record-frames', interval:'nz-animation-interval', section:'nz-animation-field', diagnostic:'nz-interval'}
};
function animationControls(source) {
  const fields = animationFields[source];
  return {toggle:byId(fields.toggle), interval:byId(fields.interval),
    section:byId(fields.section), diagnostic:byId(fields.diagnostic)};
}
function updateAnimationVisibility(source) {
  const {toggle, interval, section} = animationControls(source);
  section.hidden = !toggle.checked;
  interval.disabled = !toggle.checked;
}
function animationInputSource(field) {
  for (const [source, fields] of Object.entries(animationFields)) {
    if (field.id === fields.toggle || field.id === fields.interval) return source;
  }
  return null;
}
function copyAnimationControls(source) {
  const target = source === 'manual' ? 'nz' : 'manual';
  const from = animationControls(source), to = animationControls(target);
  to.toggle.checked = from.toggle.checked;
  to.interval.value = from.interval.value;
  updateAnimationVisibility(source);
  updateAnimationVisibility(target);
}
function changeAnimationControls(source) {
  copyAnimationControls(source);
  if (reviewSource) invalidateReview(reviewSource);
}
function matchesReviewedAnimation(reviewed, source) {
  const {toggle, interval, diagnostic} = animationControls(source);
  return toggle.checked === reviewed.record_frames &&
    (!toggle.checked || Number(interval.value || diagnostic.value) === reviewed.animation_interval_s);
}
function visibility() {
  byId('domain-field').hidden = byId('domain_mode').value === 'all';
  byId('multiplier-field').hidden = byId('distribution').value !== 'map';
  const roughness=byId('roughness_mode').value, infiltration=byId('infiltration_mode').value;
  byId('roughness-uniform').hidden=roughness!=='uniform'; byId('manning_n').required=roughness==='uniform';
  byId('roughness-map-field').hidden=roughness!=='map';
  byId('infiltration-uniform').hidden=infiltration!=='uniform'; byId('infiltration_mm_h').required=infiltration==='uniform';
  byId('infiltration-map-field').hidden=infiltration!=='map';
  byId('exponential-fields').hidden=infiltration!=='exponential';
  byId('infiltration-units-field').hidden=infiltration==='uniform';
  byId('boundary-file-field').hidden=byId('boundary').value!=='custom';
  updateAnimationVisibility('manual');
}
function textNode(tag, text) { const node = document.createElement(tag); node.textContent = text; return node; }
function chart(summary) {
  const svg = byId('rain-chart'), times = (summary.rainfall_preview_times_s || summary.rainfall_times_s).map(function hours(t) { return t/3600; }), rates = (summary.rainfall_preview_rates_m_s || summary.rainfall_rates_m_s).map(function millimetresPerHour(r) { return r*3.6e6; });
  svg.replaceChildren();
  const peak = Math.max(...rates, 1), duration = times[times.length-1];
  const line = document.createElementNS('http://www.w3.org/2000/svg','polyline');
  line.setAttribute('points', times.map(function chartPoint(t,i) { return `${45+430*t/duration},${220-190*rates[i]/peak}`; }).join(' '));
  line.setAttribute('fill','none'); line.setAttribute('stroke','#08796e'); line.setAttribute('stroke-width','3'); svg.append(line);
  for (const [x,y,text] of [[5,20,`${peak.toPrecision(3)} mm/h`],[45,245,'0 h'],[380,245,`${duration.toPrecision(3)} h`],[5,222,'0']]) {
    const label = document.createElementNS('http://www.w3.org/2000/svg','text'); label.setAttribute('x',x); label.setAttribute('y',y); label.setAttribute('font-size','13'); label.textContent=text; svg.append(label);
  }
  byId('rain-label').textContent = summary.rainfall+' · Scaling multiplier: ' + summary.multiplier_range.map(formatMapValue).join(' to ');
}
function stageChart(svg, times, levels, range) {
  const [minimum, maximum] = range;
  const spread = maximum - minimum || 1;
  const end = times.at(-1);
  const points = times.map(function point(time, index) {
    return `${68+408*time/end},${200-174*(levels[index]-minimum)/spread}`;
  }).join(' ');
  svg.append(chartNode('path', {d:'M 68 26 V 200 H 476', fill:'none', stroke:'#56706a'}),
    chartNode('polyline', {points, fill:'none', stroke:'#0089a6', 'stroke-width':2}),
    chartNode('text', {x:5,y:22}, formatMapValue(maximum)+' m'),
    chartNode('text', {x:5,y:204}, formatMapValue(minimum)+' m'),
    chartNode('text', {x:68,y:226}, '0 s'),
    chartNode('text', {x:380,y:226}, formatRunDuration(end)));
}
function reviewStages(summary, context) {
  const panel = byId('stage-review'), content = byId('stage-forcing');
  const conditions = summary.stage_conditions || [];
  panel.hidden = !conditions.length;
  content.replaceChildren();
  for (const condition of conditions) {
    const {axis, faces, kind, range_m, source, vertical_datum} = condition;
    const entry = document.createElement('div');
    const timeVarying = kind === 'time_varying';
    const label = timeVarying ? 'Time-varying stage' : 'Constant stage';
    const levels = range_m[0] === range_m[1] ? formatMapValue(range_m[0]) : range_m.map(formatMapValue).join(' to ');
    entry.append(textNode('h4', `${label} · ${axis}`),
      textNode('p', `${faces} prescribed ${faces === 1 ? 'face' : 'faces'} on ${axis} · ${levels} m · ${vertical_datum}`),
      textNode('small', (timeVarying ? 'Stage series file: ' : 'Boundary faces file: ')+source.path));
    if (timeVarying) {
      const upstream = context?.coastal_boundary?.source;
      if (upstream?.path && upstream.path !== source.path) entry.append(textNode('small', 'Preparation source: '+upstream.path));
      const svg = chartNode('svg', {viewBox:'0 0 500 240', role:'img', 'aria-label':`${axis} prescribed water level over time`});
      stageChart(svg, ...summary.stage_series[axis], range_m);
      entry.append(svg);
    }
    content.append(entry);
  }
}
function beginReview(source) {
  reviewSource = source;
  currentReview = null;
  byId('run').disabled = true;
  byId('review').hidden = true;
  return ++reviewRevision;
}
function isCurrentReview(revision) { return revision === reviewRevision; }
function review(result, revision, focus=false, signature=null) {
  if (!isCurrentReview(revision)) return false;
  const s = result.summary;
  currentReview = {id:result.review_id, signature,
    animation:{record_frames:s.record_frames, animation_interval_s:s.animation_interval_s}};
  byId('run').disabled = busy || workerRunning;
  byId('launch-message').textContent = '';
  byId('review').hidden = false;
  byId('review-animation').textContent = s.record_frames ?
    `3D recording on · a depth frame every ${s.animation_interval_s} s, including the initial and final states.` :
    '3D recording off · the viewer will show the final depth only.';
  const roughness=s.roughness_mode==='map'?'spatial Manning n '+s.roughness_range.map(formatMapValue).join('–'):'Manning n '+s.manning_n;
  const infiltration=s.infiltration_mode==='exponential'?'spatial exponential infiltration (f0/fd/k)':s.infiltration_mode==='map'?'spatial constant infiltration '+s.infiltration_range_mm_h.map(formatMapValue).join('–')+' mm/h':'constant infiltration '+s.infiltration_mm_h+' mm/h';
  const boundary=s.boundary==='free'?'FREE exterior':s.boundary==='closed'?'Closed':'Explicit faces';
  const mixedOperators = [];
  if (s.precision.manning_depth_power === 'float32') mixedOperators.push('FP32 Manning depth power');
  if (s.precision.face_flux === 'fp32_wet') mixedOperators.push('FP32 wet-face arithmetic');
  if (s.precision.predictor === 'fp32_advection') mixedOperators.push('FP32 velocity slopes and predictor advection');
  const arithmetic = mixedOperators.length ? mixedOperators.join(' · ') : 'FP64 arithmetic';
  byId('summary').textContent = `${s.solver}${s.limiter ? ' · '+s.limiter : ''} · FP64 state · ${arithmetic} · ${s.execution} · resolved device ${s.device} · ${boundary} (${s.free_faces} FREE, ${s.stage_faces} stage faces) · ${roughness} · ${infiltration} · ${s.active_cells.toLocaleString()} active cells · ${s.cell_size_m.join(' × ')} m · ${s.duration_s} s · ${s.numerical_profile} · CFL ${s.numerical_defaults.cfl} · dt ${s.numerical_defaults.minimum_dt_s}–${s.numerical_defaults.maximum_dt_s} s · ${s.numerical_defaults.stage_boundary_momentum}`;
  if (s.numerical_defaults.bed_reconstruction) {
    const settings = s.numerical_defaults;
    const cfl = settings.cfl_depth_bound === 'trace_envelope' ? (settings.cfl_trace_revision === 1 ? 'endpoint trace CFL' : 'dry-fan trace CFL') : 'historical CFL depth bound';
    byId('summary').textContent += ` · ${settings.bed_reconstruction} bed · ${cfl}`;
  }
  if (s.cuda_graph) byId('summary').textContent += ' · CUDA graph';
  if (s.stage_range_m) byId('summary').textContent += ' · absolute stage '+s.stage_range_m.map(formatMapValue).join('–')+' m '+s.vertical_datum;
  if (s.exponential_ranges) byId('summary').textContent += ' · f0 '+s.exponential_ranges.f0.map(formatMapValue).join('–')+' m/s · fd '+s.exponential_ranges.fd.map(formatMapValue).join('–')+' m · k '+s.exponential_ranges.conductivity.map(formatMapValue).join('–')+' m/s';
  const settings = s.numerical_defaults;
  const faces = result.boundary_geojson.counts;
  const context = result.preparation_context;
  const nz = context?.nz_execution;
  const resources = context?.resource_estimate;
  fillDataList(byId('review-settings'), [
    ['Solver',s.solver], ['Limiter',s.limiter], ['Device',s.device], ['Execution',s.execution],
    ['CFL',settings.cfl], ['Dry depth',settings.dry_depth_m+' m'], ['Gravity',settings.gravity_m_s2+' m/s²'],
    ['Bed',settings.bed_reconstruction], ['Trace revision',settings.cfl_trace_revision],
    ['Thin-film flux revision',settings.thin_film_flux_revision],
    ['Terrain source',s.terrain_source?.source.path],
    ['Elevation variable',s.terrain_source?.variable],
    ['Terrain resampling',s.terrain_source?.resampling === 'nearest' ? 'Nearest neighbour onto selected projected grid' : null],
    ['NoData cells in selected window',s.terrain_source ? s.terrain_source.missing_cells : null],
    ['Source coverage',s.terrain_source?.extends_outside_source ? 'Part of the selection lies outside the DEM' : null],
    ['Rainfall duration',nz ? formatRunDuration(nz.rainfall_duration_s) : null],
    ['Recession',nz ? formatRunDuration(nz.recession_s) : null],
    ['NZ preparation identity',context?.provenance_status],
    ['Routing DEM',nz?.routing_resolution_m ? nz.routing_resolution_m+' m' : null],
    ['Diagnostic interval',s.interval_s+' s'],
    ['Checkpoint interval',s.checkpoint_interval_s ? s.checkpoint_interval_s+' s' : 'Every diagnostic'],
    ['Solver memory estimate',resources ? (resources.memory_bytes/1024**2).toFixed(0)+' MiB · '+resources.memory_basis : null],
    ['Runtime',resources?.runtime_note],
    ['Animation arrays before compression',resources?.animation_frames ?
      `${resources.animation_frames} frames · ${(resources.animation_uncompressed_array_bytes/1024**2).toFixed(1)} MiB` : null],
    ['Circular culverts',s.culverts?.length],
    ['Pump stations',s.pumps?.length],
    ['Boundary faces',`${faces.closed} closed · ${faces.free} FREE · ${faces.stage} stage`],
    ['Stage time series',Object.keys(s.stage_series || {}).join(', ') || null]
  ]);
  byId('review-context').hidden = !context;
  byId('review-provenance').textContent = context ? JSON.stringify(context, null, 2) : '';
  chart(s); reviewStages(s, context); showTerrainMap(result);
  if (focus) byId('review').scrollIntoView({block:'start'});
  return true;
}
async function validate(submitted, revision) {
  if (submitted instanceof Event) submitted.preventDefault();
  if (!byId('run-form').reportValidity()) return;
  if (revision === undefined) revision = beginReview('manual');
  const form = config(), signature = JSON.stringify(form);
  const values = submitted instanceof Event || submitted === undefined ? form : submitted;
  byId('message').textContent = 'Validating local inputs…';
  try {
    const result = await api('/validate', values);
    if (!isCurrentReview(revision)) return;
    if (signature !== JSON.stringify(config())) {
      invalidateManualReview();
      return;
    }
    review(result, revision, true, signature);
    byId('message').textContent = 'Inputs ready for review.';
    return result;
  } catch(error) {
    if (isCurrentReview(revision)) byId('message').textContent = error.message;
  }
}
async function start(event) {
  event.preventDefault();
  if (busy || !currentReview) return;
  if (!matchesReviewedAnimation(currentReview.animation, reviewSource)) {
    invalidateReview(reviewSource);
    return;
  }
  if (reviewSource === 'manual' && currentReview.signature !== JSON.stringify(config())) {
    invalidateManualReview();
    return;
  }
  busy = true; byId('run').disabled = true;
  try {
    await api('/run-reviewed', {review_id:currentReview.id});
    byId('launch-message').textContent = 'Simulation started.';
    await refresh();
  } catch(error) { byId('launch-message').textContent = error.message; }
  finally { busy = false; }
}
async function stopRun() {
  if (stopPending || !activeOutput || byId('stop-run').disabled) return;
  stopPending = true;
  byId('stop-run').disabled = true;
  byId('stop-message').textContent = '';
  try {
    await api('/stop', {output:activeOutput});
  } catch(error) { byId('stop-message').textContent = error.message; }
  finally {
    stopPending = false;
    await refresh();
  }
}
async function refresh() {
  const revision = ++progressRevision;
  try {
    const s = await api('/status');
    if (revision !== progressRevision) return;
    workerRunning = s.state === 'running' || s.state === 'stopping';
    byId('run').disabled = busy || workerRunning || !currentReview;
    if (activeOutput !== (s.output || '')) byId('stop-message').textContent = '';
    activeOutput = s.output || '';
    byId('stop-run').hidden = !s.can_stop && s.state !== 'stopping';
    byId('stop-run').disabled = stopPending || !s.can_stop;
    if (s.state === 'idle') return;
    byId('progress').hidden = false;
    byId('state').textContent = s.state.charAt(0).toUpperCase()+s.state.slice(1);
    byId('bar').max = s.end_time_s; byId('bar').value = s.time_s;
    byId('timing').textContent = `Simulated ${s.time_s} / ${s.end_time_s} s · elapsed ${s.elapsed_s.toFixed(1)} s`;
    const m=s.metrics;
    byId('run-metrics').textContent=m ? `${Number(m.accepted_steps).toLocaleString()} accepted steps · hydraulic ${m.hydraulic_seconds.toFixed(3)} s · worker wall ${m.worker_wall_seconds.toFixed(3)} s` + (m.dt_mean_s===null?'':` · dt min/mean/max ${m.dt_min_s.toPrecision(5)} / ${m.dt_mean_s.toPrecision(5)} / ${m.dt_max_s.toPrecision(5)} s`) : '';
    byId('output').textContent = s.output;
    byId('run-error').textContent = s.error || '';
    byId('downloads').replaceChildren();
    for (const name of s.files || []) {
      if (name === 'status.json' || name === 'request.json' || name.endsWith('.png')) continue;
      const link = textNode('a',name); link.href = '/result?name='+encodeURIComponent(name); byId('downloads').append(link);
    }
    byId('maximum-preview').hidden = s.state !== 'completed';
    if (s.state === 'completed' && byId('maximum-preview').dataset.run !== s.output) {byId('maximum-preview').src = '/result?name=maximum_depth.png'; byId('maximum-preview').dataset.run=s.output;}
    if (s.state === 'running') byId('maximum-preview').removeAttribute('src');
    if (s.state === 'completed' && displayedResult !== s.output) {
      displayedResult = s.output;
      await openSavedRun(s.output, false);
    }
  } catch(error) {
    if (revision === progressRevision) byId('message').textContent = 'Progress unavailable: '+error.message;
  }
}
async function browse(path) {
  try {
    const result = await api('/browse',{path}); browseDirectory=result.path;
    byId('browse-path').value=result.path; byId('entries').replaceChildren(); byId('browse-error').textContent='';
    const parent=textNode('button','↰ Parent directory'); parent.onclick=function parentDirectory() { browse(result.parent); }; byId('entries').append(parent);
    for (const entry of result.entries) {
      const button=textNode('button',(entry.directory?'▸ ':'')+entry.name);
      button.onclick=function selectPath() { if(entry.directory) browse(entry.path); else choosePath(entry.path); };
      byId('entries').append(button);
    }
  } catch(error) {byId('browse-error').textContent=error.message;}
}
function choosePath(path) {
  const target = byId(pickerTarget);
  target.value = path;
  target.dispatchEvent(new Event('input', {bubbles:true}));
  target.dispatchEvent(new Event('change', {bubbles:true}));
  byId('picker').close();
}
function setForm(values, preserveAnimation=false) {
  for (const [name,value] of Object.entries(values)) {
    if (preserveAnimation && (name === 'record_frames' || name === 'animation_interval_s')) continue;
    const field = byId(name);
    if (!field) continue;
    if (field.type === 'checkbox') field.checked = Boolean(value);
    else field.value = value;
  }
  visibility();
}
function loadSmallExample() {
  const parent=byId('output_parent').value;
  setForm(ordinaryDefaults, true); setForm(exampleInputs);
  byId('output_parent').value=parent; byId('domain_mode').value='raster';
  invalidateManualReview();
  visibility(); byId('preset-message').textContent='Small synthetic control loaded · 120 s.';
}
async function loadOrton() {
  const revision = beginReview('manual');
  const resolution = Number(byId('orton-resolution').value);
  byId('preset-message').textContent='Checking original inputs and preparing the full-domain setup…';
  try {
    const result=await api('/preset/orton',{directory:byId('orton_directory').value,
      output_parent:byId('output_parent').value, resolution_m:resolution});
    if (!isCurrentReview(revision)) return;
    setForm(result.config, true);
    const {record_frames, animation_interval_s} = config();
    if (!await validate({...result.config, record_frames, animation_interval_s}, revision) || !isCurrentReview(revision)) return;
    byId('preset-message').textContent='Orton Bradley '+resolution+' m grid loaded · '+result.manifest.active_cells.toLocaleString()+' active cells · '+result.manifest.coastal_stage_faces+' explicit coastal contacts · 72-hour event.';
  } catch(error) {
    if (isCurrentReview(revision)) byId('preset-message').textContent=error.message;
  }
}
function changeOrtonResolution() {
  invalidateManualReview();
  byId('preset-message').textContent = 'Load the Orton Bradley setup to review the selected grid.';
}
function invalidateReview(source) {
  if (reviewSource !== source) return;
  beginReview(source);
  const message = source === 'nz' ? 'nz-message' : 'message';
  byId(message).textContent = 'Inputs changed. Review the updated inputs before launching.';
}
function invalidateManualReview(event) {
  if (event && animationInputSource(event.target)) {
    changeAnimationControls('manual');
    return;
  }
  if (!event?.target.closest('#map-area-setup')) invalidateReview('manual');
}
async function init() {
  try {
    const b=await api('/bootstrap'); token=b.token; browseDirectory=b.directory; ordinaryDefaults=b.ordinary_defaults; exampleInputs=b.example;
    byId('orton_directory').value=b.orton_directory;
    const ortonResolution = byId('orton-resolution');
    const resolutions = b.orton_catalog.hydraulic_resolutions_m;
    for (const metres of resolutions || [5]) ortonResolution.add(new Option(metres + ' m', metres));
    ortonResolution.value = b.orton_resolution_m ?? ortonResolution.options[0].value;
    ortonResolution.disabled = !resolutions;
    ortonResolution.addEventListener('input', changeOrtonResolution);
    setForm(b.defaults);
    for (const device of b.devices) {const option=textNode('option',device); option.value=device; byId('device').append(option);}
    byId('device').value = b.defaults.device;
    initializeResults(b.ordinary_defaults.output_parent);
    initializeNZ(b);
    copyAnimationControls('manual');
    if (b.map_area_available) initializeArea();
    byId('example').onclick=loadSmallExample; byId('orton').onclick=loadOrton;
    for(const name of ['domain_mode','distribution','roughness_mode','infiltration_mode','boundary','record_frames']) byId(name).onchange=visibility;
    byId('run-form').onsubmit=validate; byId('run').onclick=start;
    byId('stop-run').onclick=stopRun;
    byId('orton_directory').addEventListener('input', invalidateManualReview);
    byId('run-form').addEventListener('input', invalidateManualReview);
    for(const button of document.querySelectorAll('[data-browse]')) button.onclick=function openPicker() {pickerTarget=button.dataset.browse; byId('choose-directory').hidden=!['output_parent','orton_directory','saved-parent','saved-directory','nz-root','nz-output','nz-prepared'].includes(pickerTarget); byId('picker').showModal(); browse(byId(pickerTarget).value || browseDirectory);};
    byId('browse-go').onclick=function goToPath() { browse(byId('browse-path').value); };
    byId('choose-directory').onclick=function chooseDirectory() { choosePath(browseDirectory); };
    byId('close-picker').onclick=function closePicker() { byId('picker').close(); };
    visibility(); await refresh();
    byId('controls').disabled=false; setInterval(refresh,1500);
  } catch(error) {byId('message').textContent=error.message;}
}
init();
