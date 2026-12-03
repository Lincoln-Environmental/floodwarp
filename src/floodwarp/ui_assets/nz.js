'use strict';

let nzMap = null, nzDataset = null, nzSelection = null, nzAccepted = false;
let nzDomain = null, nzMarkers = null, nzDrawing = null, nzBusy = false, nzDelineated = false;
let nzRevision = 0, nzJob = null;

function updateNZControls() {
  const supportedGrid = Boolean(byId('nz-model-resolution').value);
  byId('nz-draw').disabled = nzBusy || !nzDataset || Boolean(nzDrawing);
  byId('nz-finish').disabled = nzBusy || !nzDrawing || nzDrawing.length < 3;
  byId('nz-accept').disabled = nzBusy || !nzSelection?.point || nzAccepted || nzDataset?.source_mode === 'national';
  byId('nz-delineate').disabled = nzBusy || !nzAccepted || !supportedGrid;
  byId('nz-prepare').disabled = nzBusy || !nzDelineated || !supportedGrid;
  byId('nz-load').disabled = nzBusy;
  byId('nz-open-prepared').disabled = nzBusy;
}
function setNZMessage(message) {
  byId('nz-message').textContent = message;
}
function nzExecutionRequest() {
  const record = byId('nz-record-frames').checked;
  const animation = byId('nz-animation-interval');
  const inputs = ['nz-recession', 'nz-interval', 'nz-checkpoint', 'nz-animation-interval'];
  for (const id of inputs) {
    if (!byId(id).reportValidity()) throw new Error('Enter valid NZ execution durations and intervals.');
  }
  return {
    solver_method:byId('nz-solver').value,
    recession_s:Number(byId('nz-recession').value) * 3600,
    interval_s:Number(byId('nz-interval').value),
    checkpoint_interval_s:Number(byId('nz-checkpoint').value),
    record_frames:record,
    animation_interval_s:record && animation.value ? Number(animation.value) : null
  };
}
function currentNZRequest(action) {
  return {
    action, root:nzDataset.root, output_parent:byId('nz-output').value,
    device:byId('nz-device').value, assessment:nzSelection?.polygon ? 'property' : 'stream',
    scope:'hydraulic_aoi', storm_duration_h:Number(byId('nz-duration').value),
    ari_years:Number(byId('nz-ari').value), model_resolution_m:Number(byId('nz-model-resolution').value),
    routing_resolution_m:Number(byId('nz-routing').value),
    snap_radius_m:Number(byId('nz-radius').value), stream_threshold_m2:Number(byId('nz-stream-area').value),
    soil_mode:byId('nz-soil').value, roughness_policy:byId('nz-roughness').value,
    temporal_pattern:byId('nz-profile').value, temporal_region:byId('nz-region').value,
    confirm_datum:byId('nz-datum').checked, coastal_boundary_mode:byId('nz-coast').value,
    coastal_level_m:Number(byId('nz-level').value), coastal_series_source:byId('nz-series').value,
    coastal_stage_datum:'NZVD2016',
    ...((action === 'snap') ? {} : nzExecutionRequest()), ...nzSelection
  };
}
function changeNZInputs() {
  nzRevision++;
  invalidateReview('nz');
}
async function waitForNZTask(action, revision) {
  const request = currentNZRequest(action);
  nzBusy = true;
  updateNZControls();
  byId('nz-cancel').hidden = false;
  try {
    const started = await api('/nz/task', request);
    nzJob = started.job_id;
    while (true) {
      const status = await api('/nz/job?job_id='+encodeURIComponent(started.job_id));
      if (status.state === 'completed') return revision === nzRevision ? status : null;
      if (status.state === 'failed') throw new Error(status.message);
      if (revision === nzRevision) setNZMessage(status.message || 'Preparing local data…');
      await new Promise(function schedulePoll(resolve) { setTimeout(resolve, 700); });
    }
  } finally {
    nzJob = null;
    nzBusy = false;
    byId('nz-cancel').hidden = true;
    updateNZControls();
  }
}
function invalidateNZDomain() {
  nzDelineated = false;
  if (nzDomain) { nzMap.removeLayer(nzDomain); nzDomain = null; }
  byId('nz-domain-summary').textContent = '';
}
function fillNZDurations() {
  const select = byId('nz-duration'), previous = select.value;
  select.replaceChildren();
  for (const value of nzDataset.storms[byId('nz-ari').value] || []) select.add(new Option(value, value));
  if ([...select.options].some(function matches(option) { return option.value === previous; })) select.value = previous;
  else if ([...select.options].some(function standard(option) { return Number(option.value) === nzDataset.event.duration_h; })) select.value = nzDataset.event.duration_h;
}
async function loadNZDataset() {
  changeNZInputs();
  const revision = nzRevision;
  nzBusy = true; updateNZControls();
  setNZMessage('Checking local source coverage and identities…');
  try {
    const root = byId('nz-root').value;
    const result = await api('/nz/bootstrap', {root, output_parent:byId('nz-output').value});
    if (revision !== nzRevision) return;
    nzDataset = {...result, root:result.dataset_root || root, selectionPath:root,
      storms:result.storm_options || {[result.event.ari_years]:result.storm_durations_h}};
    nzSelection = null; nzAccepted = false; nzDrawing = null; nzDelineated = false; nzDomain = null;
    byId('nz-candidates').replaceChildren(); byId('nz-domain-summary').textContent = '';
    byId('nz-selection').hidden = false;
    byId('nz-map-controls').hidden = false;
    byId('nz-map').hidden = false;
    if (nzMap) nzMap.remove();
    nzMap = makeLocalMap('nz-map', 'nz-basemap');
    nzMap.on('click', selectNZPoint);
    L.geoJSON(result.map, {interactive:false, style:{color:'#607a68', weight:1, fillColor:'#dce7dc', fillOpacity:0.35}}).addTo(nzMap);
    nzMarkers = L.layerGroup().addTo(nzMap);
    nzMap.invalidateSize();
    nzMap.fitBounds(result.map_bounds, {padding:[16,16], maxZoom:16});
    const ari = byId('nz-ari');
    ari.replaceChildren();
    for (const value of Object.keys(nzDataset.storms)) ari.add(new Option(value, value));
    ari.value = result.event.ari_years;
    fillNZDurations();
    const resolution = byId('nz-model-resolution');
    for (const option of resolution.options) option.disabled = !result.hydraulic_resolutions_m.includes(Number(option.value));
    const supported = result.hydraulic_resolutions_m;
    resolution.value = supported.includes(10) ? '10' : String(supported[0] ?? '');
    byId('nz-routing').querySelector('[value="10"]').disabled = !result.routing_10m_available;
    byId('nz-routing').value = result.routing_10m_available ? '10' : '8';
    byId('nz-datum').checked = Boolean(result.datum_confirmed);
    byId('nz-soil').value = result.source_mode === 'national' ? 'covered_mean' : 'none';
    byId('nz-roughness').value = result.source_mode === 'national' ? 'fill' : 'error';
    byId('nz-map-note').textContent = result.qualification || '';
    setNZMessage(supported.length ? 'Click a stream outlet on the offline map or draw an area.' :
      'This dataset has no supported 5 m or 10 m hydraulic grid.');
  } catch(error) { if (revision === nzRevision) setNZMessage(error.message); }
  finally { nzBusy = false; updateNZControls(); }
}
async function selectNZPoint(event) {
  if (nzBusy || !nzDataset || nzDataset.selectionPath !== byId('nz-root').value) return;
  if (nzDrawing) {
    nzDrawing.push([event.latlng.lng, event.latlng.lat]);
    nzMarkers.clearLayers();
    L.polyline(nzDrawing.map(nzLatLng), {color:'#6d4297'}).addTo(nzMarkers);
    updateNZControls();
    return;
  }
  changeNZInputs();
  const revision = nzRevision;
  invalidateNZDomain();
  nzSelection = {point:[event.latlng.lng, event.latlng.lat]}; nzAccepted = false;
  nzMarkers.clearLayers(); byId('nz-candidates').replaceChildren();
  L.circleMarker(event.latlng, {radius:7, color:'#5e4091'}).addTo(nzMarkers);
  updateNZControls();
  if (nzDataset.source_mode !== 'national') {
    setNZMessage('Confirm the stream outlet at '+event.latlng.lat.toFixed(5)+', '+event.latlng.lng.toFixed(5)+'. Delineation checks the resolved drainage.');
    return;
  }
  try {
    const completed = await waitForNZTask('snap', revision);
    if (!completed || revision !== nzRevision) return;
    const result = completed.result;
    L.geoJSON(result.network, {style:{color:'#25799a', weight:2}, interactive:false}).addTo(nzMarkers);
    for (const candidate of result.candidates) {
      const label = `Accept stream · ${candidate.distance_m.toFixed(0)} m away · ${(candidate.contributing_area_m2/1e6).toFixed(3)} km² screening area`;
      const button = textNode('button', label);
      button.type = 'button';
      button.onclick = function acceptCandidate() { acceptNZOutlet(candidate.point, result.original_point); };
      const marker = L.circleMarker(nzLatLng(candidate.point), {radius:6, color:'#c17424', bubblingMouseEvents:false}).addTo(nzMarkers);
      marker.bindTooltip(label);
      marker.on('click', button.onclick);
      byId('nz-candidates').append(button);
    }
    setNZMessage(result.message);
  } catch(error) { if (revision === nzRevision) setNZMessage(error.message); }
}
function nzLatLng(point) { return [point[1], point[0]]; }
function acceptNZOutlet(point, original) {
  changeNZInputs();
  invalidateNZDomain();
  nzSelection = {point, original_point:original}; nzAccepted = true;
  L.circleMarker(nzLatLng(point), {radius:8, color:'#128257'}).addTo(nzMarkers);
  byId('nz-candidates').replaceChildren();
  setNZMessage('Outlet confirmed. Delineate its catchment.');
  updateNZControls();
}
function drawNZArea() {
  changeNZInputs();
  nzDrawing = []; nzSelection = null; nzAccepted = false;
  invalidateNZDomain(); nzMarkers.clearLayers(); byId('nz-candidates').replaceChildren();
  setNZMessage('Click at least three corners, then finish the area.');
  updateNZControls();
}
function finishNZArea() {
  changeNZInputs();
  const ring = [...nzDrawing, nzDrawing[0]];
  nzSelection = {polygon:{type:'Polygon', coordinates:[ring]}}; nzDrawing = null; nzAccepted = true;
  nzMarkers.clearLayers();
  L.geoJSON(nzSelection.polygon, {style:{color:'#6d4297'}, interactive:false}).addTo(nzMarkers);
  setNZMessage('Area selected. Delineate the contributing catchment.');
  updateNZControls();
}
async function delineateNZ() {
  changeNZInputs();
  const revision = nzRevision;
  invalidateNZDomain();
  try {
    const completed = await waitForNZTask('delineate', revision);
    if (!completed || revision !== nzRevision) return;
    const result = completed.result;
    nzDomain = L.layerGroup().addTo(nzMap);
    L.geoJSON(result.contributing_geojson, {style:{color:'#128257', dashArray:'5 4'}, interactive:false}).addTo(nzDomain);
    L.geoJSON(result.domain_geojson, {style:{color:'#b66b24'}, interactive:false}).addTo(nzDomain);
    L.geoJSON(result.network, {style:{color:'#25799a', weight:2}, interactive:false}).addTo(nzDomain);
    nzDelineated = result.preflight?.accepted !== false;
    byId('nz-domain-summary').textContent = `${(result.contributing_area_m2/1e6).toFixed(3)} km² contributing · boundary types ${result.boundary_types.join(', ')}`;
    setNZMessage(nzDelineated ? 'Choose the design storm, then prepare the model.' :
      result.preflight.rejection_reasons.join(' '));
  } catch(error) { if (revision === nzRevision) setNZMessage(error.message); }
  finally { updateNZControls(); }
}
async function prepareNZ() {
  const revision = nzRevision;
  const reviewTicket = beginReview('nz');
  try {
    const completed = await waitForNZTask('prepare', revision);
    if (!completed || revision !== nzRevision || !isCurrentReview(reviewTicket)) return;
    const result = await api('/nz/review', {job_id:completed.job_id});
    if (revision !== nzRevision || !review(result, reviewTicket, true)) return;
    setNZMessage('Prepared inputs are ready for the shared model review.');
  } catch(error) { if (isCurrentReview(reviewTicket)) setNZMessage(error.message); }
}
async function openNZPreparation() {
  const revision = nzRevision;
  const reviewTicket = beginReview('nz');
  try {
    const result = await api('/nz/open-prepared', {directory:byId('nz-prepared').value,
      output_parent:byId('nz-output').value, device:byId('nz-device').value, ...nzExecutionRequest()});
    if (revision !== nzRevision || !review(result, reviewTicket, true)) return;
    setNZMessage('Saved preparation opened for review.');
  } catch(error) { if (isCurrentReview(reviewTicket)) setNZMessage(error.message); }
}
async function cancelNZ() {
  const job = nzJob;
  if (!job) return;
  changeNZInputs();
  try { await api('/nz/cancel', {job_id:job}); setNZMessage('NZ preparation cancelled.'); }
  catch(error) { setNZMessage(error.message); }
}
function updateNZBoundaryFields() {
  byId('nz-level-field').hidden = byId('nz-coast').value !== 'constant';
  byId('nz-series-field').hidden = byId('nz-coast').value !== 'time_series';
}
function nzRootChanged() {
  changeNZInputs();
  invalidateNZDomain();
  nzDataset = null; nzSelection = null; nzDrawing = null; nzAccepted = false;
  byId('nz-selection').hidden = true;
  byId('nz-map-controls').hidden = true;
  byId('nz-map').hidden = true;
  setNZMessage('Open the selected dataset to use its offline map.');
}
function nzInputChanged(event) {
  if (event.target.id === 'nz-basemap') return;
  if (event.target.id === 'nz-root') {
    nzRootChanged();
    return;
  }
  changeNZInputs();
  if (event.target.id === 'nz-record-frames') {
    byId('nz-animation-field').hidden = !event.target.checked;
    byId('nz-animation-interval').disabled = !event.target.checked;
  }
  if (['nz-model-resolution', 'nz-solver', 'nz-recession', 'nz-device'].includes(event.target.id)) {
    invalidateNZDomain();
    updateNZControls();
  }
  if (['nz-routing', 'nz-radius', 'nz-stream-area'].includes(event.target.id)) {
    invalidateNZDomain();
    nzSelection = null; nzAccepted = false;
    if (nzMarkers) nzMarkers.clearLayers();
    byId('nz-candidates').replaceChildren();
    updateNZControls();
  }
}
function initializeNZ(bootstrap) {
  byId('nz-nav').onclick = function showNZQuickModel() { byId('nz-quick').open = true; };
  byId('nz-dataset-controls').hidden = !bootstrap.nz_available;
  const unavailable = byId('nz-unavailable');
  unavailable.hidden = bootstrap.nz_available;
  unavailable.textContent = bootstrap.nz_available ? '' : bootstrap.nz_setup_message;
  byId('nz-output').value = bootstrap.ordinary_defaults.output_parent;
  byId('nz-animation-interval').disabled = !byId('nz-record-frames').checked;
  for (const device of bootstrap.devices) byId('nz-device').add(new Option(device, device));
  byId('nz-load').onclick = loadNZDataset;
  byId('nz-draw').onclick = drawNZArea;
  byId('nz-finish').onclick = finishNZArea;
  byId('nz-accept').onclick = function confirmOutlet() { acceptNZOutlet(nzSelection.point, nzSelection.point); };
  byId('nz-delineate').onclick = delineateNZ;
  byId('nz-ari').onchange = fillNZDurations;
  byId('nz-coast').onchange = updateNZBoundaryFields;
  byId('nz-quick').addEventListener('input', nzInputChanged);
  byId('nz-prepare').onclick = prepareNZ;
  byId('nz-open-prepared').onclick = openNZPreparation;
  byId('nz-cancel').onclick = cancelNZ;
  updateNZControls();
}
