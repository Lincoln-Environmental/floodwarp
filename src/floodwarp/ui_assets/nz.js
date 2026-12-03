'use strict';

let nzMap = null, nzDataset = null, nzSelection = null, nzAccepted = false;
let nzDomain = null, nzMarkers = null, nzDrawing = null, nzBusy = false, nzDelineated = false;
let nzRevision = 0, nzJob = null;
let nzBoundaryDraft = null, nzOutletLine = null, nzOutletLayer = null;
let nzShoreline = null, nzHillshade = null, nzShorelineRequest = null, nzElevationTimer, nzElevationPending = false;

function updateNZSurfaceOptions() {
  byId('nz-uncovered-field').hidden = byId('nz-roughness').value !== 'fill';
  byId('nz-culvert-field').hidden = !byId('nz-culverts-enabled').checked;
  byId('nz-channel-n').disabled = !byId('nz-channel-enabled').checked;
}
function updateNZHillshade() {
  if (nzHillshade) nzHillshade.remove();
  if (!nzMap || !byId('nz-hillshade').checked || nzDataset?.source_mode !== 'national') return;
  const root = encodeURIComponent(nzDataset.root), resolution = byId('nz-routing').value;
  nzHillshade = L.tileLayer(`/nz/hillshade/${resolution}/{z}/{x}/{y}.png?root=${root}`,
    {minZoom:14, maxZoom:22, opacity:0.45, attribution:'Local NZ routing DEM'}).addTo(nzMap);
}
async function updateNZShoreline() {
  if (nzShorelineRequest) nzShorelineRequest.abort();
  if (nzShoreline) { nzShoreline.remove(); nzShoreline = null; }
  if (!nzMap || !byId('nz-shoreline').checked || nzMap.getZoom() < 11) return;
  const request = new AbortController();
  nzShorelineRequest = request;
  const bounds = nzMap.getBounds().toBBoxString();
  try {
    const response = await fetch('/nz/coastline?root='+encodeURIComponent(nzDataset.root)+'&bounds='+bounds,
      {signal:request.signal});
    const geometry = await response.json();
    if (nzShorelineRequest !== request || !byId('nz-shoreline').checked) return;
    if (!response.ok) throw new Error(geometry.error);
    nzShoreline = L.geoJSON(geometry, {interactive:false, style:{color:'#ad397d', weight:3}}).addTo(nzMap);
  } catch (error) {
    if (error.name !== 'AbortError') setNZMessage(error.message);
  }
}
function updateNZElevation(event) {
  clearTimeout(nzElevationTimer);
  const dataset = nzDataset, position = event.latlng;
  nzElevationTimer = setTimeout(async function sampleNZElevation() {
    if (nzElevationPending || !dataset) return;
    nzElevationPending = true;
    try {
      const sample = await api('/nz/elevation', {root:dataset.root, resolution_m:Number(byId('nz-routing').value),
        longitude:position.lng, latitude:position.lat});
      if (dataset === nzDataset) byId('nz-elevation').textContent = sample.elevation_m === null ?
        'No terrain coverage at the cursor.' : `${sample.elevation_m.toFixed(1)} m terrain · ${sample.resolution_m} m grid`;
    } catch (error) {
      if (dataset === nzDataset) byId('nz-elevation').textContent = '';
    } finally { nzElevationPending = false; }
  }, 325);
}

function nzUsesDownstreamBoundary() {
  return byId('nz-mode').value === 'lake_tributary';
}
function nzUsesBayMouth() {
  return !nzUsesDownstreamBoundary() && byId('nz-scope').value === 'full_receiving_bay';
}
function updateNZBoundaryControls() {
  const lake = nzUsesDownstreamBoundary(), bay = nzUsesBayMouth();
  byId('nz-scope-field').hidden = lake;
  byId('nz-boundary-tools').hidden = !nzAccepted || (!lake && !bay);
  byId('nz-boundary-label').textContent = bay ? 'Receiving-bay mouth' : 'Downstream boundary';
  byId('nz-draw-boundary').textContent = nzBoundaryDraft ? 'Finish boundary line' :
    bay ? 'Draw bay mouth' : 'Draw downstream boundary';
  byId('nz-draw-boundary').disabled = nzBusy || Boolean(nzBoundaryDraft && nzBoundaryDraft.length < 2);
  byId('nz-undo-boundary').hidden = !nzBoundaryDraft;
  byId('nz-undo-boundary').disabled = nzBusy || !nzBoundaryDraft?.length;
  byId('nz-reset-boundary').hidden = !nzBoundaryDraft && !nzOutletLine;
  byId('nz-reset-boundary').textContent = nzBoundaryDraft ? 'Cancel drawing' : 'Reset boundary';
  byId('nz-reset-boundary').disabled = nzBusy;
  byId('nz-boundary-help').textContent = nzBoundaryDraft ?
    `${nzBoundaryDraft.length} points. Add points on the map, then finish the line.` :
    nzOutletLine ? 'Boundary line ready. Delineate using this line.' :
    bay ? 'Draw across the bay mouth and extend both ends onto land.' :
    'Draw across the stream downstream of the confirmed outlet, or use the confirmed point.';
  byId('nz-lake-level-controls').hidden = !lake;
  byId('nz-lake-level-field').hidden = byId('nz-lake-mode').value !== 'constant';
  byId('nz-coastal-controls').hidden = lake || byId('nz-scope').value === 'primary_watershed';
  byId('nz-zoom-catchment').hidden = !nzDomain;
}
function showNZOutletLine() {
  if (nzOutletLayer) { nzOutletLayer.remove(); nzOutletLayer = null; }
  const points = nzBoundaryDraft || nzOutletLine?.coordinates;
  if (points?.length) {
    nzOutletLayer = L.polyline(points.map(nzLatLng), {color:'#9840a2', weight:4, interactive:false}).addTo(nzMap);
  }
}
function changeNZOutletLine() {
  changeNZInputs();
  invalidateNZDomain();
  if (nzBoundaryDraft) {
    if (nzBoundaryDraft.length < 2) return;
    nzOutletLine = {type:'LineString', coordinates:nzBoundaryDraft};
    nzBoundaryDraft = null;
  } else {
    nzBoundaryDraft = [];
    nzOutletLine = null;
  }
  showNZOutletLine();
  updateNZControls();
}
function undoNZBoundaryPoint() {
  nzBoundaryDraft.pop();
  showNZOutletLine();
  updateNZControls();
}
function resetNZOutletLine() {
  changeNZInputs();
  invalidateNZDomain();
  nzBoundaryDraft = null; nzOutletLine = null;
  showNZOutletLine();
  updateNZControls();
}
function zoomNZCatchment() {
  const bounds = L.featureGroup(nzDomain.getLayers()).getBounds();
  if (bounds.isValid()) nzMap.fitBounds(bounds, {padding:[24,24]});
}

function updateNZControls() {
  const supportedGrid = Boolean(byId('nz-model-resolution').value);
  byId('nz-draw').disabled = nzBusy || !nzDataset || Boolean(nzDrawing || nzBoundaryDraft) || nzUsesDownstreamBoundary() || nzUsesBayMouth();
  byId('nz-finish').disabled = nzBusy || !nzDrawing || nzDrawing.length < 3;
  byId('nz-accept').disabled = nzBusy || !nzSelection?.point || nzAccepted || nzDataset?.source_mode === 'national';
  byId('nz-delineate').disabled = nzBusy || !nzAccepted || !supportedGrid || Boolean(nzBoundaryDraft) || (nzUsesBayMouth() && !nzOutletLine);
  byId('nz-prepare').disabled = nzBusy || !nzDelineated || !supportedGrid;
  byId('nz-load').disabled = nzBusy;
  byId('nz-open-prepared').disabled = nzBusy;
  updateNZBoundaryControls();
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
  const ari = byId('nz-ari').value, duration = byId('nz-duration').value;
  if (action !== 'snap' && (!ari || !duration)) {
    throw new Error('Choose an available storm return period and duration.');
  }
  return {
    action, root:nzDataset.root, output_parent:byId('nz-output').value,
    device:byId('nz-device').value, assessment:nzSelection?.polygon ? 'property' : byId('nz-mode').value,
    scope:byId('nz-scope').value, model_resolution_m:Number(byId('nz-model-resolution').value),
    delineation_timeout_s:Number(byId('nz-time-limit').value),
    lake_boundary_line:nzUsesDownstreamBoundary() ? nzOutletLine : undefined,
    bay_mouth_line:nzUsesBayMouth() ? nzOutletLine : undefined,
    lake_boundary_mode:byId('nz-lake-mode').value, lake_level_m:byId('nz-lake-level').value,
    routing_resolution_m:Number(byId('nz-routing').value),
    snap_radius_m:Number(byId('nz-radius').value), stream_threshold_m2:Number(byId('nz-stream-area').value),
    soil_mode:byId('nz-soil').value, roughness_policy:byId('nz-roughness').value,
    roughness_uncovered_n:Number(byId('nz-uncovered-n').value), use_conditioned_terrain:byId('nz-conditioned').checked,
    channel_roughness_enabled:byId('nz-channel-enabled').checked, channel_manning_n:Number(byId('nz-channel-n').value),
    culverts_enabled:byId('nz-culverts-enabled').checked, culvert_source:byId('nz-culvert-source').value,
    temporal_pattern:byId('nz-profile').value, temporal_region:byId('nz-region').value,
    confirm_datum:byId('nz-datum').checked, coastal_boundary_mode:byId('nz-coast').closest('[hidden]') ? 'free' : byId('nz-coast').value,
    coastal_level_m:Number(byId('nz-level').value), coastal_series_source:byId('nz-series').value,
    coastal_stage_datum:'NZVD2016', coastal_series_offset_m:Number(byId('nz-coast-offset').value),
    ...((action === 'snap') ? {} : {ari_years:Number(ari), storm_duration_h:Number(duration), ...nzExecutionRequest()}),
    ...nzSelection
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
  const hirds = byId('nz-profile').value === 'hirds_v4';
  const durations = nzDataset.storms[byId('nz-ari').value] || [];
  for (const hours of durations) {
    if (!hirds || (hours >= 1 && hours <= 72)) {
      select.add(new Option(hours < 1 ? Math.round(hours * 60)+' min' : hours+' h', hours));
    }
  }
  byId('nz-duration-note').textContent = hirds ? 'HIRDS time profiles cover 1–72 h. For other source durations, choose the nested-duration profile.' : '';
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
    nzBoundaryDraft = null; nzOutletLine = null; nzOutletLayer = null;
    byId('nz-mode').value = 'stream';
    byId('nz-scope').value = 'hydraulic_aoi';
    byId('nz-mode').querySelector('[value="lake_tributary"]').disabled = result.source_mode !== 'national';
    nzMap = makeLocalMap('nz-map', 'nz-basemap');
    nzMap.on('click', selectNZPoint);
    nzMap.on('moveend', updateNZShoreline);
    nzMap.on('mousemove', updateNZElevation);
    byId('nz-hillshade').disabled = result.source_mode !== 'national';
    byId('nz-conditioned').disabled = result.source_mode !== 'national' && !result.conditioned_terrain_available;
    if (byId('nz-conditioned').disabled) byId('nz-conditioned').checked = false;
    byId('nz-channel-enabled').disabled = result.source_mode !== 'national';
    if (byId('nz-channel-enabled').disabled) byId('nz-channel-enabled').checked = false;
    L.geoJSON(result.map, {interactive:false, style:{color:'#607a68', weight:1, fillColor:'#dce7dc', fillOpacity:0.35}}).addTo(nzMap);
    nzMarkers = L.layerGroup().addTo(nzMap);
    nzMap.invalidateSize();
    nzMap.fitBounds(result.map_bounds, {padding:[16,16], maxZoom:16});
    const ari = byId('nz-ari');
    ari.replaceChildren();
    for (const value of Object.keys(nzDataset.storms)) ari.add(new Option(value, value));
    const defaultARI = [...ari.options].find(function matchesEvent(option) {
      return Number(option.value) === Number(result.event.ari_years);
    });
    if (defaultARI) ari.value = defaultARI.value;
    byId('nz-duration').replaceChildren();
    fillNZDurations();
    const resolution = byId('nz-model-resolution');
    for (const option of resolution.options) option.disabled = !result.hydraulic_resolutions_m.includes(Number(option.value));
    const supported = result.hydraulic_resolutions_m;
    resolution.value = supported.includes(10) ? '10' : String(supported[0] ?? '');
    byId('nz-routing').querySelector('[value="10"]').disabled = !result.routing_10m_available;
    byId('nz-routing').value = result.routing_10m_available ? '10' : '8';
    byId('nz-datum-field').hidden = result.source_mode !== 'national';
    byId('nz-datum').checked = Boolean(result.datum_confirmed);
    byId('nz-soil').value = result.source_mode === 'national' ? 'covered_mean' : 'none';
    byId('nz-roughness').value = result.source_mode === 'national' ? 'fill' : 'error';
    byId('nz-map-note').textContent = result.qualification || '';
    updateNZSurfaceOptions();
    updateNZHillshade();
    setNZMessage(supported.length ? 'Click a stream outlet on the offline map or draw an area.' :
      'This dataset has no supported 5 m or 10 m hydraulic grid.');
  } catch(error) { if (revision === nzRevision) setNZMessage(error.message); }
  finally { nzBusy = false; updateNZControls(); }
}
async function selectNZPoint(event) {
  if (nzBusy || !nzDataset || nzDataset.selectionPath !== byId('nz-root').value) return;
  if (nzBoundaryDraft) {
    nzBoundaryDraft.push([event.latlng.lng, event.latlng.lat]);
    showNZOutletLine();
    updateNZControls();
    return;
  }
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
  nzOutletLine = null;
  showNZOutletLine();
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
  byId('nz-mode').value = 'property';
  nzDrawing = []; nzSelection = null; nzAccepted = false;
  nzOutletLine = null;
  showNZOutletLine();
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
    L.geoJSON(result.outlet_line_geojson, {style:{color:'#25799a', weight:4}, interactive:false}).addTo(nzDomain);
    nzDelineated = result.preflight?.accepted !== false && !result.requires_inland_boundary;
    const preflight = result.preflight;
    const grid = preflight?.shape ? ` · ${preflight.shape.join(' × ')} grid · ${preflight.active_cells.toLocaleString()} active cells` : '';
    byId('nz-domain-summary').textContent = `${(result.contributing_area_m2/1e6).toFixed(3)} km² contributing${grid} · boundary types ${[...new Set(result.boundary_types)].join(', ')}. Green: contributing area. Orange: hydraulic domain.`;
    const budgetMessage = result.preflight?.rejection_reasons?.join(' ');
    const inlandMessage = result.requires_inland_boundary ?
      'This outlet is inland. Under Assessment, choose Lake tributary or drawn downstream boundary.' : '';
    setNZMessage(nzDelineated ? 'Choose the design storm, then prepare the model.' :
      [inlandMessage, budgetMessage].filter(Boolean).join(' '));
  } catch(error) { if (revision === nzRevision) setNZMessage(error.message); }
  finally { updateNZControls(); }
}
async function prepareNZ() {
  if (nzDataset?.source_mode === 'national' && !byId('nz-datum').checked) {
    setNZMessage('Confirm that the source elevations use NZVD2016 before preparing the model.');
    byId('nz-datum').focus();
    return;
  }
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
  nzBoundaryDraft = null; nzOutletLine = null;
  if (nzOutletLayer) { nzOutletLayer.remove(); nzOutletLayer = null; }
  byId('nz-selection').hidden = true;
  byId('nz-map-controls').hidden = true;
  byId('nz-map').hidden = true;
  setNZMessage('Open the selected dataset to use its offline map.');
}
function nzInputChanged(event) {
  if (['nz-basemap', 'nz-hillshade', 'nz-shoreline'].includes(event.target.id)) return;
  if (event.target.id === 'nz-root') {
    nzRootChanged();
    return;
  }
  changeNZInputs();
  if (event.target.id === 'nz-record-frames') {
    byId('nz-animation-field').hidden = !event.target.checked;
    byId('nz-animation-interval').disabled = !event.target.checked;
  }
  if (['nz-mode', 'nz-scope'].includes(event.target.id)) {
    resetNZOutletLine();
    if (event.target.id === 'nz-mode' && (nzDrawing || nzSelection?.polygon)) {
      nzSelection = null; nzDrawing = null; nzAccepted = false;
      if (nzMarkers) nzMarkers.clearLayers();
    }
  }
  if (['nz-model-resolution', 'nz-solver', 'nz-recession', 'nz-device', 'nz-mode', 'nz-scope'].includes(event.target.id)) {
    invalidateNZDomain();
    updateNZControls();
  }
  if (event.target.id === 'nz-routing') updateNZHillshade();
  updateNZSurfaceOptions();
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
  byId('nz-draw-boundary').onclick = changeNZOutletLine;
  byId('nz-undo-boundary').onclick = undoNZBoundaryPoint;
  byId('nz-reset-boundary').onclick = resetNZOutletLine;
  byId('nz-zoom-catchment').onclick = zoomNZCatchment;
  byId('nz-shoreline').onchange = updateNZShoreline;
  byId('nz-hillshade').onchange = updateNZHillshade;
  byId('nz-lake-mode').onchange = updateNZBoundaryControls;
  byId('nz-finish').onclick = finishNZArea;
  byId('nz-accept').onclick = function confirmOutlet() { acceptNZOutlet(nzSelection.point, nzSelection.point); };
  byId('nz-delineate').onclick = delineateNZ;
  byId('nz-ari').onchange = fillNZDurations;
  byId('nz-profile').onchange = fillNZDurations;
  byId('nz-coast').onchange = updateNZBoundaryFields;
  byId('nz-quick').addEventListener('input', nzInputChanged);
  byId('nz-prepare').onclick = prepareNZ;
  byId('nz-open-prepared').onclick = openNZPreparation;
  byId('nz-cancel').onclick = cancelNZ;
  updateNZControls();
}
