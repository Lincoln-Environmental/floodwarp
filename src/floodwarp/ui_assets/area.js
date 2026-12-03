'use strict';

let areaMap = null, areaCoverage = null, areaOutline = null, areaSource = null;
let areaVertices = [], areaDrawing = false, areaBusy = false, areaRevision = 0;

function updateAreaControls() {
  byId('area-open').disabled = areaBusy;
  byId('area-draw').disabled = areaBusy || !areaSource;
  byId('area-use').disabled = areaBusy || areaVertices.length < 3;
}

function clearAreaDrawing() {
  areaVertices = [];
  areaDrawing = false;
  if (areaOutline) {
    areaOutline.remove();
    areaOutline = null;
  }
}

function currentAreaVariable() {
  return areaSource.variables[Number(byId('area-variable').value)];
}

function showAreaCoverage() {
  if (areaCoverage) areaCoverage.remove();
  const variable = currentAreaVariable();
  areaCoverage = L.rectangle(variable.bounds, {color:'#267b6e', fillOpacity:0.035, interactive:false}).addTo(areaMap);
  areaMap.invalidateSize({animate:false});
  areaMap.fitBounds(variable.bounds, {padding:[15,15], maxZoom:17, animate:false});
  byId('area-projected-field').hidden = !variable.geographic;
  byId('area-grid-detail').textContent = (variable.geographic
    ? 'Longitude/latitude DEM · choose a projected model grid'
    : variable.cell_size.join(' × ') + ' m native grid') + (variable.vertical_datum ? ' · ' + variable.vertical_datum : '');
  byId('area-message').textContent = 'Draw an area within the DEM coverage.';
}

async function openAreaSource() {
  const revision = ++areaRevision;
  areaBusy = true;
  updateAreaControls();
  byId('area-message').textContent = 'Reading terrain coverage…';
  try {
    const result = await api('/area/source', {path:byId('area-source').value});
    if (revision !== areaRevision) return;
    areaSource = result;
    clearAreaDrawing();
    byId('area-panel').hidden = false;
    const select = byId('area-variable');
    select.replaceChildren();
    for (const [index, variable] of result.variables.entries()) {
      select.add(new Option(variable.name, index));
    }
    byId('area-variable-field').hidden = result.variables.length < 2;
    if (!areaMap) {
      areaMap = makeLocalMap('area-map', 'area-basemap', 'area-map-status');
      areaMap.on('click', addAreaVertex);
    }
    showAreaCoverage();
  } catch (error) {
    if (revision === areaRevision) byId('area-message').textContent = error.message;
  } finally {
    areaBusy = false;
    updateAreaControls();
  }
}

function sourceAreaChanged() {
  areaRevision++;
  invalidateManualReview();
  areaSource = null;
  clearAreaDrawing();
  byId('area-panel').hidden = true;
  byId('area-message').textContent = '';
  updateAreaControls();
}

function changeAreaVariable() {
  areaRevision++;
  invalidateManualReview();
  clearAreaDrawing();
  showAreaCoverage();
  updateAreaControls();
}
function changeAreaProjection() {
  areaRevision++;
  invalidateManualReview();
}

function drawArea() {
  areaRevision++;
  invalidateManualReview();
  clearAreaDrawing();
  areaDrawing = true;
  byId('area-message').textContent = 'Click at least three corners, then choose Use selected area.';
  updateAreaControls();
}

function areaLatLng(position) { return [position[1], position[0]]; }

function addAreaVertex(event) {
  if (!areaDrawing || areaBusy) return;
  areaVertices.push([event.latlng.lng, event.latlng.lat]);
  if (areaOutline) areaOutline.remove();
  if (areaVertices.length === 1) {
    areaOutline = L.circleMarker(event.latlng, {radius:5, color:'#6d4297', interactive:false});
  } else if (areaVertices.length === 2) {
    areaOutline = L.polyline(areaVertices.map(areaLatLng), {color:'#6d4297', interactive:false});
  } else {
    areaOutline = L.polygon(areaVertices.map(areaLatLng), {color:'#6d4297', interactive:false});
  }
  areaOutline.addTo(areaMap);
  updateAreaControls();
}

async function useSelectedArea() {
  const revision = areaRevision;
  const selected = currentAreaVariable();
  const projection = {};
  if (selected.geographic) {
    projection.epsg = Number(byId('area-epsg').value);
    projection.resolution_m = Number(byId('area-resolution').value);
    if (!Number.isInteger(projection.epsg) || projection.epsg <= 0 || !(projection.resolution_m > 0)) {
      byId('area-message').textContent = 'Choose a projected EPSG code and a positive model cell size.';
      return;
    }
  }
  const review = beginReview('manual');
  const datum = selected.vertical_datum || byId('vertical_datum').value;
  const ring = [...areaVertices, areaVertices[0]];
  areaBusy = true;
  updateAreaControls();
  byId('area-message').textContent = 'Preparing the selected terrain…';
  try {
    const result = await api('/area/prepare', {path:areaSource.source.path, source:areaSource.source,
      variable:selected.name, selection:{type:'Polygon', coordinates:[ring]},
      vertical_datum:datum, output_parent:byId('output_parent').value, ...projection});
    if (revision !== areaRevision || !isCurrentReview(review)) return;
    setForm({dem:result.dem, terrain_source_manifest:result.terrain_source_manifest, preset_manifest:'',
      numerical_profile:'ordinary', domain_mode:'all', domain:'', vertical_datum:datum});
    areaDrawing = false;
    const receipt = result.receipt;
    const uncovered = receipt.missing_cells ? ' · ' + receipt.missing_cells.toLocaleString() + ' NoData cells' : '';
    const outside = receipt.extends_outside_source ? ' · Part of the selection lies outside the DEM' : '';
    byId('area-message').textContent = receipt.active_cells.toLocaleString() + ' active cells at '
      + receipt.cell_size_m.join(' × ') + ' m' + uncovered + outside + '. Set rainfall, then validate and review.';
  } catch (error) {
    if (revision === areaRevision && isCurrentReview(review)) byId('area-message').textContent = error.message;
  } finally {
    areaBusy = false;
    updateAreaControls();
  }
}

function clearPreparedTerrainSource() {
  byId('terrain_source_manifest').value = '';
}

function initializeArea() {
  byId('map-area-setup').hidden = false;
  byId('area-source').addEventListener('input', sourceAreaChanged);
  byId('area-variable').addEventListener('change', changeAreaVariable);
  for (const id of ['area-epsg', 'area-resolution']) byId(id).addEventListener('input', changeAreaProjection);
  byId('area-open').onclick = openAreaSource;
  byId('area-draw').onclick = drawArea;
  byId('area-use').onclick = useSelectedArea;
  byId('dem').addEventListener('input', clearPreparedTerrainSource);
}
