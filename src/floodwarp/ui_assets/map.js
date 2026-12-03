'use strict';
let reviewMap = null, reviewImage = null, reviewLines = null, reviewLayers = {};

function makeLocalMap(id, toggleId, messageId) {
  const map = L.map(id, {fadeAnimation:false, zoomAnimation:false});
  L.control.scale({imperial:false}).addTo(map);
  if (toggleId) {
    const checkbox = document.getElementById(toggleId);
    const tiles = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom:19, updateWhenIdle:true,
      attribution:'&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
    });
    tiles.on('tileerror', function tilesUnavailable() {
      if (messageId) document.getElementById(messageId).textContent = 'Basemap unavailable. Local overlays are still available.';
    });
    checkbox.onchange = function toggleBasemap() {
      if (this.checked) tiles.addTo(map); else map.removeLayer(tiles);
    };
    if (checkbox.checked) tiles.addTo(map);
  }
  return map;
}
function boundaryStyle(feature) {
  const colours = {stage:'#0089a6', free:'#ef8123', closed:'#66746f'};
  const closure = feature.properties.closure;
  return {color:colours[closure], weight:closure === 'closed' ? 2 : 4};
}
function describeBoundary(feature, layer) {
  const p = feature.properties;
  let stage = '';
  if (p.stage_forcing === 'time_varying') stage = ' · time-varying stage';
  else if (p.stage_m != null) stage = ' · constant stage '+p.stage_m+' m';
  layer.bindTooltip(`${p.axis}[${p.row},${p.col}] · ${p.closure}${stage}`);
}
function showTerrainMap(result) {
  document.getElementById('map-panel').hidden = false;
  if (!reviewMap) reviewMap = makeLocalMap('model-map', 'basemap', 'map-message');
  reviewLayers = {terrain:result.terrain_map, ...result.review_layers};
  const select = document.getElementById('map-layer');
  select.replaceChildren();
  for (const [key, overlay] of Object.entries(reviewLayers)) select.add(new Option(overlay.label, key));
  if (reviewLines) reviewMap.removeLayer(reviewLines);
  reviewLines = L.layerGroup().addTo(reviewMap);
  const context = result.preparation_context;
  const contributing = context?.contributing_geojson;
  if (context?.outlet_line_geojson) L.geoJSON(context.outlet_line_geojson, {style:{color:'#25799a', weight:3}}).addTo(reviewLines);
  if (context?.culvert_geojson) L.geoJSON(context.culvert_geojson, {style:{color:'#b92047', weight:4}}).addTo(reviewLines);
  if (contributing) L.geoJSON(contributing, {style:{color:'#177752', dashArray:'6 4', fill:false}}).addTo(reviewLines);
  if (result.domain_geojson) L.geoJSON(result.domain_geojson, {style:{color:'#6d4297', weight:2, fill:false}}).addTo(reviewLines);
  L.geoJSON(result.boundary_geojson, {style:boundaryStyle, onEachFeature:describeBoundary}).addTo(reviewLines);
  select.onchange = chooseMapOverlay;
  document.getElementById('map-opacity').oninput = chooseMapOverlay;
  chooseMapOverlay();
  reviewMap.invalidateSize({animate:false});
  const bounds = L.latLngBounds(result.terrain_map.bounds);
  if (contributing) bounds.extend(L.geoJSON(contributing).getBounds());
  reviewMap.fitBounds(bounds, {padding:[15,15], animate:false, maxZoom:18});
  document.getElementById('map-message').textContent = result.boundary_geojson.truncated
    ? `Showing ${result.boundary_geojson.features.length.toLocaleString()} of ${result.boundary_geojson.total_faces.toLocaleString()} faces.` : '';
}
function chooseMapOverlay() {
  const overlay = reviewLayers[document.getElementById('map-layer').value];
  if (!overlay) return;
  if (reviewImage) reviewMap.removeLayer(reviewImage);
  reviewImage = L.imageOverlay('data:image/png;base64,' + overlay.png, overlay.bounds,
    {opacity:Number(document.getElementById('map-opacity').value)}).addTo(reviewMap);
  reviewLines.eachLayer(function bringToFront(layer) { layer.bringToFront(); });
  document.getElementById('map-legend').textContent = overlay.label+' · '+overlay.range.map(formatMapValue).join(' to ');
}
function formatMapValue(value) { return Number(value).toPrecision(5); }
