"""Browser regressions for reviewed-input races, stage forcing and wet-cell rendering."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from threading import Event, Thread

import numpy as np
import pytest

playwright = pytest.importorskip('playwright.sync_api')
rasterio = pytest.importorskip('rasterio')
for dependency in ('pyogrio', 'matplotlib', 'pyproj', 'shapely'):
    pytest.importorskip(dependency)

import floodwarp
from floodwarp.inputs import boundary_faces, read_terrain, write_raster
from floodwarp.ui import LocalHandler, make_server
from floodwarp.ui_animation import AnimationRecorder
from floodwarp.ui_runner import write_json


@pytest.fixture
def chromium():
    with playwright.sync_playwright() as tools:
        if not Path(tools.chromium.executable_path).is_file():
            pytest.skip('Playwright Chromium browser is unavailable')
        browser = tools.chromium.launch(args=['--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
        try:
            yield browser
        finally:
            browser.close()


@contextmanager
def local_page(*, browser, directory, nz=False):
    server = make_server(port=0, initial_directory=directory, nz_python=sys.executable if nz else None)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    page = browser.new_page(viewport=dict(width=1280, height=950))
    page.goto(url=f'http://127.0.0.1:{server.server_port}')
    try:
        yield page, server
    finally:
        page.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def example_dem():
    return Path(floodwarp.__file__).parent / 'ui_assets/example/dem.tif'


def rainfall_file(*, path, peak):
    path.write_text(f'time_h,rainfall_mm_h\n0,{peak}\n0.0002777777777777778,0\n')
    return path


def nz_plan(*, directory, rainfall, output, **options):
    directory.mkdir()
    config = dict(dem=str(example_dem()), rainfall_csv=str(rainfall), output_parent=str(output),
                  vertical_datum='local', duration_s=2, interval_s=1, boundary='closed')
    config.update(options)
    write_json(path=directory / 'plan.json', value=dict(config=config, model_hash='test preparation'))
    return directory


def set_manual_form(*, page, rainfall):
    page.locator('#example').click()
    page.locator('#domain_mode').select_option('all')
    page.locator('#duration_s').fill('2')
    page.locator('#rainfall_csv').fill(str(rainfall))
    page.get_by_text('Model settings', exact=True).click()
    page.locator('#device').select_option('cpu')


def set_nz_form(*, page, directory):
    page.locator('#nz-quick > summary').click()
    page.get_by_text('Open an existing NZ preparation', exact=True).click()
    page.locator('#nz-device').select_option('cpu')
    page.locator('#nz-prepared').fill(str(directory))


@pytest.mark.parametrize('source', ['manual', 'nz'])
def test_superseded_review_cannot_launch(chromium, tmp_path, monkeypatch, source):
    old = rainfall_file(path=tmp_path / 'ten.csv', peak=10)
    new = rainfall_file(path=tmp_path / 'forty.csv', peak=40)
    is_nz = source == 'nz'
    if is_nz:
        old = nz_plan(directory=tmp_path / 'ten', rainfall=old, output=tmp_path)
        new = nz_plan(directory=tmp_path / 'forty', rainfall=new, output=tmp_path)
    with local_page(browser=chromium, directory=tmp_path, nz=is_nz) as (page, server):
        endpoint = '/nz/open-prepared' if is_nz else '/validate'
        edit = '#nz-prepared' if is_nz else '#rainfall_csv'
        submit = '#nz-open-prepared' if is_nz else '#validate'
        if is_nz:
            set_nz_form(page=page, directory=old)
        else:
            set_manual_form(page=page, rainfall=old)
        ready, release = Event(), Event()
        respond = LocalHandler.respond

        def delay_earlier_response(handler, **options):
            if handler.path == endpoint and not ready.is_set():
                ready.set()
                release.wait(timeout=15)
            return respond(handler, **options)

        monkeypatch.setattr(target=LocalHandler, name='respond', value=delay_earlier_response)
        try:
            page.locator(submit).click()
            assert ready.wait(timeout=10)
            page.locator(edit).fill(str(new))
            playwright.expect(page.locator('#run')).to_be_disabled()
            playwright.expect(page.locator('#review')).to_be_hidden()
            assert server.app.process is None
            page.locator(submit).click()
            playwright.expect(page.locator('#rain-chart')).to_contain_text('40.0 mm/h')
            with page.expect_response('**' + endpoint) as earlier:
                release.set()
            assert earlier.value.json()['summary']['rainfall_rates_m_s'][0] * 3.6e6 == pytest.approx(10)
        finally:
            release.set()
        playwright.expect(page.locator('#rain-chart')).to_contain_text('40.0 mm/h')
        page.locator('#run').click()
        playwright.expect(page.locator('#state')).to_have_text('Completed', timeout=30_000)
        output = Path(page.locator('#output').inner_text())
        request = json.loads((output / 'request.json').read_text())
        run = json.loads((output / 'run_config.json').read_text())
        assert Path(request['config']['rainfall_csv']).name == 'forty.csv'
        assert request['prepared_signature'] == run['resolved']['prepared_signature']
        assert run['resolved']['rainfall_rates_m_s'][0] * 3.6e6 == pytest.approx(40)


def test_stage_review_matches_worker_series(chromium, tmp_path):
    dem = read_terrain(path=example_dem(), vertical_datum='local')
    qx, qy = boundary_faces(terrain=dem)
    row_x, col_x = np.argwhere(qx == 1)[0]
    row_y, col_y = np.argwhere(qy == 1)[0]
    faces = tmp_path / 'faces.csv'
    faces.write_text(f'axis,row,col,type,stage_m\nqx,{row_x},{col_x},stage,0\nqy,{row_y},{col_y},stage,0.4\n')
    stage = tmp_path / 'coastal-stage.json'
    times, levels = [0, 1, 2], [0, 2, 0]
    write_json(path=stage, value=dict(qx=dict(times_s=times, stages_m=levels, vertical_datum='local')))
    rain = rainfall_file(path=tmp_path / 'rain.csv', peak=10)
    plan = nz_plan(directory=tmp_path / 'prepared', rainfall=rain, output=tmp_path,
                   boundary='custom', boundary_csv=str(faces), boundary_stage_datum='local',
                   boundary_series_json=str(stage))
    with local_page(browser=chromium, directory=tmp_path, nz=True) as (page, server):
        set_nz_form(page=page, directory=plan)
        page.locator('#nz-recession').fill(str(2 / 3600))
        page.locator('#nz-open-prepared').click()
        playwright.expect(page.locator('#nz-message')).to_contain_text('including recession')
        playwright.expect(page.locator('#run')).to_be_disabled()
        page.locator('#nz-recession').fill(str(1 / 3600))
        page.locator('#nz-interval').fill('1')
        page.locator('#nz-checkpoint').fill('0')
        with page.expect_response('**/nz/open-prepared') as response:
            page.locator('#nz-open-prepared').click()
        preview = response.value.json()
        playwright.expect(page.locator('#stage-review')).to_be_visible()
        playwright.expect(page.locator('#stage-review')).to_contain_text('Time-varying stage · qx')
        playwright.expect(page.locator('#stage-review')).to_contain_text('Constant stage · qy')
        playwright.expect(page.get_by_role('img', name='qx prescribed water level over time')).to_be_visible()
        playwright.expect(page.locator('#stage-review')).to_contain_text(stage.name)
        assert preview['summary']['stage_range_m'] == [0, 2]
        assert preview['summary']['stage_series']['qx'] == [times, levels]
        assert preview['preparation_context']['nz_execution']['recession_s'] == 1
        stages = [f['properties'] for f in preview['boundary_geojson']['features'] if f['properties']['closure'] == 'stage']
        assert {(f['axis'], f['stage_forcing']) for f in stages} == {('qx', 'time_varying'), ('qy', 'constant')}
        page.locator('#run').click()
        playwright.expect(page.locator('#state')).to_have_text('Completed', timeout=30_000)
        output = Path(page.locator('#output').inner_text())
        with np.load(file=output / 'checkpoint.npz', allow_pickle=False) as archive:
            worker = json.loads(str(archive['_direct_manifest']))['identity']['forcing']
        assert worker['stage_x'] == preview['summary']['stage_series']['qx']
        assert worker['stage_y'] is None
        resolved = json.loads((output / 'run_config.json').read_text())['resolved']
        assert resolved['prepared_signature'] == preview['summary']['prepared_signature']


def test_webgl_renders_exact_wet_cell_footprints(chromium, tmp_path):
    from floodwarp.inputs import terrain_from_array

    output = tmp_path / 'controlled-water'
    output.mkdir()
    bed = np.arange(25, dtype=float).reshape(5, 5)
    terrain = terrain_from_array(elevation=bed, dx=5, dy=5, row_order='south_to_north',
                                 vertical_datum='local', crs='EPSG:2193')
    terrain.metadata['transform'] = [5, 0, 1576400, 0, -5, 5165000, 0, 0, 1]
    recorder = AnimationRecorder(root=output / 'viewer', terrain=terrain, duration_s=2, title='Wet-cell control')
    narrow, isolated, contiguous = np.zeros((3, 5, 5))
    narrow[:, 2] = 0.005
    isolated[1, 3] = 0.006
    contiguous[1:4, 1:4] = 0.009
    contiguous[1, 1] = 0.007
    for seconds, depth in enumerate((narrow, isolated, contiguous)):
        recorder.append(seconds=seconds, depth=depth)
    recorder.publish()
    write_raster(path=output/'terrain.tif', terrain=terrain, values=bed, quantity='terrain_elevation')
    write_raster(path=output/'final_depth.tif', terrain=terrain, values=contiguous, quantity='final_water_depth')
    write_json(path=output / 'status.json', value=dict(state='completed', time_s=2))
    with local_page(browser=chromium, directory=tmp_path) as (page, server):
        page.locator('#saved-directory').fill(str(output))
        page.locator('#saved-open').click()
        viewer = page.frame_locator('#saved-animation')
        errors = []

        def note_error(message):
            if message.type == 'error':
                errors.append(message.text)

        page.on('console', note_error)
        playwright.expect(viewer.locator('html')).to_have_attribute('data-viewer-ready', 'true', timeout=20_000)
        playwright.expect(viewer.locator('.legend-ticks span')).to_have_text(['0.01', '0.05'])
        playwright.expect(viewer.get_by_text('Wet area ≥ 0.001 m')).to_be_visible()
        playwright.expect(viewer.locator('#maximum-depth')).to_have_text('0.005 m')
        for second, wet_cells in enumerate((5, 1, 9)):
            if second:
                viewer.locator('#forward').click()
            playwright.expect(viewer.locator('#clock')).to_have_text(f'00:00:0{second}')
            geometry = viewer.locator('html').evaluate('function inspect() { return window.floodwarpViewer.inspect(); }')
            assert geometry['wet_cells'] == wet_cells
            assert geometry['wet_triangles'] == 2 * wet_cells
            assert geometry['wet_area_m2'] == 25 * wet_cells
            assert geometry['terrain_risers'] == 40
        cutoff = viewer.get_by_label('Minimum displayed depth (m)')
        viewer.locator('#start').click()
        playwright.expect(viewer.locator('#clock')).to_have_text('00:00:00')
        cutoff.fill('0.006')
        playwright.expect(viewer.locator('#wet-area')).to_have_text('0 m²')
        playwright.expect(viewer.locator('#maximum-depth')).to_have_text('0.005 m')
        viewer.locator('#forward').click()
        playwright.expect(viewer.locator('#wet-area')).to_have_text('25 m²')
        viewer.locator('#forward').click()
        playwright.expect(viewer.locator('#wet-area')).to_have_text('225 m²')
        cutoff.fill('0.009')
        playwright.expect(viewer.locator('#wet-area')).to_have_text('200 m²')
        playwright.expect(viewer.locator('#wet-area-label')).to_have_text('Wet area ≥ 0.009 m')
        cutoff.fill('')
        playwright.expect(viewer.locator('#wet-area')).to_have_text('225 m²')
        playwright.expect(viewer.locator('#wet-area-label')).to_have_text('Wet area ≥ 0.001 m')
        playwright.expect(viewer.locator('.legend-ticks span')).to_have_text(['0.01', '0.05'])
        assert not errors


def test_nz_quick_model_is_visible_in_standard_ui(chromium, tmp_path, monkeypatch):
    from floodwarp import ui_nz

    def missing_nz_dependency(module):
        return None

    monkeypatch.setattr(ui_nz, 'find_spec', missing_nz_dependency)
    with local_page(browser=chromium, directory=tmp_path) as (page, _):
        page.get_by_role('link', name='NZ Quick Model').click()
        playwright.expect(page.locator('#nz-unavailable')).to_contain_text('optional FloodWarp NZ')
        assert page.locator('#nz-load').is_hidden()
        page.get_by_text('Open an existing NZ preparation', exact=True).click()
        assert page.locator('#nz-open-prepared').is_enabled()
        assert page.locator('#example').is_enabled()
