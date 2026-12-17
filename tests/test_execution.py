"""Dense, sparse and statically coarsened FV1 execution."""

import numpy as np
import pytest
import warp as wp
from floodwarp import static_fv1_kernels as kernels
from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.static_fv1 import StaticBlockFV1Solver


def make_solver(*, device, case, mode, tile_size, dense_fraction):
    shape = (73, 91)
    row, column = np.indices(dimensions=shape)
    active = np.ones(shape=shape, dtype=bool)
    bed = 0.002 * row + 0.001 * column
    depth = np.zeros(shape=shape)
    if case in ('front', 'masked', 'heterogeneous'):
        depth[29:35, 37:43] = 0.7
        depth[38, 47] = 1.0e-10
    elif case == 'lake':
        bed = np.where((row - 31) ** 2 + (column - 39) ** 2 < 100, 0.2 + 0.01 * (column % 4), 1.0)
        depth = np.maximum(0.6 - bed, 0.0)
    elif case == 'shallow':
        depth[20:25, 32:38] = 1.0e-8
    if case == 'masked':
        active[15:55, 45:49] = False
        active[:4] = False
    solver = FullSWESolver(
        ny=shape[0],
        nx=shape[1],
        dx=1.0,
        dy=1.3,
        bed_elevation=bed,
        manning_n=0.03,
        active_mask=active,
        device=device,
        maximum_dt=0.1,
        execution_mode=mode,
        tile_size=tile_size,
        dense_fraction=dense_fraction,
    )
    solver.set_water_depth(depth=depth)
    if case in ('front', 'masked', 'heterogeneous'):
        hu = 0.3 * depth
        hv = -0.2 * depth
        hu[depth <= solver.dry_depth] = 0.0
        hv[depth <= solver.dry_depth] = 0.0
        solver.set_momentum(hu=hu, hv=hv)
    if case == 'stage':
        bx = np.zeros(shape=(shape[0], shape[1] + 1), dtype=np.int32)
        by = np.zeros(shape=(shape[0] + 1, shape[1]), dtype=np.int32)
        bx[10:15, 0] = 3
        bx[45:50, -1] = 3
        by[0, 20:25] = 3
        by[-1, 60:65] = 3
        solver.set_boundary_type_qx(boundary_type=bx)
        solver.set_boundary_type_qy(boundary_type=by)
        solver.set_boundary_stage_qx(stage=np.full(shape=bx.shape, fill_value=0.8))
        solver.set_boundary_stage_qy(stage=np.full(shape=by.shape, fill_value=0.8))
    if case in ('infiltrating', 'ponding', 'heterogeneous'):
        solver.set_uniform_rainfall_rate(rainfall_rate=1.0e-3)
        capacity = 2.0e-3 if case == 'infiltrating' else 2.0e-4
        if case == 'heterogeneous':
            capacity = np.where(column % 3 == 0, 0.002, 0.0002)
        solver.set_exponential_infiltration(f0=capacity, fd=0.01, conductivity=capacity)
    return solver


def assert_equivalent(*, dense, sparse):
    assert dense.time == sparse.time
    assert dense.steps == sparse.steps
    for name, reference in dense.capture_state()['arrays'].items():
        np.testing.assert_allclose(
            actual=sparse._fields[name].numpy(), desired=reference, rtol=2.0e-14, atol=2.0e-14, err_msg=name
        )
    assert dense.numerical_configuration() == sparse.numerical_configuration()
    assert dense.cumulative_accounting() == sparse.cumulative_accounting()


def test_execution_equivalence(device):
    case = 'heterogeneous'
    tile_size = 16
    dense = make_solver(device=device, case=case, mode='dense', tile_size=tile_size, dense_fraction=1.0)
    sparse = make_solver(device=device, case=case, mode='sparse', tile_size=tile_size, dense_fraction=1.0)
    for dt in (0.001, 0.003, 0.002, 0.004):
        assert dense.step(fixed_dt=dt) == sparse.step(fixed_dt=dt)
        assert_equivalent(dense=dense, sparse=sparse)
    dense.run_device_loop(duration=0.3, use_cuda_graph=False)
    sparse.run_device_loop(duration=0.3, use_cuda_graph=False)
    assert_equivalent(dense=dense, sparse=sparse)


def make_uniform(*, case, device):
    shape = (64, 64)
    row, column = np.indices(dimensions=shape)
    bed = np.zeros(shape=shape)
    depth = np.full(shape=shape, fill_value=0.4)
    protected = np.zeros(shape=shape, dtype=bool)
    if case == 'lake':
        bed = 0.002 * row + 0.003 * column + np.where(column >= 32, 0.1, 0.0)
        depth = 0.8 - bed
        protected[:, 31:33] = True
    elif case == 'front':
        depth[:, 32:] = 0.0
        protected[:, 24:40] = True
    elif case in ('ponding', 'infiltrating', 'heterogeneous'):
        depth.fill(0.0)
    elif case == 'disconnected':
        bed[:, 30:34] = 2.0
        depth = np.maximum(0.4 - bed, 0.0)
        protected[:, 30:34] = True
    solver = FullSWESolver(
        ny=shape[0],
        nx=shape[1],
        dx=1.0,
        dy=1.0,
        bed_elevation=bed,
        manning_n=0.03,
        active_mask=np.ones(shape=shape, dtype=bool),
        device=device,
        maximum_dt=0.05,
    )
    solver.set_water_depth(depth=depth)
    if case == 'front':
        solver.set_momentum(hu=0.2 * depth, hv=0.1 * depth)
    if case in ('ponding', 'infiltrating', 'heterogeneous'):
        solver.set_uniform_rainfall_rate(rainfall_rate=0.001)
        capacity = 0.002 if case == 'infiltrating' else 0.0002
        if case == 'heterogeneous':
            capacity = np.where(column % 3 == 0, 0.002, 0.0002)
        solver.set_exponential_infiltration(f0=capacity, fd=0.01, conductivity=capacity)
    return solver, protected


def make_static(*, solver, protected, requested_roots=None):
    return StaticBlockFV1Solver.from_solver(
        solver=solver,
        block_size=4,
        protected=protected,
        surface_tolerance=1.0e-12,
        momentum_tolerance=1.0e-12,
        geometry_tolerance=1.0e-12,
        source_tolerance=0.0,
        requested_roots=requested_roots,
    )


def test_shared_coarse_donor_budget_all_orientations():
    uniform, protected = make_uniform(case='flat', device='cpu')
    static = make_static(solver=uniform, protected=protected)
    engine = static._static_execution
    mesh, s, f = engine.mesh, engine.fields, static._fields
    leaf = int(mesh.owner[24, 24])
    assert mesh.counts[leaf] == 4
    flux_x = np.zeros(shape=(static.ny, static.nx + 1, 3))
    flux_y = np.zeros(shape=(static.ny + 1, static.nx, 3))
    flux_x[24:26, 24, 0] = -1.0
    flux_x[24:26, 26, 0] = 1.0
    flux_y[24, 24:26, 0] = -1.0
    flux_y[26, 24:26, 0] = 1.0
    f['flux_x'].assign(flux_x.reshape(-1, 3))
    f['flux_y'].assign(flux_y.reshape(-1, 3))
    ctrl = np.zeros(shape=static.ctrl.size)
    ctrl[2] = 1.0
    static.ctrl.assign(ctrl)
    s['delta'].zero_()
    s['outgoing'].zero_()
    for axis, index in (('x', 0), ('y', 1)):
        wp.launch(
            kernels.collect_outflows,
            dim=s['faces_' + axis].size,
            inputs=[s['faces_' + axis], f['flux_' + axis], s['owner'], s['outgoing'], 64, 64, index, 1.0],
            device='cpu',
        )
    wp.launch(
        kernels.donor_budgets,
        dim=s['leaves'].size,
        inputs=[s['leaves'], s['counts'], s['outgoing'], s['theta'], static.ctrl, 1.0],
        device='cpu',
    )
    assert s['outgoing'].numpy()[leaf] == 8.0
    assert s['theta'].numpy()[leaf] == pytest.approx(0.2)
    for axis, index in (('x', 0), ('y', 1)):
        wp.launch(
            kernels.accept_subfaces,
            dim=s['faces_' + axis].size,
            inputs=[
                s['faces_' + axis],
                f['flux_' + axis],
                f['pressure_' + axis],
                s['owner'],
                s['theta'],
                s['delta'],
                f['volume_' + axis],
                f['inflow'],
                f['outflow'],
                static.ctrl,
                64,
                64,
                index,
                1.0,
            ],
            device='cpu',
        )
    delta = s['delta'].numpy()
    assert delta[leaf, 0] == pytest.approx(-1.6)
    assert np.sum(delta[:, 0]) == pytest.approx(0.0, abs=1.0e-15)
    accepted = s['leaves'].numpy()[:, 0] + delta[:, 0] / mesh.counts
    assert accepted.min() >= -1.0e-15
