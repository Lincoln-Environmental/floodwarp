"""FV1 start-time stage forcing checked against public boundary setters."""
import numpy as np
import pytest

from floodwarp.hydraulic_adjoint import HydraulicLinearization, Observation
from floodwarp.inputs import terrain_from_array
from floodwarp.model import advance, create_model


def test_fv1_stages_and_knots():
    rng = np.random.default_rng(365)
    shape = 6, 11
    terrain = terrain_from_array(elevation=rng.uniform(0., .01, shape), dx=1., dy=.8,
                                 row_order="south_to_north", vertical_datum="datum")
    initial = rng.uniform(.12, .18, shape)
    manning = rng.uniform(.02, .04, shape)
    tx = np.array([0., .045, .157, .23])
    ty = np.array([0., .078, .133, .24])
    d = dict(levels_x=rng.normal(0., .015, 4), levels_y=rng.normal(0., .015, 4),
             manning=rng.normal(0., .005, initial.size))

    def build(delta):
        bx, by = np.zeros((6, 12), int), np.zeros((7, 11), int)
        bx[:, 0], bx[:, -1] = 3, 1
        by[0], by[-1] = 1, 3
        sx = np.array([.2, .18, .157, .21])+delta*d["levels_x"]
        sy = np.array([.11, .08, .133, .14])+delta*d["levels_y"]
        return create_model(terrain=terrain, device="cpu", solver_method="fv1", stage_datum="datum",
                            initial_depth=initial, manning_n=manning+delta*d["manning"].reshape(shape),
                            explicit_maximum_dt=.035, boundary_qx=bx, boundary_qy=by,
                            stage_series_qx=(tx, sx), stage_series_qy=(ty, sy))

    def reference(delta):
        m = build(delta)
        s = m.solver
        # Independent original public setter path, using all knot times.
        samples = []
        for end in (.09, .23):
            while s.time < end:
                x, y = np.interp(s.time, *m.stage_series_x), np.interp(s.time, *m.stage_series_y)
                s.set_boundary_stage_qx(stage=np.full((6, 12), x))
                s.set_boundary_stage_qy(stage=np.full((7, 11), y))
                until = min(end, tx[tx > s.time].min(), ty[ty > s.time].min())
                s.step(remaining_time=until-s.time)
            samples.append(s.get_water_depth().ravel())
        return np.concatenate([*samples, s.get_qx().ravel(), s.get_qy().ravel()])

    m = build(0.)
    nodes = np.arange(initial.size)
    rows = [Observation(.09, nodes), Observation(.23, nodes),
            Observation(.23, np.arange(72), "flux_x"), Observation(.23, np.arange(77), "flux_y")]
    path = HydraulicLinearization(m.solver, rows, checkpoint_budget=2,
                                  stage_series_qx=m.stage_series_x, stage_series_qy=m.stage_series_y)
    np.testing.assert_array_equal(path.predictions, reference(0.))
    np.testing.assert_allclose(path.replay(), path.predictions, rtol=1.e-13, atol=1.e-15)
    public = build(0.)
    advance(model=public, end_time=.09)
    advance(model=public, end_time=.23)
    np.testing.assert_array_equal(public.solver.get_water_depth(), m.solver.get_water_depth())
    for t in (*tx[:-1], *ty[:-1]):
        assert t in path.schedule[:, 0]
    tangent = path.jvp(d)
    w = rng.normal(size=tangent.size)
    reverse = path.vjp(w, fields=d)
    dual = sum(np.vdot(value, reverse[name]) for name, value in d.items())
    np.testing.assert_allclose(tangent @ w, dual, rtol=1.e-11, atol=1.e-13)
    for eps in (1.e-4, 2.e-5):
        fd = (reference(eps) - reference(-eps))/(2*eps)
        error = np.linalg.norm(tangent-fd)/np.linalg.norm(fd)
        print(eps, error)
        assert error < 1.e-7
    with pytest.raises(ValueError, match="Unsupported hydraulic control"):
        path.jvp(dict(stages_x=np.ones(72)))
