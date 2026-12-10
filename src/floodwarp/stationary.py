"""Storage-free, cell-centred shallow-water equations, in SI units.

A StationarySWE owns its hydraulic fields and workspace. Its Hancock grid
supplies geometry, fixed boundary data, and the shared production kernels.
"""

from contextlib import nullcontext

import numpy as np
import warp as wp

from floodwarp import fv2_kernels as kernels
from floodwarp.fv1_plus_kernels import slopes_predict
from floodwarp.fv2_solver import HancockSolver


@wp.kernel
def _scale_slopes(
    sx: wp.array(dtype=wp.vec4d), sy: wp.array(dtype=wp.vec4d), factor: wp.array(dtype=wp.float64)
):
    i = wp.tid()
    sx[i] = sx[i] * factor[0]
    sy[i] = sy[i] * factor[0]


@wp.kernel
def _cell_balance(
    q: wp.array(dtype=wp.vec3d),
    active: wp.array(dtype=int),
    sx: wp.array(dtype=wp.vec4d),
    sy: wp.array(dtype=wp.vec4d),
    fx: wp.array(dtype=wp.vec3d),
    fy: wp.array(dtype=wp.vec3d),
    px: wp.array(dtype=wp.vec2d),
    py: wp.array(dtype=wp.vec2d),
    rain: wp.array(dtype=wp.float64),
    capacity: wp.array(dtype=wp.float64),
    roughness: wp.array(dtype=wp.float64),
    residual: wp.array(dtype=wp.vec3d),
    film: wp.array(dtype=wp.vec2d),
    uptake: wp.array(dtype=wp.float64),
    nx: int,
    dx: wp.float64,
    dy: wp.float64,
    g: wp.float64,
    dry: wp.float64,
    mixed_manning: int,
    carry: int,
):
    k = wp.tid()
    zero = wp.float64(0.0)
    film[k] = wp.vec2d(zero)
    if active[k] == 0:
        residual[k] = wp.vec3d(zero)
        uptake[k] = zero
        return
    w = k + k / nx
    h = q[k][0]
    flow = -kernels.spatial_update(
        wp.vec3d(zero),
        h,
        wp.float64(1.0),
        dx,
        dy,
        g,
        sx[k][0],
        sy[k][0],
        fx[w],
        fx[w + 1],
        fy[k],
        fy[k + nx],
        px[w][1],
        px[w + 1][0],
        py[k][1],
        py[k + nx][0],
    )
    sink = capacity[k]
    if h == zero:
        # An empty donor has no outward flux. Gross incoming face rates and
        # the distributed source fund uptake without any numerical storage.
        incident = (wp.max(fx[w][0], zero) + wp.max(-fx[w + 1][0], zero)) / dx
        incident += (wp.max(fy[k][0], zero) + wp.max(-fy[k + nx][0], zero)) / dy
        if carry != 0:
            sink = wp.min(sink, incident + rain[k])
        else:
            first = wp.float64(0.5) * wp.min(sink, rain[k])
            sink = first + wp.min(wp.float64(0.5) * sink, incident + rain[k] - first)
    uptake[k] = sink
    flow[0] += sink - rain[k]
    if h > dry:
        m = wp.vec2d(q[k][1], q[k][2])
        drag = g * roughness[k] * roughness[k] * wp.length(m) / kernels.manning_power(h, mixed_manning)
        flow[1] += (drag + sink / h) * m[0]
        flow[2] += (drag + sink / h) * m[1]
    else:
        if h > zero:
            film[k] = wp.vec2d(flow[1], flow[2])
        # The production projection enforces zero momentum on this branch.
        rate = wp.sqrt(g * dry) / wp.min(dx, dy)
        flow[1] = rate * q[k][1]
        flow[2] = rate * q[k][2]
    residual[k] = flow


class StationarySWE:
    """Stationary contact-HLL operator with fixed sources and hydraulic boundaries.

    Construct from a fresh Hancock grid configured with fixed WALL, FREE or
    STAGE faces. Optional prescribed cells are hydraulic reservoirs with fixed
    conservative state. Their interface faces count as domain boundary flux.
    """

    def __init__(self, *, surface, order=None, source=None, infiltration=None, prescribed=None, graphs=True):
        if not isinstance(surface, HancockSolver) or order not in (None, 1, 2):
            raise ValueError("stationary SWE needs a Hancock grid and spatial order 1 or 2")
        if surface._structures or any(value is not None for value in surface._stage_identity.values()):
            raise ValueError("stationary boundaries must be fixed and structure-free")
        if not surface._continuous_wet_dry:
            raise ValueError("select the continuous Hancock wet/dry formulation")
        self.surface = surface
        self.order = surface.spatial_order if order is None else order
        self.shape = (surface.ny, surface.nx)
        self.active = surface._active.copy()
        self.prescribed = (
            np.zeros(self.shape, dtype=bool)
            if prescribed is None
            else np.asarray(prescribed, dtype=bool).copy()
        )
        if self.prescribed.shape != self.shape or np.any(self.prescribed & ~self.active):
            raise ValueError("prescribed cells must belong to the active grid")
        self.domain = self.active & ~self.prescribed
        if not self.domain.any():
            raise ValueError("no free hydraulic cells")
        self.device = surface.device
        self.xp = np
        self.stream = nullcontext()
        if self.device.is_cuda:
            import cupy

            self.xp = cupy
            self.stream = cupy.cuda.Stream.from_external(wp.get_stream(device=self.device))
        self.q = wp.zeros_like(surface.q)
        self.r = wp.empty_like(self.q)
        self.mid = wp.empty_like(self.q)
        self.inverse = wp.empty_like(surface._inverse)
        self.mid_inverse = wp.empty_like(self.inverse)
        self.slopes = [wp.zeros_like(x) for x in surface._slopes]
        self.flags = wp.zeros_like(surface._shock_flags)
        self.fallback = wp.zeros_like(surface._predictor_fallback)
        self.faces = [wp.zeros_like(surface._fields["flux_" + axis]) for axis in ("x", "y")]
        self.pressures = [wp.empty_like(surface._fields["pressure_" + axis]) for axis in ("x", "y")]
        self.ctrl = wp.zeros_like(surface.ctrl)
        self.empty = wp.empty(0, dtype=int, device=self.device)
        self.sample = wp.zeros(2, dtype=wp.float64, device=self.device)
        self.source = wp.zeros(self.q.size, dtype=wp.float64, device=self.device)
        self.capacity = wp.zeros_like(self.source)
        self.uptake = wp.empty_like(self.source)
        self.film = wp.empty(self.q.size, dtype=wp.vec2d, device=self.device)
        self._trace_factor = wp.ones(1, dtype=wp.float64, device=self.device)
        if (
            np.any(surface._rates != surface._rates[0])
            or surface.surface_evaporation
            or np.any(surface._fields["f0"].numpy())
            or np.any(surface._fields["conductivity"].numpy())
        ):
            raise ValueError("stationary forcing requires fixed distributed rates")
        fixed_rain = (
            surface._fields["rain"].numpy() + surface._rates[0] * surface._fields["multiplier"].numpy()
        )
        self.set_forcing(
            source=fixed_rain.reshape(self.shape) if source is None else source,
            infiltration=surface._fields["infil"].numpy().reshape(self.shape)
            if infiltration is None
            else infiltration,
        )
        self.graphs = {}
        self._enqueue(freeze=False)
        if self.device.is_cuda and graphs:
            for freeze in (False, True, "traces"):
                with wp.ScopedCapture(device=self.device) as capture:
                    self._enqueue(freeze=freeze)
                self.graphs[freeze] = capture.graph
        self.state = self._view(array=self.q)
        self.residual = self._view(array=self.r)
        self.film_force = self._view(array=self.film)

    @classmethod
    def from_grid(
        cls,
        *,
        bed_elevation,
        manning_n,
        active_mask,
        dx,
        dy,
        device="cpu",
        order=2,
        source=0.0,
        infiltration=0.0,
        boundary_x=None,
        boundary_y=None,
        stage_x=None,
        stage_y=None,
        prescribed=None,
        graphs=True,
        **hydraulic_options,
    ):
        """Build an independent fixed-forcing grid. Boundary arrays use Hancock face codes."""
        ny, nx = np.shape(bed_elevation)
        surface = HancockSolver(
            ny=ny,
            nx=nx,
            dx=dx,
            dy=dy,
            bed_elevation=bed_elevation,
            manning_n=manning_n,
            active_mask=active_mask,
            device=device,
            spatial_order=order,
            wet_dry_formulation="continuous",
            routed_contact_infiltration=True,
            **hydraulic_options,
        )
        if boundary_x is not None:
            surface.set_boundary_type_qx(boundary_type=boundary_x)
        if boundary_y is not None:
            surface.set_boundary_type_qy(boundary_type=boundary_y)
        if stage_x is not None:
            surface.set_boundary_stage_qx(stage=stage_x)
        if stage_y is not None:
            surface.set_boundary_stage_qy(stage=stage_y)
        surface.set_source_rates(rain=source, infil=infiltration)
        return cls(surface=surface, order=order, prescribed=prescribed, graphs=graphs)

    def _view(self, *, array):
        return self.xp.asarray(array) if self.device.is_cuda else array.numpy()

    def set_forcing(self, *, source, infiltration):
        """Set constant, nonnegative distributed rates (m/s); source adds zero momentum."""
        for target, value in ((self.source, source), (self.capacity, infiltration)):
            field = np.broadcast_to(np.asarray(value, dtype=float), self.shape)
            if not np.all(np.isfinite(field)) or np.any(field < 0.0):
                raise ValueError("source and infiltration capacity must be finite and nonnegative")
            target.assign(np.ascontiguousarray(np.where(self.active, field, 0.0).ravel()))

    def _enqueue(self, *, freeze):
        s = self.surface
        f = s._fields

        def launch(kernel, dim, args):
            wp.launch(kernel=kernel, dim=dim, inputs=args, device=self.device)

        self.ctrl.zero_()
        launch(kernels.inverse_depth, self.q.size, [self.q, self.inverse, s.dry_depth, self.empty])
        face_q, inverse = self.q, self.inverse
        if self.order == 2 and freeze != "traces":
            if self.flags.size and not freeze:
                self.flags.zero_()
                launch(
                    kernels.mark_compressive_stencils,
                    self.q.size,
                    [self.q, f["active"], self.flags, s.nx, s.ny, s.dry_depth, s.gravity, self.empty],
                )
            launch(
                slopes_predict,
                self.q.size,
                [
                    self.q,
                    self.mid,
                    self.inverse,
                    self.mid_inverse,
                    *self.slopes,
                    f["active"],
                    self.fallback,
                    self.ctrl,
                    s.dx,
                    s.dy,
                    s.gravity,
                    s.dry_depth,
                    s.cfl,
                    s._mixed_predictor,
                    self.flags,
                    f["bed"],
                    s.nx,
                    s.ny,
                    s._limiter_code,
                    f["types_x"],
                    f["types_y"],
                    int(s.free_boundary_reconstruction == "one_sided"),
                    1,
                    self.empty,
                ],
            )
            launch(_scale_slopes, self.q.size, [*self.slopes, self._trace_factor])
            face_q, inverse = self.mid, self.mid_inverse
        for i, (axis, spacing) in enumerate((("x", s.dx), ("y", s.dy))):
            launch(
                kernels.faces,
                self.faces[i].size,
                [
                    face_q,
                    inverse,
                    f["bed"],
                    f["active"],
                    self.slopes[i],
                    f["types_" + axis],
                    f["stages_" + axis],
                    self.sample,
                    self.ctrl,
                    self.faces[i],
                    self.pressures[i],
                    s.nx,
                    s.ny,
                    i,
                    spacing,
                    s.gravity,
                    s.dry_depth,
                    s.cfl,
                    s._stage_momentum_mode,
                    s._flux_mode,
                    1,
                    s._mixed_flux,
                    1,
                    self.empty,
                    self.empty,
                ],
            )
        launch(
            _cell_balance,
            self.q.size,
            [
                self.q,
                f["active"],
                *self.slopes,
                *self.faces,
                *self.pressures,
                self.source,
                self.capacity,
                f["manning"],
                self.r,
                self.film,
                self.uptake,
                s.nx,
                s.dx,
                s.dy,
                s.gravity,
                s.dry_depth,
                s._mixed_manning,
                int(s._routed_contact_infiltration),
            ],
        )

    def evaluate(self, *, freeze=False):
        if self.graphs:
            wp.capture_launch(graph=self.graphs[freeze])
        else:
            self._enqueue(freeze=freeze)

    def set_state(self, *, q):
        field = np.asarray(q, dtype=float)
        if field.shape != (*self.shape, 3) or not np.isfinite(field).all() or np.any(field[..., 0] < 0.0):
            raise ValueError("expected admissible (ny,nx,3) conservative fields")
        if np.any(field[~self.active] != 0.0) or np.any(
            field[..., 1:][field[..., 0] <= self.surface.dry_depth] != 0.0
        ):
            raise ValueError("inactive storage or momentum at hydraulic dryness")
        self.q.assign(np.ascontiguousarray(field.reshape(-1, 3)))
        self.evaluate()

    def diagnostics(self, *, regions=None):
        """Independently sum oriented boundary fluxes, sources and local continuity."""
        s = self.surface
        domain = self.domain
        r = self.r.numpy().reshape(*self.shape, 3)
        h = self.q.numpy()[:, 0].reshape(self.shape)
        film = self.film.numpy().reshape(*self.shape, 2)
        fx = self.faces[0].numpy()[:, 0].reshape(s.ny, s.nx + 1)
        fy = self.faces[1].numpy()[:, 0].reshape(s.ny + 1, s.nx)
        source = self.source.numpy().reshape(self.shape)
        take = self.uptake.numpy().reshape(self.shape)
        capacity = self.capacity.numpy().reshape(self.shape)
        mobile = self.q.numpy()[:, 1:].reshape(*self.shape, 2)
        incident = (np.maximum(fx[:, :-1], 0.0) + np.maximum(-fx[:, 1:], 0.0)) / s.dx
        incident += (np.maximum(fy[:-1], 0.0) + np.maximum(-fy[1:], 0.0)) / s.dy
        empty = domain & (h == 0.0)
        films = domain & (h > 0.0) & (h <= s.dry_depth)
        dry_or_film = domain & (h <= s.dry_depth)
        area = s.dx * s.dy

        def budget(mask):
            x = -np.diff(np.pad(mask.astype(int), ((0, 0), (1, 1))), axis=1) * fx * s.dy
            y = -np.diff(np.pad(mask.astype(int), ((1, 1), (0, 0))), axis=0) * fy * s.dx
            incoming = -min(0.0, np.minimum(x, 0.0).sum() + np.minimum(y, 0.0).sum())
            outgoing = np.maximum(x, 0.0).sum() + np.maximum(y, 0.0).sum()
            supply = source[mask].sum() * area
            sink = take[mask].sum() * area
            net = outgoing - incoming + sink - supply
            gross = max(outgoing + sink, incoming + supply)
            return dict(
                export_m3_s=float(outgoing),
                inflow_m3_s=float(incoming),
                source_m3_s=float(supply),
                infiltration_m3_s=float(sink),
                defect_m3_s=float(net),
                relative_defect=float(net / gross) if gross else 0.0,
                assembly_error_m3_s=float(r[..., 0][mask].sum() * area - net),
            )

        mass = r[..., 0][domain]
        wave = np.sqrt(s.gravity * np.maximum(h[domain], s.dry_depth))
        momentum = np.linalg.norm(r[..., 1:][domain], axis=1) / wave
        film_load = np.linalg.norm(film[domain], axis=1) / wave
        return dict(
            continuity_rms_m_s=float(np.sqrt(np.mean(mass**2))),
            continuity_max_m_s=float(np.max(abs(mass))),
            scaled_momentum_rms_m_s=float(np.sqrt(np.mean(momentum**2))),
            scaled_momentum_max_m_s=float(momentum.max()),
            film_force_max_m2_s2=float(np.abs(film[domain]).max()),
            scaled_film_max_m_s=float(film_load.max()),
            storage_m3=float(h[domain].sum() * area),
            momentum_rms_m2_s2=np.sqrt(np.mean(r[..., 1:][domain] ** 2, axis=0)).tolist(),
            wet_dry=dict(
                wet_cells=int(np.count_nonzero(domain & (h > s.dry_depth))),
                film_cells=int(films.sum()),
                zero_depth_cells=int(empty.sum()),
                constrained_momentum_max_m2_s=float(np.max(abs(mobile[dry_or_film]), initial=0.0)),
                infiltration_capacity_excess_m_s=float(np.max(take[domain] - capacity[domain], initial=0.0)),
                empty_supply_excess_m_s=float(np.max((take - source - incident)[empty], initial=0.0)),
                unfunded_demand_m3_s=float(np.sum((capacity - take)[empty]) * area),
            ),
            hydraulic_boundary_valid=bool(self.ctrl.numpy()[7] == 0.0),
            global_balance=budget(domain),
            regions={}
            if regions is None
            else {str(label): budget(domain & (regions == label)) for label in np.unique(regions[domain])},
        )

    def solve(
        self, *, q, reconstruction_continuation=False, max_iterations=70, wall_limit_s=None, **controls
    ):
        """Solve the original equations. Optional slope continuation uses one total budget."""
        from time import perf_counter
        from floodwarp.stationary_newton import solve_stationary

        if not reconstruction_continuation or self.order == 1:
            return solve_stationary(
                operator=self, q=q, max_iterations=max_iterations, wall_limit_s=wall_limit_s, **controls
            )
        if wall_limit_s is not None and wall_limit_s <= 0.0:
            raise ValueError("wall_limit_s must be positive")
        start = perf_counter()
        remaining = max_iterations
        state = q
        history = []
        try:
            for factor in (0.0, 0.5, 0.85, 1.0):
                self._trace_factor.fill_(factor)
                budget = remaining if factor == 1.0 else min(remaining, max_iterations // 4)
                seconds = (
                    None
                    if wall_limit_s is None
                    else max(np.finfo(float).eps, wall_limit_s - (perf_counter() - start))
                )
                result = solve_stationary(
                    operator=self, q=state, max_iterations=budget, wall_limit_s=seconds, **controls
                )
                for row in result.history:
                    row["reconstruction_fraction"] = factor
                history.extend(result.history)
                remaining -= len(result.history)
                state = result.state
            result.history = history
            result.wall_s = perf_counter() - start
            return result
        finally:
            self._trace_factor.fill_(1.0)
            self.evaluate()
