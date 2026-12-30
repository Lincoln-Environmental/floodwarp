"""Experimental cell-centred full-SWE MUSCL/SSP-RK2 solver."""

import numpy as np
import warp as wp

from floodwarp import hancock_tiles
from floodwarp import full_swe_kernels as fv1
from floodwarp import fv2_kernels as k
from floodwarp.solver_defaults import DEFAULT_FULL_SWE_FLUX, DEFAULT_HANCOCK_LIMITER
from floodwarp.full_swe_solver import FullSWESolver


class FV2Solver(FullSWESolver):
    method_name = "fv2"
    integration = "ssprk2_strang_drag"
    _geometric_timestep = 0
    _routed_contact_infiltration = False
    _pressure = None

    def __init__(
        self, *, limiter="mc", execution_mode="dense", structures=(), flux_scheme=DEFAULT_FULL_SWE_FLUX,
        free_boundary_reconstruction=None, manning_precision="fp64", flux_precision="fp64",
        predictor_precision="fp64", **options
    ):
        """Configure the MUSCL scheme and source arithmetic.

        :param manning_precision: Hancock can evaluate the depth power in
            the Manning denominator with "fp32_power". "fp64" uses double
            precision throughout. State, geometry and water ledgers use FP64.
        :param flux_precision: "fp32_wet" uses mixed arithmetic on fully
            wet interior Hancock contact-HLL faces. "fp64" uses FP64 fluxes.
        :param predictor_precision: "fp32_advection" evaluates Hancock
            velocity slopes and predictor momentum advection in FP32.
            Depth, pressure and the accepted state update use FP64.
        """
        if structures:
            raise ValueError(
                f"{self.method_name} does not support culvert exchange or pump stations. "
                "Select solver_method='hancock' for full-SWE structures."
            )
        if limiter not in ("mc", "minmod", "adaptive"):
            raise ValueError(f"{self.method_name} requires limiter mc, minmod or adaptive")
        if manning_precision not in ("fp64", "fp32_power"):
            raise ValueError("manning_precision requires fp64 or fp32_power")
        if manning_precision == "fp32_power" and self.method_name != "fv1_hancock":
            raise ValueError("Mixed Manning arithmetic requires Hancock")
        self.manning_precision = manning_precision
        self._mixed_manning = int(manning_precision == "fp32_power")
        if flux_precision not in ("fp64", "fp32_wet"):
            raise ValueError("flux_precision requires fp64 or fp32_wet")
        if flux_precision == "fp32_wet" and (self.method_name != "fv1_hancock" or flux_scheme != "contact_hll"):
            raise ValueError("Mixed face arithmetic requires Hancock with contact_hll")
        self.flux_precision = flux_precision
        self._mixed_flux = int(flux_precision == "fp32_wet")
        if predictor_precision not in ("fp64", "fp32_advection"):
            raise ValueError("predictor_precision requires fp64 or fp32_advection")
        if predictor_precision == "fp32_advection" and not self._mixed_flux:
            raise ValueError("Mixed predictor arithmetic requires Hancock with fp32_wet face flux")
        self.predictor_precision = predictor_precision
        self._mixed_predictor = int(predictor_precision == "fp32_advection")
        if flux_scheme != "contact_hll" and not (
            self.method_name == "fv1_hancock" and flux_scheme == "low_froude_hll"
        ):
            raise ValueError(f"{self.method_name} does not support {flux_scheme!r}. "
                             "Use contact_hll or explicitly select FV1 for its alternative fluxes.")
        self.limiter = limiter
        if free_boundary_reconstruction is None:
            free_boundary_reconstruction = "constant" if self.method_name == "fv1_muscl_euler" else "one_sided"
        if free_boundary_reconstruction not in ("constant", "one_sided"):
            raise ValueError("FREE boundary reconstruction requires constant or one_sided")
        self.free_boundary_reconstruction = free_boundary_reconstruction
        self._limiter_code = {"minmod": 0, "mc": 1, "adaptive": 2}[limiter]
        super().__init__(execution_mode=execution_mode, flux_scheme=flux_scheme, **options)
        directional = getattr(self, "cfl_policy", "legacy") == "directional"
        control_size = k.DIRECTIONAL_CONTROL_SIZE if directional else k.LEGACY_CONTROL_SIZE
        self.ctrl = wp.zeros(control_size, dtype=wp.float64, device=self.device)
        compact = int(getattr(self, "compact_step", False))
        self._allocate_muscl_workspace(compact)
        self._fields["fv2_cfl_predictor"] = wp.zeros(1, dtype=wp.float64, device=self.device)
        self._stage_series = {}
        self._stage_identity = {}
        self._samples = [wp.zeros(2, dtype=wp.float64, device=self.device) for _ in range(2)]
        self.set_stage_series(axis="x", series=None)
        self.set_stage_series(axis="y", series=None)
        self._diagnostics = None
        self._structures = None
        if compact and self._tiles is not None and self._hybrid is None:
            # The first trial scans every seed. A fresh model has no
            # previously occupied tiles to clear (zero fluxes, unit theta).
            # Reconfiguration and restore still force a full first sweep.
            self._tiles.previous.zero_()

    def _allocate_muscl_workspace(self, compact):
        count = self.nx * self.ny
        self._start = wp.zeros(count, dtype=wp.vec3d, device=self.device)
        self._stage = wp.zeros(count, dtype=wp.vec3d, device=self.device)
        # All neighbour reads finish in face kernels. The final Euler update
        # only reads its own cell and can overwrite the first-stage state.
        self._end = self._stage
        if self.method_name == "fv1_hancock":
            self._predicted = self._stage
            self._fuse_prediction = True
            self._predictor_fallback = wp.zeros(count, dtype=wp.uint8, device=self.device)
        self._shock_flags = wp.zeros(
            count if self.limiter == "adaptive" else 0, dtype=wp.int32, device=self.device
        )
        self._inverse = wp.empty(count, dtype=wp.float64, device=self.device)
        # Once Hancock has reconstructed the midpoint, _inverse is dead
        # until split_sources overwrites it on the next trial. Reuse those
        # eight bytes per cell for a bounded (cell, outgoing faces) list.
        self._donors = self._inverse.view(dtype=wp.vec2i)
        self._donor_count = wp.zeros(compact, dtype=wp.int32, device=self.device)
        self._step_scale = wp.empty(compact, dtype=wp.vec2d, device=self.device)
        self._slopes = [wp.zeros(count, dtype=wp.vec4d, device=self.device) for _ in range(2)]
        self._amounts = wp.zeros(count, dtype=wp.vec2d, device=self.device)
        self._flux = [
            [wp.zeros_like(self._fields["flux_" + axis]) for axis in ("x", "y")]
            for _ in range(2 if self.method_name == "fv2" else 1)
        ]

    def configure_execution(self, *, mode, tile_size=8, dense_fraction=0.65):
        if self._pressure is not None and mode != "dense":
            raise ValueError("Semi-implicit gravity requires dense execution")
        if mode == "tiles" and self.method_name != "fv1_hancock":
            raise ValueError("Tile scheduling requires Hancock")
        if mode not in ("dense", "sparse", "dynamic", "tiles", "hybrid"):
            raise ValueError("Unknown execution mode. Choose dense, sparse, dynamic, tiles or hybrid.")
        hybrid = mode == "hybrid"
        if hybrid and (self.method_name != "fv1_hancock" or not self.compact_step
                       or self._flux_mode != 1 or self._mixed_flux or self.limiter != "adaptive"
                       or self.free_boundary_reconstruction != "one_sided"):
            raise ValueError("Hybrid execution requires compact adaptive Hancock with FP64 contact_hll "
                             "and one_sided reconstruction")
        if hybrid and type(self)._stage_forcing is not FV2Solver._stage_forcing:
            # A manufactured midpoint residual can change a film after
            # partitioning. Its faces must be assembled after that residual.
            raise ValueError("Hybrid execution does not support custom midpoint forcing")
        if hybrid and not 0.0 < dense_fraction <= 1.0:
            raise ValueError("Hybrid dense_fraction must be in (0, 1]")
        if hybrid and tile_size != 8:
            raise ValueError("Hybrid execution uses fixed 32 by 4 source tiles. Omit tile_size.")
        if tile_size != 8 or (not hybrid and dense_fraction != .65):
            raise ValueError(f"{self.method_name} does not use FV1 tile_size or dense_fraction tuning. "
                             "Omit these overrides or select solver_method='fv1'.")
        self._hybrid = None
        if hybrid:
            from floodwarp.hancock_hybrid import HybridTiles

            self._hybrid = HybridTiles(nx=self.nx, ny=self.ny, device=self.device,
                                       dense_fraction=dense_fraction)
        self._tiles = self._hybrid
        if mode == "tiles":
            self._tiles = hancock_tiles.HancockTiles(
                nx=self.nx, ny=self.ny, device=self.device, cpu_raster=True,
            )
        self._omit_dry = int(mode != "dense")
        self._dynamic = mode == "dynamic"
        dense = wp.empty(0, dtype=wp.int32, device=self.device)
        self._work_indices = [dense, dense, dense]
        self._face_tiles = [dense, dense]
        if self._dynamic:
            self._face_tiles = [
                wp.zeros(
                    1 + (self._fields["flux_" + axis].size + k.TILE_FACES - 1) // k.TILE_FACES,
                    dtype=wp.int32,
                    device=self.device,
                )
                for axis in ("x", "y")
            ]
        if self._tiles is None and self._omit_dry and not self._active.all():
            mask = self._active
            live_x = np.pad(mask, ((0, 0), (1, 0))) | np.pad(mask, ((0, 0), (0, 1)))
            live_y = np.pad(mask, ((1, 0), (0, 0))) | np.pad(mask, ((0, 1), (0, 0)))
            self._work_indices = [
                wp.array(np.flatnonzero(live).astype(np.int32), dtype=wp.int32, device=self.device)
                for live in (mask, live_x, live_y)
            ]
        self._boundary_faces = None
        if (getattr(self, "compact_step", False) and not self._dynamic
                and self._flux_mode == 1 and not self._mixed_flux and (hybrid or self.q.size >= 4096)):
            # The active mask is immutable across steps and restarts. On
            # fragmented masks keep the single pass and cap list memory
            # at one byte per raster cell across the two directions. The
            # opt-in hybrid kernels always own interiors, even on small grids.
            edges = []
            remaining = self.q.size // 4
            for axis in (1, 0):
                exposed = np.diff(self._active, axis=axis, prepend=False, append=False)
                remaining -= np.count_nonzero(exposed)
                if remaining < 0 and not hybrid:
                    break
                edges.append(np.flatnonzero(exposed).astype(np.int32))
            else:
                self._boundary_faces = [wp.array(a, dtype=wp.int32, device=self.device) for a in edges]
        self.execution_mode = mode
        self._graph = None

    def execution_diagnostics(self):
        if self._tiles is not None:
            return self._tiles.diagnostics()
        return dict(
            execution="dynamic_face_tiles"
            if self._dynamic
            else ("active_mask_and_dry_face_omission" if self._omit_dry else "dense_uniform"),
            storage="dense",
            scheduling_bytes=sum(a.capacity for a in (*self._work_indices, *self._face_tiles)),
            scheduled_indices=[a.size for a in self._work_indices],
        )

    def set_stage_series(self, *, axis, series):
        if axis not in ("x", "y"):
            raise ValueError("Unknown stage axis")
        if series is None:
            times = levels = np.zeros(1)
            self._samples[0 if axis == "x" else 1].zero_()
        else:
            times, levels = [np.asarray(v, dtype=float) for v in series]
            if (
                times.ndim != 1
                or levels.shape != times.shape
                or times.size < 2
                or np.any(np.diff(times) <= 0)
                or not np.isfinite(times).all()
                or not np.isfinite(levels).all()
            ):
                raise ValueError("FV2 stage series requires increasing times and finite levels")
        self._stage_identity[axis] = [times.tolist(), levels.tolist()] if series is not None else None
        self._stage_series[axis] = [
            wp.array(v, dtype=wp.float64, device=self.q.device) for v in (times, levels)
        ]
        self._graph = None

    def track_reconstruction(self, *, depth_edges):
        from floodwarp.fv2_diagnostics import ReconstructionDiagnostics

        if self.method_name != "fv2" and depth_edges is not None:
            raise ValueError("RK stage reconstruction diagnostics require fv2")
        if depth_edges is None:
            self._diagnostics = None
            self._end = self._stage
        else:
            probe = ReconstructionDiagnostics(solver=self, depth_edges=depth_edges)
            if self._end is self._stage:
                # Accepted-step diagnostics need both pre-Euler stage states.
                self._end = wp.empty_like(self._stage)
            self._diagnostics = probe
        self._graph = None
        return self._diagnostics

    def _configuration(self):
        configuration = dict(
            super()._configuration(),
            method=self.method_name,
            limiter=self.limiter,
            reconstruction="muscl_ordered_bed_velocity_v2",
            integration=self.integration,
            stage_forcing=self._stage_identity.copy(),
        )
        if self.limiter == "adaptive":
            configuration["shock_sensor"] = "compressive_froude_band_one_cell_halo_v1"
        if self.free_boundary_reconstruction == "one_sided":
            configuration["free_boundary_reconstruction"] = "one_sided"
        if self._mixed_manning:
            configuration["manning_precision"] = self.manning_precision
        if self._mixed_flux:
            configuration["flux_precision"] = self.flux_precision
        if self._mixed_predictor:
            configuration["predictor_precision"] = self.predictor_precision
        return configuration

    def restore_state(self, *, state):
        if state["configuration"].get("reconstruction") == "muscl_eta_bed_velocity_v1":
            raise ValueError(
                "Checkpoint configuration uses superseded FV2 bed traces that can reverse a slope"
            )
        super().restore_state(state=state)
        if self._tiles is not None:
            self._tiles.previous.fill_(1)

    def numerical_configuration(self):
        return dict(solver_method=self.method_name, **self._configuration())

    def _launch(self, kernel, count, inputs):
        if self._pressure is not None:
            self._pressure.launch(kernel, *inputs, dim=count)
            return
        wp.launch(kernel=kernel, dim=count, inputs=inputs, device=self.device)

    def _launch_grid(self, kernel, count, inputs, *, layout):
        if kernel is k.slopes:
            inputs = [*inputs, self._metrics]
        ranged = getattr(kernel, "ranged", False)
        if self._hybrid is not None and hasattr(kernel, "channel_kernel"):
            runs = self._hybrid.runs
            self._launch(kernel.channel_kernel, runs.stride, [*inputs, runs])
            return
        if self._tiles is not None:
            grid = self._tiles.grids[layout]
            self._launch(kernel.tile_kernel, grid.stride if ranged else self._tiles.threads, [*inputs, grid])
            return
        indices = self._work_indices[layout]
        threads = indices.size or count
        if ranged and self.device.is_cpu:
            threads = (threads + hancock_tiles.CPU_BATCH - 1) // hancock_tiles.CPU_BATCH
        self._launch(kernel, threads, [*inputs, indices])

    def _stage_forcing(self, *, dest, stage):
        """Validation subclasses can add a prescribed manufactured residual here."""

    def _explicit_faces(self, q, stage, compact):
        f, ctrl, n = self._fields, self.ctrl, self.q.size
        # The pressure path has already excluded speeds above 0.5 sqrt(g h).
        # Only explicit trials can reach the 0.8 sqrt(g h) compression test.
        if self._shock_flags.size:
            self._launch_grid(
                k.mark_compressive_stencils,
                n,
                [q, f["active"], self._shock_flags, self.nx, self.ny, self.dry_depth, self.gravity],
                layout=0,
            )
        if self.method_name != "fv1_hancock" or not self._fuse_prediction:
            self._launch_grid(
                k.slopes,
                n,
                [
                    q,
                    self._inverse,
                    self._shock_flags,
                    f["bed"],
                    f["active"],
                    *self._slopes,
                    self.nx,
                    self.ny,
                    self.dry_depth,
                    self._limiter_code,
                    f["types_x"], f["types_y"], int(self.free_boundary_reconstruction == "one_sided"),
                    self._mixed_predictor,
                ],
                layout=0,
            )
        face_inverse = self._inverse
        face_q = q
        forcing_stage = stage
        if self.method_name == "fv1_hancock":
            from floodwarp.fv1_plus_kernels import adaptive_predict, predict, slopes_predict

            face_q = self._predicted
            forcing_stage = 2
            # The donor budget is overwritten only after every midpoint face is read.
            face_inverse = f["theta"]
            arguments = [
                q,
                face_q,
                self._inverse,
                face_inverse,
                *self._slopes,
                f["active"],
                self._predictor_fallback,
                ctrl,
                self._dx,
                self._dy,
                self.gravity,
                self.dry_depth,
                self.cfl,
            ]
            one_sided = self.free_boundary_reconstruction == "one_sided"
            if not self._fuse_prediction:
                self._launch_grid(predict, n, [*arguments, self._mixed_predictor, self.nx, self._metrics], layout=0)
            elif compact and self.limiter == "adaptive" and one_sided and not self._mixed_predictor:
                arguments.extend([self._shock_flags, f["bed"], self.nx, self.ny, f["types_x"], f["types_y"]])
                self._launch_grid(adaptive_predict, n, [*arguments, self._metrics], layout=0)
            else:
                arguments.extend([self._mixed_predictor, self._shock_flags, f["bed"], self.nx, self.ny])
                arguments.extend([self._limiter_code, f["types_x"], f["types_y"], int(one_sided)])
                self._launch_grid(slopes_predict, n, [*arguments, self._metrics], layout=0)
            if type(self)._stage_forcing is not FV2Solver._stage_forcing:
                self._stage_forcing(dest=face_q, stage=-1)
                self._launch_grid(k.inverse_depth, n, [face_q, face_inverse, self.dry_depth], layout=0)
        if self._boundary_faces is not None:
            self._launch_grid(k.contact_faces, n, [
                face_q, face_inverse, f["bed"], f["active"], *self._slopes, ctrl,
                *self._flux[stage], f["pressure_x"], f["pressure_y"], self.nx,
                self._dx, self._dy, self.gravity, self.dry_depth, self.cfl, self._metrics,
            ], layout=0)
        if self._dynamic:
            self._launch(k.reset_tiles, 1, self._face_tiles)
        for axis, name, spacing in ((0, "x", self._dx), (1, "y", self._dy)):
            if not compact and forcing_stage and self._stage_identity[name] is not None:
                self._launch(
                    k.forcing_time,
                    1,
                    [*self._stage_series[name], self._samples[axis], ctrl, forcing_stage],
                )
            flux = self._flux[stage][axis]
            tiles = self._face_tiles[axis]
            indices = self._work_indices[axis + 1]
            threads = indices.size or flux.size
            if self._tiles is not None:
                indices = self._tiles.grids[axis + 1]
                threads = self._tiles.threads
            if self._dynamic:
                self._launch(
                    k.schedule_faces,
                    tiles.size - 1,
                    [
                        face_q,
                        f["active"],
                        f["types_" + name],
                        flux,
                        f["pressure_" + name],
                        tiles,
                        self.nx,
                        self.ny,
                        axis,
                    ],
                )
                threads = (tiles.size - 1) * k.TILE_FACES
            face_kernel = k.faces.tile_kernel if self._tiles is not None else k.faces
            if self._boundary_faces is not None:
                face_kernel = k.faces
                indices = self._boundary_faces[axis]
                threads = indices.size
            self._launch(
                face_kernel,
                threads,
                [
                    face_q,
                    face_inverse,
                    f["bed"],
                    f["active"],
                    self._slopes[axis],
                    f["types_" + name],
                    f["stages_" + name],
                    self._samples[axis],
                    ctrl,
                    flux,
                    f["pressure_" + name],
                    self.nx,
                    self.ny,
                    axis,
                    spacing,
                    self.gravity,
                    self.dry_depth,
                    self.cfl,
                    self._stage_momentum_mode,
                    self._flux_mode,
                    # Zero-depth native Hancock centres have zero
                    # slopes. The exact dry shortcut excludes stages.
                    1 if compact else self._omit_dry,
                    self._mixed_flux,
                    tiles, self._metrics,
                    indices,
                ],
            )
        return face_q, forcing_stage

    def _enqueue_step(self):
        f = self._fields
        ctrl = self.ctrl
        n = self.nx * self.ny
        compact = self._donor_count.size != 0
        if compact:
            self._launch(k.begin_hancock, 1, [
                ctrl, self._rain_times, self._rain_rates, f["fv2_cfl_predictor"],
                *self._stage_series["x"], self._samples[0], *self._stage_series["y"], self._samples[1],
                self._step_scale, self._donor_count, self._dx, self._dy,
            ])
        else:
            self._launch(fv1.begin_step, 1, [ctrl, self._rain_times, self._rain_rates, len(self._times)])
            self._launch(k.predictor, 1, [ctrl, f["fv2_cfl_predictor"]])
            # Apply both boundary knot limits before any dt-dependent operation.
            for axis, sample in zip(("x", "y"), self._samples, strict=True):
                if self._stage_identity[axis] is not None:
                    self._launch(k.forcing_time, 1, [*self._stage_series[axis], sample, ctrl, 0])
        if self._tiles is not None:
            self._tiles.enqueue(
                solver=self,
                distributed_forcing=type(self)._stage_forcing is not FV2Solver._stage_forcing,
            )
        fields = [
            f["active"],
            f["manning"],
            f["soil"],
            f["rain"],
            f["multiplier"],
            f["infil"],
            f["f0"],
            f["fd"],
            f["conductivity"],
            self._amounts,
        ]
        carry = int(self._routed_contact_infiltration)
        params = [ctrl, self.gravity, self.dry_depth, self._mixed_manning]
        if compact:
            self._launch_grid(k.begin_sources, n, [
                self.q, self._start, self._inverse, self._shock_flags, *fields, *params,
            ], layout=0)
            if self._hybrid is not None:
                self._hybrid.split(self)
        else:
            source_args = [self.q, self._start, self._end, self._inverse, self._shock_flags,
                           *fields, f["rain_sum"], f["maximum"], *params, 0, carry]
            self._launch_grid(k.split_sources, n, [*source_args, 0], layout=0)
        stages = (
            ((self._start, self._stage), (self._stage, self._end))
            if self.method_name == "fv2"
            else ((self._start, self._end),)
        )
        for stage, (q, dest) in enumerate(stages):
            if stage and type(self)._stage_forcing is not FV2Solver._stage_forcing:
                # A manufactured residual may change depth after the Euler kernel.
                self._launch_grid(k.inverse_depth, n, [q, self._inverse, self.dry_depth], layout=0)
            if self._pressure is None:
                face_q, forcing_stage = self._explicit_faces(q, stage, compact)
            else:
                self._pressure.enqueue(self)
                face_q, forcing_stage = self._predicted, 2
            if self.ctrl.size == k.DIRECTIONAL_CONTROL_SIZE:
                self._launch(k.directional_bound, 1, [ctrl, self.cfl])
            self._launch_grid(
                k.donor_budget,
                n,
                [q, f["theta"], *self._flux[stage], ctrl, self.nx, self._dx, self._dy,
                 f["active"], self._donors, self._donor_count, self._metrics],
                layout=0,
            )
            if compact:
                stride = min(n, 8192) if self.device.is_cuda else 1
                self._launch(k.limit_donors, stride, [
                    *self._flux[stage], f["theta"], self._donors, self._donor_count, self.nx, stride,
                ])
            else:
                for axis, flux in enumerate(self._flux[stage]):
                    self._launch_grid(
                        k.limit_faces,
                        flux.size,
                        [flux, f["theta"], f["active"], self.nx, self.ny, axis],
                        layout=axis + 1,
                    )
            self._launch_grid(
                k.euler,
                n,
                [
                    q,
                    face_q,
                    dest,
                    self._inverse,
                    self._shock_flags,
                    stage,
                    f["active"],
                    *self._slopes,
                    *self._flux[stage],
                    f["pressure_x"],
                    f["pressure_y"],
                    ctrl,
                    self.nx,
                    self._dx,
                    self._dy,
                    self.gravity,
                    self.dry_depth,
                    self._step_scale, self._metrics,
                ],
                layout=0,
            )
            self._stage_forcing(dest=dest, stage=forcing_stage)
        self._launch(k.validate_trial, 1, [ctrl, self.minimum_dt])
        if self._diagnostics is not None:
            self._diagnostics.enqueue(solver=self)
        if self._structures is not None:
            self._structures.snapshot(solver=self)
        if self._pumps is not None:
            self._pumps.snapshot(self)
        if compact:
            self._launch_grid(k.end_sources, n, [
                self.q, self._end, *fields, f["rain_sum"], f["maximum"], *params, carry,
            ], layout=0)
            self._launch_grid(k.accept_hancock, n, [
                *self._flux[0], f["flux_x"], f["flux_y"], f["volume_x"], f["volume_y"],
                f["active"], f["inflow"], f["outflow"], ctrl, self.nx, self.ny,
                self._dx, self._dy, self._metrics,
            ], layout=0)
        else:
            self._launch_grid(k.split_sources, n, [*source_args, 1 if self.method_name == "fv2" else 2], layout=0)
            for axis, name, width in ((0, "x", self._dy), (1, "y", self._dx)):
                flux = f["flux_" + name]
                self._launch_grid(
                    k.accept_faces,
                    flux.size,
                    [
                        self._flux[0][axis],
                        self._flux[-1][axis],
                        flux,
                        f["volume_" + name],
                        f["active"],
                        f["inflow"],
                        f["outflow"],
                        ctrl,
                        self.nx,
                        self.ny,
                        axis,
                        width,
                        0, self._metrics,
                    ],
                    layout=axis + 1,
                )
        if self._structures is not None:
            self._structures.enqueue(solver=self)
        if self._pumps is not None:
            self._pumps.enqueue(self, hancock=True)
        if self._tiles is not None:
            self._launch(
                kernel=hancock_tiles.commit_tiles, count=self._tiles.size,
                inputs=[self._tiles.current, self._tiles.previous, self._tiles.previous_rain, ctrl],
            )
        self._launch(k.finish, 1, [
            ctrl, f["fv2_cfl_predictor"], self.condition, f["dt_histogram"], self._geometric_timestep,
        ])

    def _load_extra_step_modules(self):
        if not self._donor_count.size:
            self._load_step_module(fv1)
        self._load_step_module(k)
        if self._tiles is not None:
            self._load_step_module(hancock_tiles)
            if self.device.is_cuda:
                wp.load_module(module=hancock_tiles, device=self.device, block_dim=hancock_tiles.TILE_AREA)
        if self._hybrid is not None:
            from floodwarp import hancock_hybrid

            self._load_step_module(hancock_hybrid)
        if self._structures is not None:
            from floodwarp import hancock_structures

            self._load_step_module(hancock_structures)
        if self._pressure is not None:
            self._pressure.preload()
        if self.method_name == "fv1_hancock":
            from floodwarp import fv1_plus_kernels

            self._load_step_module(fv1_plus_kernels)
        if self._diagnostics is not None:
            from floodwarp import fv2_diagnostics

            self._load_step_module(fv2_diagnostics)

    def _extra_loop_statistics(self, *, control):
        report = dict(rejected_cfl_trials=int(control[16]))
        if self._pressure is not None:
            report.update(self._pressure.report(control))
        return report

    def _validate_transport_receipts(self):
        super()._validate_transport_receipts()
        if type(self)._stage_forcing is not FV2Solver._stage_forcing:
            raise ValueError("Additional stage forcing requires explicit accepted source receipts.")

    def _enable_transport_receipts(self):
        # Preserve the final Euler state separately from the FV2 first stage
        # or Hancock midpoint reconstruction. Neither changes the native update.
        # Allocations change only outside graph capture; accepted fields stay put.
        self._graph = None
        if self._end is self._stage:
            # Masked and unscheduled dry cells must have defined receipt depths.
            self._end = wp.zeros_like(self._stage)
        if self._amounts.size != 2 * self.q.size:
            self._amounts = wp.zeros(2 * self.q.size, dtype=wp.vec2d, device=self.device)
        self._transport_recording = True
        self._transport_rejected_trials = 0

    def _transport_stage_receipts(self, *, start_time, duration, before, after):
        from floodwarp.transport_receipts import AcceptedHydraulicStage, AcceptedSourceStage

        if self.method_name == "fv1_hancock":
            # The predictor reconstructs a midpoint state; it is not an accepted
            # water transfer. The limited midpoint flux advances _start to _end
            # over the full step between the two native source half-steps.
            states = (self._start, self._end)
            weight = 1.0
            evaluation_fractions = (0.5,)
        else:
            states = (self._start, self._stage, self._end)
            weight = 0.5
            evaluation_fractions = (0.0, 1.0)
        depths = [state.numpy().reshape(self.ny, self.nx, 3)[..., 0]
                  for state in states]
        stages = []
        for index, fluxes in enumerate(self._flux):
            stages.append(AcceptedHydraulicStage(
                index=index, evaluation_time=start_time + evaluation_fractions[index] * duration,
                quadrature_weight=weight, water_depth_start=depths[index],
                water_depth_end=depths[index + 1],
                qx_volume=weight * duration * np.asarray(self.dy).reshape(-1, 1) * fluxes[0].numpy()[:, 0].reshape(self.ny, self.nx + 1),
                qy_volume=weight * duration * self.dx * fluxes[1].numpy()[:, 0].reshape(self.ny + 1, self.nx)))
        amounts = self._amounts.numpy().reshape(2, self.ny, self.nx, 2)
        sources = tuple(AcceptedSourceStage(phase, 0.5 * duration,
                                           amounts[index, ..., 0], amounts[index, ..., 1])
                        for index, phase in enumerate(("before_fluxes", "after_fluxes")))
        return tuple(stages), sources

    def step(self, *, remaining_time=None, fixed_dt=None):
        previous = self.steps
        while self.steps == previous:
            dt = super().step(remaining_time=remaining_time, fixed_dt=fixed_dt)
            if self._transport_recording and self.steps == previous:
                self._transport_rejected_trials += 1
        return dt


class MUSCLEulerSolver(FV2Solver):
    method_name = "fv1_muscl_euler"
    integration = "muscl_euler_strang_drag"


class HancockSolver(FV2Solver):
    method_name = "fv1_hancock"
    integration = "unsplit_hancock_strang_drag"
    _gravity_modes = ("dense",)

    def __init__(self, *, limiter=DEFAULT_HANCOCK_LIMITER, cfl_policy="legacy", structures=(),
                 compact_step=None, timestep_predictor="legacy", routed_contact_infiltration=False,
                 implicit_gravity=False, local_switching=None, **options):
        """Use compact_step=False to replay the original face-by-face schedule.

        timestep_predictor="geometric" damps large changes in proposed step
        duration. "damped" continuously proposes 0.90 * sqrt(dt * bound).
        All predictors use the same midpoint CFL acceptance test.

        implicit_gravity=True selects the experimental full-SWE pressure
        projection with explicit advection on a uniform square-cell raster.
        This subcycles small wet fronts explicitly by default. Set
        local_switching=False to switch only the entire raster.
        The default remains the explicit MUSCL-Hancock integrator.
        """
        if compact_step is None:
            # Some validation runs replace the module's HancockSolver name
            # with a subclass that instruments individual launches.
            compact_step = type(self) is __class__
        if not isinstance(compact_step, bool):
            raise ValueError("compact_step must be a boolean")
        self._compact_step = compact_step
        if not isinstance(routed_contact_infiltration, bool):
            raise ValueError("routed_contact_infiltration must be a boolean")
        self._routed_contact_infiltration = routed_contact_infiltration
        if cfl_policy not in ("legacy", "directional"):
            raise ValueError("Hancock CFL policy must be legacy or directional")
        self.cfl_policy = cfl_policy
        predictors = ("legacy", "geometric", "damped")
        if timestep_predictor not in predictors:
            raise ValueError("Hancock timestep_predictor must be legacy, geometric or damped")
        self._geometric_timestep = predictors.index(timestep_predictor)
        self.timestep_predictor = timestep_predictor
        super().__init__(limiter=limiter, **options)
        if not isinstance(implicit_gravity, bool):
            raise ValueError("implicit_gravity must be a boolean")
        if local_switching is None:
            local_switching = implicit_gravity
        if not isinstance(local_switching, bool):
            raise ValueError("local_switching must be a boolean")
        if local_switching and not implicit_gravity:
            raise ValueError("local_switching requires implicit_gravity=True")
        if implicit_gravity:
            if (not compact_step or self.execution_mode not in self._gravity_modes or self._metrics.size
                    or self._dx != self._dy or limiter != "adaptive" or self._flux_mode != 1
                    or self._mixed_flux or self._mixed_predictor or self.cfl_policy != "legacy"
                    or self.free_boundary_reconstruction != "one_sided"
                    or type(self)._stage_forcing is not FV2Solver._stage_forcing):
                raise ValueError(
                    f"Semi-implicit gravity requires execution in {self._gravity_modes} with compact adaptive Hancock on uniform square "
                    "cells with FP64 contact-HLL, legacy CFL and standard stage forcing"
                )
            self._allocate_pressure(local_switching)
            self.integration = "local_semi_implicit_gravity_v1" if local_switching else "semi_implicit_gravity_v1"
        if structures:
            from floodwarp.full_swe_pumps import split_structures
            structures, self._pumps = split_structures(self, structures)
        if structures:
            from floodwarp.hancock_structures import HancockStructures

            self._structures = HancockStructures(solver=self, structures=structures)

    def _allocate_pressure(self, local_switching):
        from floodwarp.hancock_pressure import CONTROL_SIZE, LOCAL_CONTROL_SIZE, HancockPressure

        self._pressure = HancockPressure(self, local_switching=local_switching)
        size = LOCAL_CONTROL_SIZE if local_switching else CONTROL_SIZE
        self.ctrl = wp.zeros(size, dtype=wp.float64, device=self.device)

    @property
    def compact_step(self):
        """The selected step schedule determines the scratch layout at construction."""
        return self._compact_step

    def execution_diagnostics(self):
        report = super().execution_diagnostics()
        report["compact_step"] = self.compact_step
        report["scheduling_bytes"] += self._donor_count.capacity + self._step_scale.capacity
        report["boundary_indices"] = 0
        if self._boundary_faces is not None:
            report["boundary_indices"] = sum(a.size for a in self._boundary_faces)
            report["scheduling_bytes"] += sum(a.capacity for a in self._boundary_faces)
        if self._pressure is not None and self._pressure.local is not None:
            report.update(self._pressure.local.diagnostics())
        return report

    def _configuration(self):
        configuration = super()._configuration()
        if self._structures is not None:
            configuration["structures"] = dict(version="hancock_post_surface_links_v1", sha256=self._structures.identity)
        if self.integration in ("semi_implicit_gravity_v1", "local_semi_implicit_gravity_v1"):
            configuration["implicit_gravity"] = True
            if self.integration == "local_semi_implicit_gravity_v1":
                configuration["local_switching"] = True
        if self.cfl_policy == "directional":
            configuration["cfl_policy"] = self.cfl_policy
        if self._routed_contact_infiltration:
            configuration["routed_contact_infiltration"] = True
        if self._geometric_timestep:
            configuration["timestep_predictor"] = self.timestep_predictor
        return configuration

    def predictor_fallback_cells(self):
        """Cells with an inadmissible half-time reconstruction in the last trial."""
        return self._predictor_fallback.numpy().reshape(self.ny, self.nx).astype(bool)
