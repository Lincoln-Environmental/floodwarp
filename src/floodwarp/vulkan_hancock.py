# SPDX-License-Identifier: AGPL-3.0-only
"""FloodWarp's structured Hancock model with a resident direct Vulkan plan."""

from contextlib import contextmanager
from time import perf_counter

import numpy as np

from floodwarp.fv2_solver import HancockSolver


class VulkanHancock(HancockSolver):
    """Reuse the native input validation, physical identity and restart codec.

    The host fields hold inputs and explicit snapshots. The direct worker
    owns the accepted state between output times. No Warp solver is launched.
    """

    backend = "direct_vulkan"
    _gravity_modes = ("dense", "tiles", "auto")

    def __init__(self, *, device, structures=(), execution_mode="auto", **options):
        try:
            from gpu_execution.surface import Surface
        except ImportError as exc:
            raise ImportError("Install the GPU Execution direct Vulkan wheel alongside FloodWarp") from exc
        if not hasattr(Surface, "step"):
            raise RuntimeError("Update GPU Execution to the release with Hancock step and restart statistics")
        if structures and self.backend == "direct_vulkan" and not getattr(Surface, "supports_structures", False):
            raise RuntimeError("Update GPU Execution for native hydraulic structures")
        if options.get("routed_contact_infiltration") and not getattr(Surface, "supports_routed_contact", False):
            raise RuntimeError("Update GPU Execution for routed contact infiltration")
        if options.get("compact_step") is False:
            raise NotImplementedError("The historical Warp step schedule is unavailable on Vulkan")
        self._gravity = options.get("implicit_gravity", False)
        if self._gravity:
            options.setdefault("compact_step", True)
        self._surface = Surface
        self._plan = None
        self._ledger = None
        self._slots = {}
        self._forcing = {}
        self._closed = False
        self._restoring = False
        # Only allocate native input/checkpoint arrays on the host. In
        # particular there is no Warp reconstruction or flux workspace.
        super().__init__(device="cpu", execution_mode=execution_mode, structures=structures, **options)
        self._validate_native_scheme()
        self.device = "vulkan:0"

    def _validate_native_scheme(self):
        if self.flux_scheme not in ("contact_hll", "low_froude_hll") or self._mixed_flux or self._mixed_predictor:
            raise NotImplementedError("Vulkan requires FP64 contact-HLL or low-Froude HLL")
        if ((self.flux_scheme != "contact_hll" or self.free_boundary_reconstruction != "one_sided"
             or self.stage_boundary_momentum != "velocity_extrapolation")
                and not getattr(self._surface, "supports_face_options", False)):
            raise RuntimeError("Update GPU Execution for the selected Vulkan boundary law")

    def _allocate_pressure(self, local_switching):
        # The worker allocates shared pressure and band scratch after input binding.
        self._local_switching = local_switching

    def _allocate_muscl_workspace(self, compact):
        # Rust allocates the workspace once, after the last input setter.
        pass

    def configure_execution(self, *, mode, tile_size=8, dense_fraction=0.65):
        if mode not in ("auto", "dense", "tiles", "sparse"):
            raise NotImplementedError(f"Unsupported Vulkan execution mode {mode!r}")
        if tile_size != 8 or dense_fraction != 0.65:
            raise ValueError("Direct Vulkan uses a fixed 8 by 32 workgroup")
        if self._plan is not None:
            self._bind_inputs()
        self._tiles = self._hybrid = None
        self._requested_mode = mode
        self.execution_mode = "tiles" if mode == "sparse" else mode

    def _automatic_mode(self):
        # The dense worker already skips empty rows. Only bypass that
        # schedule on large rasters where most occupied rows are narrow.
        ny, nx = self._shape
        rows, columns = (ny + 31) // 32, (nx + 7) // 8
        if nx * ny < 65536 or rows * columns > 65535 or nx < 64:
            return "dense"
        if self._rates.any() or self._fields["rain"].numpy().any():
            return "dense"
        wet = self.q.numpy()[:, 0].reshape(self._shape) > 0.
        if np.count_nonzero(wet.any(axis=1)) < ny // 2:
            return "dense"
        by_row = np.logical_or.reduceat(wet, np.arange(0, ny, 32), axis=0)
        tiles = np.logical_or.reduceat(by_row, np.arange(0, nx, 8), axis=1)
        return "tiles" if np.count_nonzero(tiles) * 4 <= tiles.size else "dense"

    def execution_diagnostics(self):
        result = dict(backend=self.backend, device=str(self.device), execution=self.execution_mode)
        if self._gravity:
            result.update(implicit_gravity=True, local_switching=self._local_switching)
        if self._plan is not None:
            result.update(adapter=self._plan.settings["device"], allocated_bytes=self._plan.settings["allocated_bytes"])
        return result

    def take_transfers(self):
        """Reset staged host/device byte and time counters without a device fence."""
        self._require_open()
        if self._plan is None or not hasattr(self._plan, "take_transfers"):
            return {}
        return self._plan.take_transfers()

    def _require_open(self):
        if self._closed:
            raise RuntimeError("Vulkan solver is closed")

    def prepare(self, *, linearize=False):
        """Upload the current inputs once. Further intervals reuse the same plan."""
        self._require_open()
        if linearize and self._pumps is not None:
            raise NotImplementedError("Pump controllers do not support Vulkan hydraulic derivatives")
        if linearize and self._requested_mode not in ("auto", "dense"):
            raise NotImplementedError("Vulkan trajectory derivatives require dense Hancock")
        if self._plan is None:
            if linearize:
                self.execution_mode = "dense"
            elif self._requested_mode == "auto":
                self.execution_mode = self._automatic_mode()
            state = dict(configuration=self._configuration(), time=self.time, steps=self.steps,
                         initial_volume=self.initial_volume, rain_times=self._times, rain_rates=self._rates,
                         arrays={key: field.numpy() for key, field in self._fields.items()})
            if linearize:
                if not hasattr(self._surface, "set_direction"):
                    raise RuntimeError("Update GPU Execution for hydraulic derivatives")
                if self._structures is not None:
                    if not hasattr(self._surface, "structure_controls"):
                        raise RuntimeError("Update GPU Execution for hydraulic link derivatives")
                    self._plan = self._surface.from_floodwarp(state, linearize=True, structures=self._network())
                else:
                    self._plan = self._surface.from_floodwarp(state, linearize=True)
            elif self._structures is not None or self._pumps is not None:
                self._plan = self._surface.from_floodwarp(
                    state, execution_mode=self.execution_mode, structures=self._network())
            elif self.execution_mode == "tiles":
                self._plan = self._surface.from_floodwarp(state, execution_mode="tiles")
            else:
                self._plan = self._surface.from_floodwarp(state)
        if linearize and not self._plan.settings.get("surface_hydraulic_actions"):
            raise RuntimeError("Request linearize=True when first preparing this plan")
        return self._plan.settings

    def _discard_plan(self):
        self._slots.clear()
        self._forcing.clear()
        if self._plan is not None:
            self._plan.close()
            self._plan = None
        self._ledger = None

    def close(self):
        self._discard_plan()
        self._closed = True

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *_):
        self.close()

    def _bind_inputs(self):
        self._require_open()
        if self._plan is not None and not self._restoring:
            if self.steps:
                self._download()
            self._discard_plan()

    def set_water_depth(self, *, depth):
        if not self.steps:
            self._bind_inputs()
        super().set_water_depth(depth=depth)

    def set_momentum(self, *, hu, hv):
        if not self.steps:
            self._bind_inputs()
        super().set_momentum(hu=hu, hv=hv)

    def _boundary(self, *, axis, values, stage):
        self._require_open()
        if not stage:
            self._bind_inputs()
        super()._boundary(axis=axis, values=values, stage=stage)
        if stage and self._plan is not None:
            self._forcing.pop("stages_" + axis, None)
            self._plan.set_stages(stage_x=self._fields["stages_x"].numpy().reshape(self._plan.x_faces),
                                  stage_y=self._fields["stages_y"].numpy().reshape(self._plan.y_faces))

    def set_source_rates(self, *, rain=None, infil=None):
        self._require_open()
        if rain is None and infil is None:
            return
        super().set_source_rates(rain=rain, infil=infil)
        if rain is not None:
            self._forcing.pop("rain", None)
        if infil is not None:
            self._forcing.pop("infil", None)
        if self._plan is not None:
            self._plan.set_source_rates(rain=self._fields["rain"].numpy().reshape(self._shape),
                                        infiltration=self._fields["infil"].numpy().reshape(self._shape))

    def set_manning(self, *, manning_n):
        """Update a calibration field without changing the accepted hydraulics."""
        self._require_open()
        values = self._field(values=manning_n)
        if self._plan is not None:
            if not hasattr(self._plan, "set_manning"):
                raise RuntimeError("Update GPU Execution for resident roughness controls")
            self._plan.set_manning(manning_n=values)
        self._assign(name="manning", values=values)
        self._forcing.pop("manning", None)

    def set_rainfall_spatial_multiplier(self, *, multiplier):
        self._require_open()
        if self._plan is not None and not getattr(self._plan, "rain_count", 0):
            self._bind_inputs()
        super().set_rainfall_spatial_multiplier(multiplier=multiplier)
        self._forcing.pop("multiplier", None)
        if self._plan is not None:
            self._plan.set_rainfall_spatial_multiplier(
                multiplier=self._fields["multiplier"].numpy().reshape(self._shape))

    def set_rainfall_hyetograph(self, *, times_s, rates_m_s):
        self._require_open()
        if self._plan is not None and not self._restoring:
            if not getattr(self._plan, "rain_count", 0) or not np.array_equal(self._times, times_s):
                self._bind_inputs()
        super().set_rainfall_hyetograph(times_s=times_s, rates_m_s=rates_m_s)
        if self._plan is not None and not self._restoring:
            self._plan.set_rainfall_rates(rates_m_s=self._rates)

    def set_stage_series(self, *, axis, series):
        self._require_open()
        previous = self._stage_identity.get(axis)
        if (self._plan is not None and not self._restoring and previous is not None
                and series is not None and self._plan.settings.get("surface_stage_controls")):
            times, levels = series
            if np.array_equal(times, previous[0]):
                self._plan.set_stage_levels(axis=axis, levels=levels)
                super().set_stage_series(axis=axis, series=(times, levels))
                return
            series = times, levels
        self._bind_inputs()
        super().set_stage_series(axis=axis, series=series)

    def set_exponential_infiltration(self, *, f0, fd, conductivity):
        self._require_open()
        if self._plan is not None and not getattr(self._plan, "exponential", False):
            self._bind_inputs()
        super().set_exponential_infiltration(f0=f0, fd=fd, conductivity=conductivity)
        if self._plan is not None:
            fields = {}
            for name in ("f0", "fd", "conductivity"):
                self._forcing.pop(name, None)
                fields[name] = self._fields[name].numpy().reshape(self._shape)
            self._plan.set_exponential_infiltration(**fields)

    def _advance(self, duration, max_steps, single, record_clock=False, schedule=None):
        setup = self._plan is None
        start = perf_counter()
        settings = self.prepare()
        setup_seconds = perf_counter() - start if setup else 0.
        if schedule is not None:
            if not hasattr(self._plan, "replay_steps"):
                raise RuntimeError("Update GPU Execution for accepted-step replay")
            if record_clock and settings.get("surface_record_replay"):
                report = self._plan.replay_steps(schedule, retain=True)
            else:
                report = self._plan.replay_steps(schedule)
        elif single:
            report = self._plan.step(duration)
        elif record_clock:
            report = self._plan.run(duration, max_steps=max_steps, record_clock=True)
        else:
            report = self._plan.run(duration, max_steps=max_steps, statistics=True)
        self.time = report["time_s"]
        self.steps = report["total_steps"]
        self.last_cuda_graph = False
        self._fields["fv2_cfl_predictor"].fill_(report["next_dt"])
        self._fields["dt_histogram"].numpy()[:] += report["dt_histogram"]
        self._ledger = dict(rain=report["rain_m3"], infiltration=report["infiltration_m3"],
                            boundary_inflow=report["boundary_inflow_m3"], boundary_outflow=report["boundary_outflow_m3"],
                            storage=report["water_m3"], residual=-report["balance_error_m3"])
        result = dict(steps=report["steps"], time_s=self.time, loop_seconds=report["solve_s"],
                    compilation_seconds=0., graph_capture_seconds=0., setup_seconds=setup_seconds,
                    pipeline_seconds=settings["pipeline_s"] if setup else 0.,
                    balance_check_seconds=report["balance_check_s"], dt_min_s=report["minimum_dt"],
                    dt_max_s=report["maximum_dt"], dt_mean_s=report["elapsed"] / report["steps"],
                    dt_rms_s=float(report["dt_rms_s"]), host_state_syncs=report["batches"],
                    cuda_graph=False, cpu_graph=False, rejected_cfl_trials=report["rejected_cfl_trials"],
                    backend=self.backend, adapter=settings["device"])
        if self._gravity:
            for key in ("pressure_steps", "pressure_iterations", "pressure_chebyshev_sweeps",
                        "pressure_retries", "pressure_residual_fraction", "local_steps",
                        "local_substeps", "local_cell_steps", "local_peak_cells"):
                result[key] = report[key]
            for key in ("packed_pressure_solves", "packed_pressure_rows"):
                if key in report:
                    result[key] = report[key]
        self._read_structures()
        if self._pumps is not None:
            exported = self._pumps.records.numpy()[self._pumps.external, 1]
            self._ledger["pump_outflow"] = float(exported.sum())
        if record_clock:
            result["schedule"] = report["schedule"] if schedule is None else schedule
        return result

    def run_device_loop(self, *, duration, use_cuda_graph=None, max_steps=10000000, track_flux=False,
                        on_accepted_step=None, use_cpu_graph=False, record_clock=False):
        if use_cpu_graph or use_cuda_graph or track_flux or on_accepted_step is not None:
            raise NotImplementedError("Vulkan uses recorded device batches without Warp graphs or host callbacks")
        if record_clock and not hasattr(self._surface, "gauges"):
            raise RuntimeError("Update GPU Execution for accepted clocks and gauge reads")
        return self._advance(duration, max_steps, False, record_clock)

    def _projected_step(self):
        self._require_open()
        if not self._gravity or self._plan is None or not hasattr(self._plan, "pressure_jvp"):
            raise RuntimeError("Run a projected step with a pressure-enabled GPU Execution worker first")
        return self._plan

    def pressure_system(self):
        """Read the last assembled system for diagnostics."""
        return self._projected_step().pressure_system()

    def pressure_jvp(self, *, rhs=0., east=0., north=0.):
        """Linearize the converged pressure solve for assembled coefficient directions."""
        return self._projected_step().pressure_jvp(rhs=rhs, east=east, north=north)

    def pressure_vjp(self, delta):
        """Return RHS and link cotangents for the last converged projection."""
        return self._projected_step().pressure_vjp(delta)

    def record_trajectory(self, observations, *, checkpoint_budget=1, linearize=False):
        """Record accepted observations on this plan for bounded device replay."""
        if linearize:
            self.prepare(linearize=True)
        return VulkanTrajectory(self, observations, checkpoint_budget)

    def step(self, *, remaining_time=None, fixed_dt=None):
        cap = self.maximum_dt if fixed_dt is None else float(fixed_dt)
        if remaining_time is not None:
            cap = min(cap, remaining_time)
        return self._advance(cap, 1, True)["dt_mean_s"]

    def get_conservative_state(self):
        self._require_open()
        if self._plan is None:
            return super().get_conservative_state()
        return self._plan.get_conservative_state()

    def get_water_depth(self):
        self._require_open()
        if self._plan is None:
            return super().get_water_depth()
        return self._plan.get_water_depth()

    def get_momentum(self):
        state = self.get_conservative_state()
        return state[..., 1], state[..., 2]

    def get_qx(self):
        self._require_open()
        return super().get_qx() if self._plan is None else self._plan.get_face_discharge()["qx"]

    def get_qy(self):
        self._require_open()
        return super().get_qy() if self._plan is None else self._plan.get_face_discharge()["qy"]

    def get_max_water_depth(self):
        self._require_open()
        return super().get_max_water_depth() if self._plan is None else self._plan.get_max_water_depth()

    def cumulative_infiltration_m(self):
        self._require_open()
        if self._plan is None:
            return super().cumulative_infiltration_m()
        return self._plan.get_infiltration_depth()

    def cumulative_accounting(self):
        self._require_open()
        if self._ledger is not None:
            return self._ledger.copy()
        return super().cumulative_accounting()

    def get_cumulative_face_volumes(self):
        self._require_open()
        if self._plan is None:
            return super().get_cumulative_face_volumes()
        return self._plan.get_cumulative_face_volumes()

    def _network(self):
        """Translate validated FloodWarp definitions into native rows once."""
        links = np.empty((0, 16))
        pumps = np.empty((0, 12))
        points = np.empty((0, 2))
        if self._structures is not None:
            model = self._structures
            ends = model.cells.numpy()[model.ends.numpy()]
            opening = model.openings.numpy()
            names = ("kind", "width", "height", "invert_a", "invert_b", "length", "manning",
                     "entrance", "exit_loss", "crest", "crest_length", "weir_factor", "one_way", "capacity")
            links = np.column_stack((ends, *[opening[name] for name in names]))
        if self._pumps is not None:
            definitions = self._pumps.definitions.numpy()
            names = ("inlet", "outlet", "inlet_area", "outlet_area", "tail", "start", "stop",
                     "shutoff", "capacity", "full", "first", "last")
            pumps = np.column_stack([definitions[name] for name in names])
            points = self._pumps.points.numpy()
        return links, pumps, points

    def _read_structures(self):
        if self._plan is None or (self._structures is None and self._pumps is None):
            return
        links, pumps, enabled = self._plan.structure_records()
        if self._structures is not None:
            self._structures.records.assign(links)
        if self._pumps is not None:
            self._pumps.records.assign(pumps)
            self._pumps.enabled.assign(enabled)

    def set_pump_enabled(self, *, enabled):
        self._require_open()
        super().set_pump_enabled(enabled=enabled)
        if self._plan is not None:
            self._plan.set_pump_enabled(self._pumps.enabled.numpy())

    def _download(self):
        self._read_structures()
        q, peak = self._plan.get_state_and_peak()
        self.q.numpy()[:] = q.reshape(-1, 3)
        self._fields["maximum"].numpy()[:] = peak.ravel()
        for name, data in self._plan.get_water_ledger().items():
            self._fields[name].numpy()[:] = data.ravel()
        flux = self._plan.get_face_discharge()
        volume = self._plan.get_cumulative_face_volumes()
        for axis in ("x", "y"):
            self._fields["flux_" + axis].numpy()[:, 0] = flux["q" + axis].ravel()
            self._fields["volume_" + axis].numpy()[:] = volume["q" + axis].ravel()

    def capture_state(self):
        self._require_open()
        if self._plan is not None:
            self._download()
        return super().capture_state()

    def restore_state(self, *, state):
        self._require_open()
        self._restoring = True
        try:
            super().restore_state(state=state)
        finally:
            self._restoring = False
        self._discard_plan()

    def capture_device_state(self, *, slot=None):
        self.prepare()
        state = {} if slot is None else self._slots.setdefault(slot, {})
        checkpoint = self._plan.checkpoint()
        if state:
            state["checkpoint"].release()
        # The worker checkpoint already owns the device planes. Share
        # immutable host mirrors across slots until a setter changes one.
        keys = ["rain", "infil", "stages_x", "stages_y", "manning"]
        if getattr(self._plan, "rain_count", 0):
            keys.append("multiplier")
        if getattr(self._plan, "exponential", False):
            keys.extend(("f0", "fd", "conductivity"))
        for key in keys:
            if key not in self._forcing:
                field = self._fields[key].numpy().copy()
                field.flags.writeable = False
                self._forcing[key] = field
        state.update(checkpoint=checkpoint, time=self.time, steps=self.steps, ledger=self._ledger,
                     histogram=self._fields["dt_histogram"].numpy().copy(),
                     proposal=self._fields["fv2_cfl_predictor"].numpy().copy(),
                     forcing=self._forcing.copy(), rain_rates=self._rates.copy(),
                     stages=self._stage_identity.copy())
        return state

    def restore_device_state(self, *, state):
        if self._plan is None or state.get("checkpoint") is None:
            raise ValueError("Device checkpoint requires the original Vulkan plan")
        self._plan.restore(state["checkpoint"])
        self.time, self.steps = state["time"], state["steps"]
        self._fields["dt_histogram"].assign(state["histogram"])
        self._fields["fv2_cfl_predictor"].assign(state["proposal"])
        for name, values in state["forcing"].items():
            if self._forcing.get(name) is not values:
                self._fields[name].assign(values)
                self._forcing[name] = values
        if not np.array_equal(self._rates, state["rain_rates"]):
            super().set_rainfall_hyetograph(times_s=self._times, rates_m_s=state["rain_rates"])
        for axis, series in state["stages"].items():
            if self._stage_identity[axis] != series:
                super().set_stage_series(axis=axis, series=series)
        self._ledger = state["ledger"]
        self._read_structures()

    def _validate_transport_receipts(self):
        raise NotImplementedError("Vulkan does not export per-stage transport receipts")

    def _enqueue_step(self):
        raise NotImplementedError("Use Vulkan step or run_device_loop")


def _gauge_rows(solver, observations):
    from .hydraulic_adjoint import _observation_arrays

    groups = {}
    size = 0
    for row in observations:
        name = row.field
        if name in ("structure_volume", "structure_discharge") and solver._structures is not None:
            field = solver._structures.actual
        elif name == "stage":
            field = solver._fields["bed"]
        elif name in ("q", "soil", "volume_x", "volume_y", "flux_x", "flux_y"):
            field = solver._fields[name]
        else:
            raise ValueError(f"Unsupported Vulkan observation {name}")
        ids, scale, offset = _observation_arrays(row, field, 3 if name == "q" else 1)
        if name == "q":
            name = ("depth", "hu", "hv")[row.component]
        dest = slice(size, size + len(ids))
        group = groups.setdefault(float(row.time), [])
        ids = ids.copy()
        if name == "stage":
            # The two terms share a prediction slot. Both enter the
            # transpose with the same scale, even for duplicate gauges.
            group.append(("depth", ids, scale, offset, dest))
            group.append(("bed", ids, scale, 0., dest))
        else:
            group.append((name, ids, scale, offset, dest))
        size += len(ids)
    if not size:
        raise ValueError("At least one observation is required")
    return groups, np.empty(size)


def _gauge_bytes(rows):
    return 8 * sum(len(ids) for group in rows.values() for _, ids, _, _, _ in group)


def _sample(plan, group, result, *, tangent=False):
    requests = [(name, ids) for name, ids, _, _, _ in group]
    values = plan.gauges(requests, tangent=True) if tangent else plan.gauges(requests)
    at = 0
    for name, ids, scale, offset, dest in group:
        value = scale * values[at:at+len(ids)]
        if name == "bed":
            result[dest] += value
        else:
            result[dest] = value if tangent else value + offset
        at += len(ids)


class VulkanTrajectory:
    """Accepted-clock forward trajectory. Keep the owning solver open and inputs fixed."""

    def __init__(self, solver, observations, checkpoint_budget, *, fixed=None):
        from .hydraulic_adjoint import _frontier

        if type(checkpoint_budget) is not int or checkpoint_budget < 1:
            raise ValueError("checkpoint_budget must be a positive integer")
        if not hasattr(solver._surface, "gauges"):
            raise RuntimeError("Update GPU Execution for accepted clocks and gauge reads")
        self.solver = solver
        self._budget = checkpoint_budget
        self._openings = {}
        if fixed is None:
            self.rows, self.predictions = _gauge_rows(solver, observations)
        else:
            self.rows = fixed.rows
            self.predictions = np.empty_like(fixed.predictions)
        self.targets = sorted(self.rows)
        if self.targets[0] <= solver.time:
            raise ValueError("Each observation must follow the initial time")
        # Checkpoint only at accepted output boundaries. The native reverse
        # schedule chooses the cuts, with the initial checkpoint in slot zero.
        count = len(self.targets)
        slots = min(checkpoint_budget, count)
        if solver._plan is not None and solver._plan.settings.get("surface_reverse_seeds"):
            # Grouped observations reuse each saved interval for every VJP.
            # Space permanent roots evenly so no one root pays most of the
            # prefix replays. Keep scratch slots for long inner histories.
            tape = solver._plan.settings["surface_tape_steps"]
            while slots > 1 and checkpoint_budget-slots < 32 and count > 4*tape*slots*(1 << (checkpoint_budget-slots)):
                slots -= 1
            cuts = {count*i//slots for i in range(1, slots)}
        else:
            cuts = _frontier(count, slots)
        self._reverse_budget = min(32, checkpoint_budget-len(cuts)-1)
        self.slots = {0: solver.capture_device_state()}
        self.times = {}
        self.last_replay = None
        self.diagnostics = dict(steps=0, rejected_cfl_trials=0, loop_seconds=0., balance_check_seconds=0.,
                                host_state_syncs=0, replay_steps=0, gauge_bytes=_gauge_bytes(self.rows),
                                maximum_balance_error_m3=0., gauge_seconds=0.)
        clocks = []
        try:
            for index, target in enumerate(self.targets):
                if index in cuts:
                    self.slots[index] = solver.capture_device_state()
                if fixed is None:
                    row = solver.run_device_loop(duration=target-solver.time, record_clock=True)
                else:
                    start = self.diagnostics["steps"]
                    clock = fixed.schedule[start:fixed.times[target]]
                    row = solver._advance(target-solver.time, len(clock), False, record_clock=True,
                                          schedule=clock)
                for key in ("steps", "rejected_cfl_trials", "loop_seconds", "balance_check_seconds", "host_state_syncs"):
                    self.diagnostics[key] += row[key]
                if solver._gravity:
                    for key in ("pressure_steps", "pressure_iterations", "pressure_chebyshev_sweeps",
                                "local_steps", "pressure_retries"):
                        self.diagnostics[key] = self.diagnostics.get(key, 0) + int(row.get(key, 0))
                clocks.append(row["schedule"])
                self.times[target] = self.diagnostics["steps"]
                self.diagnostics["maximum_balance_error_m3"] = max(
                    self.diagnostics["maximum_balance_error_m3"], abs(solver._ledger["residual"]))
                sampling = perf_counter()
                _sample(solver._plan, self.rows[target], self.predictions)
                self.diagnostics["gauge_seconds"] += perf_counter() - sampling
            self.schedule = np.concatenate(clocks)
            self.diagnostics.update(checkpoints=len(self.slots), schedule_bytes=self.schedule.nbytes)
        except BaseException:
            try:
                solver.restore_device_state(state=self.slots[0])
            finally:
                self.close()
            raise

    def jvp(self, direction):
        """Propagate a tangent on the recorded clock with unchanged branch decisions."""
        if not self.slots:
            raise RuntimeError("Vulkan trajectory is closed")
        plan = self.solver._plan
        fields = dict(direction)
        if "q" in fields:
            q = np.asarray(fields.pop("q"))
            if q.shape != (self.solver.nx*self.solver.ny, 3):
                raise ValueError("Expected three conservative directions per cell")
            fields.update(depth=q[:, 0], hu=q[:, 1], hv=q[:, 2])
        result = np.empty_like(self.predictions)
        live = plan.checkpoint()
        try:
            plan.restore(self.slots[0]["checkpoint"])
            plan.set_direction(fields)
            start = 0
            for target in self.targets:
                stop = self.times[target]
                plan.replay_steps(self.schedule[start:stop], tangent=True)
                _sample(plan, self.rows[target], result, tangent=True)
                start = stop
            return result
        finally:
            plan.restore(live)
            live.release()

    def vjp(self, forcing, *, fields=None):
        """Reverse the fixed clock. No derivative of timestep or active-set decisions."""
        if not self.slots:
            raise RuntimeError("Vulkan trajectory is closed")
        plan = self.solver._plan
        if not hasattr(plan, "begin_reverse"):
            raise RuntimeError("Update GPU Execution for hydraulic adjoints")
        weights = np.asarray(forcing)
        if (weights.shape != self.predictions.shape or weights.dtype.kind not in "fiu"
                or not np.isfinite(weights).all()):
            raise ValueError("Expected one finite cotangent per observation")
        if fields is None:
            fields = ["q", "manning", "rain", "infil", "soil", "bed", "volume_x", "volume_y"]
            if self.solver._structures is not None:
                fields.extend(plan.structure_controls)
            if plan.rain_count:
                fields.extend(("multiplier", "rain_rates"))
            if plan.exponential:
                fields.extend(("f0", "fd", "conductivity"))
            for axis, count in plan.stage_counts.items():
                fields.append(("levels_" if count else "stages_") + axis)
        gradient = {}
        live = plan.checkpoint()
        try:
            plan.begin_reverse()
            replayed = 0
            calls = 0
            capacity = plan.settings.get("surface_reverse_seeds", 0)
            stop = len(self.targets)
            # Group consecutive sparse samples from the same checkpoint.
            # Each cotangent is applied at its own accepted endpoint.
            while stop:
                root = max(slot for slot in self.slots if slot < stop)
                begin = self.times[self.targets[root-1]] if root else 0
                end = self.times[self.targets[stop-1]]
                start = stop
                remaining = capacity
                observations = []
                while start > root:
                    target = self.targets[start-1]
                    group = self.rows[target]
                    count = sum(len(ids) for _, ids, _, _, _ in group)
                    if observations and count > remaining:
                        break
                    rows = [(name, ids, weights[dest]*scale) for name, ids, scale, _, dest in group]
                    observations.append((self.times[target]-begin, rows))
                    remaining -= count
                    start -= 1
                first = self.times[self.targets[start-1]] if start else 0
                options = {}
                if len(observations) == 1:
                    plan.seed_reverse(observations[0][1])
                else:
                    options["observations"] = reversed(observations)
                block = plan.reverse_steps(self.slots[root]["checkpoint"], self.schedule[begin:end],
                                           first=first-begin, checkpoints=self._reverse_budget, **options)
                replayed += block["replayed"]
                calls += 1
                stop = start
            self.diagnostics.update(reverse_replay_steps=replayed, tape_steps=block["block_size"],
                                    reverse_intervals=calls, allocated_bytes=block["allocated_bytes"])
            for name in fields:
                if name == "q":
                    gradient[name] = np.column_stack([plan.gradient(key) for key in ("depth", "hu", "hv")])
                else:
                    gradient[name] = plan.gradient(name)
            return gradient
        finally:
            plan.restore(live)
            live.release()

    def _bind_trial(self, controls):
        """Keep the forward trajectory layout and update only existing fields."""
        solver = self.solver
        plan = solver._plan
        available = {"manning", "rain", "infil"}
        openings = ()
        if solver._structures is not None and plan.settings.get("surface_opening_actions"):
            openings = plan.structure_controls
            available.update(openings)
        if plan.settings.get("surface_bed_control") and hasattr(plan, "set_bed"):
            available.add("bed")
        soil = ("f0", "fd", "conductivity")
        if not solver.steps and plan.settings.get("surface_initial_state"):
            available.add("q")
        if plan.rain_count:
            available.update(("rain_rates", "multiplier"))
        if plan.exponential:
            available.update(soil)
        for axis, series in solver._stage_identity.items():
            if series is None:
                available.add("stages_" + axis)
            elif plan.settings.get("surface_stage_controls"):
                available.add("levels_" + axis)
        unsupported = set(controls).difference(available)
        if unsupported:
            raise ValueError(f"Unsupported or unprepared Vulkan controls {sorted(unsupported)}")
        if "q" in controls:
            q = np.asarray(controls["q"])
            if q.shape not in ((solver.ny * solver.nx, 3), (*solver._shape, 3)):
                raise ValueError("Expected one depth and two momenta per cell")
            q = q.reshape(*solver._shape, 3)
            plan.set_initial_state(depth=q[..., 0], hu=q[..., 1], hv=q[..., 2])
        if any(name in controls for name in openings):
            reference = solver._structures.openings.numpy()
            replacement = {}
            for name in openings:
                field = name.removeprefix("structure_")
                replacement[name] = controls.get(name, self._openings.get(name, reference[field]))
            plan.set_structure_controls(replacement)
        if "bed" in controls:
            # A trajectory trial operates wholly on the worker. Its live
            # checkpoint owns the original elevations, including on failure.
            plan.set_bed(bed_elevation=controls["bed"])
        for axis, series in solver._stage_identity.items():
            if "levels_" + axis in controls:
                solver.set_stage_series(axis=axis, series=(series[0], controls["levels_" + axis]))
            if "stages_" + axis in controls:
                solver._boundary(axis=axis, values=controls["stages_" + axis], stage=True)
        if "manning" in controls:
            solver.set_manning(manning_n=controls["manning"])
        if "rain" in controls or "infil" in controls:
            solver.set_source_rates(rain=controls.get("rain"), infil=controls.get("infil"))
        if "rain_rates" in controls:
            solver.set_rainfall_hyetograph(times_s=solver._times, rates_m_s=controls["rain_rates"])
        if "multiplier" in controls:
            solver.set_rainfall_spatial_multiplier(multiplier=controls["multiplier"])
        if any(name in controls for name in soil):
            fields = {}
            for name in soil:
                if name in controls:
                    fields[name] = controls[name]
                else:
                    fields[name] = solver._fields[name].numpy().reshape(solver._shape)
            solver.set_exponential_infiltration(**fields)

    @contextmanager
    def linearized_trial(self, controls):
        """Differentiate replacement controls on the original accepted clock.

        The trial owns its checkpoints until exit. Hydraulic branches are
        evaluated at the trial state. No adaptive retry is permitted here.
        """
        if not self.slots:
            raise RuntimeError("Vulkan trajectory is closed")
        solver = self.solver
        plan = solver._plan
        if not plan.settings.get("surface_hydraulic_actions"):
            raise RuntimeError("Record the reference with linearize=True")
        binding = perf_counter()
        live = solver.capture_device_state()
        try:
            solver.restore_device_state(state=self.slots[0])
            self._bind_trial(controls)
            bound = perf_counter() - binding
            with VulkanTrajectory(solver, None, self._budget, fixed=self) as trial:
                trial.diagnostics["control_seconds"] = bound
                trial._openings = self._openings.copy()
                for name, value in controls.items():
                    if name.startswith("structure_"):
                        trial._openings[name] = np.array(value, copy=True)
                yield trial
        finally:
            try:
                solver.restore_device_state(state=live)
            finally:
                live["checkpoint"].release()

    def replay(self, observations=None, *, controls=None, adaptive_on_rejection=False):
        """Sample on the exact accepted clock, optionally with replacement fields.

        Trials start at the original initial state. A trial violating the
        midpoint CFL limit fails by default. For forward predictions only,
        adaptive_on_rejection restarts from the initial slot on a CFL failure.
        The retried clock is independent of the recorded derivative trajectory.
        """
        self.last_replay = None
        if not self.slots:
            raise RuntimeError("Vulkan trajectory is closed")
        if observations is None:
            rows, result = self.rows, np.empty_like(self.predictions)
        else:
            rows, result = _gauge_rows(self.solver, observations)
            if not rows.keys() <= self.times.keys():
                raise ValueError("Sampling must use existing output times")
        solver = self.solver
        start_time = perf_counter()
        live = solver.capture_device_state()
        try:
            if adaptive_on_rejection and controls:
                from gpu_execution.surface import ReplayCFLViolation

                try:
                    timings = self._evaluate(rows, result, controls, adaptive=False)
                except ReplayCFLViolation:
                    failed = perf_counter() - start_time
                    timings = self._evaluate(rows, result, controls, adaptive=True)
                    timings["failed_replay_seconds"] = failed
            else:
                timings = self._evaluate(rows, result, controls, adaptive=False)
        finally:
            try:
                solver.restore_device_state(state=live)
            finally:
                live["checkpoint"].release()
        timings["wall_seconds"] = perf_counter() - start_time
        self.last_replay = timings
        return result

    def _evaluate(self, rows, result, controls, *, adaptive):
        solver = self.solver
        timings = dict(adaptive_retry=adaptive, rejected_cfl_trials=0,
                       steps=0, loop_seconds=0., balance_check_seconds=0., host_state_syncs=0,
                       control_seconds=0., gauge_seconds=0., gauge_bytes=_gauge_bytes(rows),
                       maximum_balance_error_m3=0.)
        first = self.targets.index(min(rows))
        last = self.targets.index(max(rows))
        start = 0 if controls else max(index for index in self.slots if index <= first)
        solver.restore_device_state(state=self.slots[start])
        if controls:
            binding = perf_counter()
            self._bind_trial(controls)
            timings["control_seconds"] = perf_counter() - binding
        for index in range(start, last + 1):
            target = self.targets[index]
            if not controls and index + 1 in self.slots:
                solver.restore_device_state(state=self.slots[index + 1])
            else:
                if adaptive:
                    row = solver.run_device_loop(duration=target-solver.time)
                    timings["rejected_cfl_trials"] += row["rejected_cfl_trials"]
                else:
                    begin = self.times[self.targets[index-1]] if index else 0
                    clock = self.schedule[begin:self.times[target]]
                    row = solver._advance(target-solver.time, len(clock), False, schedule=clock)
                    self.diagnostics["replay_steps"] += row["steps"]
                for key in ("steps", "loop_seconds", "balance_check_seconds", "host_state_syncs"):
                    timings[key] += row[key]
                timings["maximum_balance_error_m3"] = max(timings["maximum_balance_error_m3"],
                                                          abs(solver._ledger["residual"]))
            if target in rows:
                sampling = perf_counter()
                _sample(solver._plan, rows[target], result)
                timings["gauge_seconds"] += perf_counter() - sampling
        return timings

    def close(self):
        for state in self.slots.values():
            state["checkpoint"].release()
        self.slots.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
