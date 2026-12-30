# SPDX-License-Identifier: AGPL-3.0-only
"""FloodWarp geometry, input setters and local water receipts for the Rust worker."""
import math
import operator
from time import perf_counter

import numpy as np
import warp as wp

from .local_fv2 import LocalHancockSolver


class _NativeLocalHancock(LocalHancockSolver):
    """Explicit Hancock on DIS, block and quadtree faces with resident hydraulic state.

    The public local water API exposes host arrays for checkpointing and
    coupled transport. The worker keeps the same state between intervals.
    """

    def __init__(self, grid, **options):
        self._plan = self._mirror = None
        self._can_undo = False
        self._closed = False
        super().__init__(grid, device="cpu", **options)

    def _validate_schedule(self, policy, predictor):
        if self._plan is not None:
            raise RuntimeError("Configure the schedule before preparing a resident worker")
        if policy not in ("hydraulic", "measured"):
            raise ValueError("Expected hydraulic or measured switching")
        if policy == "measured" and not (self.implicit_gravity and self.auto_switch):
            raise ValueError("Measured switching requires auto_switch and implicit_gravity")
        if predictor not in ("cell", "face"):
            raise ValueError("Expected cell or face subcycle predictor")
        if predictor == "face" and self._subcycle is None:
            raise ValueError("The face predictor requires subcycle_mask")

    def _discard(self):
        if self._plan is not None:
            self._plan.close()
        self._plan = self._mirror = None
        self._can_undo = False

    def close(self):
        self._discard()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, "_plan", None) is not None:
            self._discard()

    def _restore_previous_state(self, time, steps):
        super()._restore_previous_state(time, steps)
        if not self._can_undo:
            self._mirror = None
            return
        self._can_undo = False
        try:
            self._plan.undo_interval()
            # Preserve independent comparisons against subsequent host edits.
            # The next backup overwrites both host checkpoint arrays.
            np.copyto(self._mirror[0], self.cells.q.numpy())
            np.copyto(self._mirror[1], self.cells.totals.numpy())
        except BaseException:
            self._discard()
            raise

    def _check_sparse(self):
        if self._subcycle is not None or self.auto_switch:
            raise ValueError("sparse=True requires a fixed single-rate method")
        if self.implicit_gravity and not getattr(self._surface, "supports_sparse_pressure", False):
            raise ValueError("Update GPU Execution for compact single-rate pressure")

    def run_device_loop(self, *, duration, max_steps=1000000, sparse=False):
        if sparse:
            self._check_sparse()
        return self._run(duration, max_steps, sparse=sparse)

    def record_trajectory(self, observations, *, checkpoint_budget=1, linearize=True, max_steps=1000000):
        """Record independent single-rate signed-mesh observations at fixed forcing."""
        from .rust_local_actions import LocalTrajectory

        if self._closed:
            raise RuntimeError("Native local worker is closed")
        if self._subcycle is not None or self.auto_switch:
            raise NotImplementedError("Local trajectories require single-rate Hancock with fixed method")
        if self.implicit_gravity and not getattr(self._surface, "supports_pressure_actions", False):
            raise NotImplementedError("Update GPU Execution for single-rate local pressure trajectories")
        if linearize is not True:
            raise ValueError("Use run_gauges for forward-only local observations")
        return LocalTrajectory(self, observations, checkpoint_budget, max_steps)

    def _run(self, duration, limit, one=False, fixed=False, *, sparse=False, history=None):
        if (not math.isfinite(duration) or duration <= 0. or not math.isfinite(self.time+duration)
                or self.time+duration <= self.time or isinstance(limit, bool)
                or not isinstance(limit, (int, np.integer)) or limit < 1):
            raise ValueError("Expected positive duration and step limit")
        started = perf_counter()
        new = self._plan is None
        self.prepare()
        c = self.cells
        before = self.time, self.steps
        self._can_undo = False
        for backup, field in zip(self._backup, (c.q, c.totals, c.returned), strict=True):
            wp.copy(backup, field)
        try:
            if not new:
                # Existing local checkpoints restore the host fields directly.
                if (self._mirror is None or not np.array_equal(self._mirror[0], c.q.numpy())
                        or not np.array_equal(self._mirror[1], c.totals.numpy())):
                    self._plan.set_state(c.q.numpy(), c.totals.numpy())
                self._plan.bind_forcing(self)
            ready = perf_counter()
            try:
                if history is None:
                    stats, fields, exchange = self._plan.advance(duration, limit, sparse=sparse, one=one, fixed=fixed)
                else:
                    stats, fields, exchange = self._plan.advance_gauges(*history, limit, sparse=sparse)
                    stats["duration_s"] = duration
            except RuntimeError as exc:
                if self.backend == "direct_vulkan" and ("step limit" in str(exc) or "solver guard" in str(exc)):
                    raise ArithmeticError(f"Invalid leaf interval or CFL limit: {exc}") from exc
                raise
            if self.time+stats["duration_s"] <= self.time:
                raise ArithmeticError("Flow interval cannot advance the clock")
            if isinstance(fields, tuple):
                q, totals = fields
            else:
                q, totals = fields[:, :3], fields[:, 3:]
            if one:
                rain, loss, inward, outward = exchange.T
                c.start.assign(c.q.numpy()[:, 0]*self.grid.areas)
                c.end.assign(q[:, 0]*self.grid.areas)
                c.precipitation.assign(rain.copy())
                c.transfer.assign(loss.copy())
                c.incoming.assign(inward+rain)
                c.outgoing.assign(outward+loss)
                self.faces.volume.assign(self._plan.face_volumes())
            # These are CPU-backed Warp arrays on both native workers.
            # Keep the reply independent to detect user edits before reuse.
            np.copyto(c.q.numpy(), q)
            np.copyto(c.totals.numpy(), totals)
            self._mirror = q, totals
            self._can_undo = self._plan.settings.get("leaf_undo", False)
            self.steps += stats["steps"]
            self.time += stats["duration_s"]
            stats.update(setup_seconds=ready-started, interval_seconds=perf_counter()-started)
            return stats
        except BaseException as error:
            # Workers supporting transactional intervals and histories
            # restore their native checkpoint before reporting a step error.
            # Keep the last host mirror so its face ledger stays readable.
            super()._restore_previous_state(*before)
            restored = isinstance(error, RuntimeError) and str(error).startswith(
                ("local observation rolled back", "local interval rolled back"))
            if self._plan.closed or (self.backend == "rust_cpu" and not restored):
                self._discard()
            raise

    def run_gauges(self, *, times, gauges, max_steps=1000000, sparse=False):
        """Advance to increasing absolute output times with current forcing.

        Supply (field, indices) pairs. Depth, hu, hv and the four water
        ledgers use cell indices. Volume is signed face flow integrated in
        m³ since this call began. A failed window rolls back the entire call.
        """
        if sparse:
            self._check_sparse()
        if not hasattr(self._surface, "advance_gauges"):
            raise RuntimeError("Update GPU Execution for signed-grid gauge histories")
        clock = np.asarray(times)
        if (clock.ndim != 1 or not clock.size or clock.dtype.kind not in "fiu"
                or not np.isfinite(clock).all()):
            raise ValueError("Expected finite observation times")
        durations = np.diff(clock.astype(np.float64), prepend=self.time)
        if np.any(durations <= 0.):
            raise ValueError("Observation times must increase after the current clock")
        stats = self._run(float(clock[-1])-self.time, max_steps, sparse=sparse, history=(durations, gauges))
        self.time = float(clock[-1])
        return stats

    def get_interval_face_volumes(self):
        """Return signed m³ on all local faces for the last successful interval."""
        if self._mirror is None:
            raise RuntimeError("Run a local interval first")
        return self._plan.face_volumes()


class RustLocalHancock(_NativeLocalHancock):
    """CPU-only Rust plan over the common signed mesh."""

    backend = "rust_cpu"

    def __init__(self, grid, *, device, threads=4, implicit_gravity=False,
                 subcycle_mask=None, subcycle_predictor="cell", cpu_policy="hydraulic",
                 warm_pressure=False, maximum_substep=None, **options):
        try:
            from gpu_execution.leaf_cpu import LeafSurface
        except ImportError as exc:
            raise ImportError("Install the GPU Execution CPU wheel with local grid support") from exc
        self.threads = operator.index(threads)
        if isinstance(threads, bool) or not 1 <= self.threads <= 256:
            raise ValueError("threads must be between 1 and 256")
        if (implicit_gravity or subcycle_mask is not None) and not hasattr(LeafSurface, "bind_pressure"):
            raise RuntimeError("Update GPU Execution to the release with local Rust CPU pressure and subcycles")
        self._surface = LeafSurface
        super().__init__(grid, implicit_gravity=implicit_gravity, subcycle_mask=subcycle_mask, **options)
        self.configure_cpu_schedule(cpu_policy=cpu_policy, subcycle_predictor=subcycle_predictor,
                                    warm_pressure=warm_pressure, maximum_substep=maximum_substep)

    def configure_cpu_schedule(self, *, cpu_policy="hydraulic", subcycle_predictor="cell",
                               warm_pressure=False, maximum_substep=None):
        """Set the local scheduling and inner trial policy before preparing a worker."""
        self._validate_schedule(cpu_policy, subcycle_predictor)
        if (cpu_policy == "measured" or subcycle_predictor == "face") and not hasattr(
                self._surface, "configure_policy"):
            raise RuntimeError("Update GPU Execution for the selected CPU policy")
        if not isinstance(warm_pressure, bool):
            raise TypeError("warm_pressure must be boolean")
        if warm_pressure and (not self.implicit_gravity or self._subcycle is None):
            raise ValueError("Warm pressure requires implicit gravity and subcycling")
        if warm_pressure and not hasattr(self._surface, "set_warm_pressure"):
            raise RuntimeError("Update GPU Execution to use warm pressure")
        checked = self._checked_substep(maximum_substep, self._subcycle is not None)
        if checked is not None and not hasattr(self._surface, "set_maximum_substep"):
            raise RuntimeError("Update GPU Execution to limit the fast mesh step")
        self.maximum_substep = checked
        self.warm_pressure = warm_pressure
        self.cpu_policy = cpu_policy
        self.subcycle_predictor = subcycle_predictor

    def prepare(self):
        if self._closed:
            raise RuntimeError("Rust CPU worker is closed")
        if self._plan is None:
            self._plan = self._surface.from_floodwarp(self, threads=self.threads)
            try:
                if self._plan.settings.get("leaf_separate_fields"):
                    self._plan.separate_fields()
                if self.maximum_substep is not None:
                    self._plan.set_maximum_substep(self.maximum_substep)
                if self.warm_pressure:
                    self._plan.set_warm_pressure(True)
            except BaseException:
                self._discard()
                raise
            self._mirror = self.cells.q.numpy().copy(), self.cells.totals.numpy().copy()
        elif self.threads != self._plan.threads:
            raise RuntimeError("Select threads before preparing a resident worker")
        return dict(backend=self.backend, threads=self.threads, cpu_policy=self.cpu_policy,
                    warm_pressure=self.warm_pressure, maximum_substep=self.maximum_substep,
                    subcycle_predictor=self.subcycle_predictor, cells=self.graph.n,
                    faces=self.faces.axis.size)


class VulkanLocalHancock(_NativeLocalHancock):
    """Direct Vulkan signed-face plan with explicit output synchronisation."""

    backend = "direct_vulkan"

    def __init__(self, grid, *, device, implicit_gravity=False, subcycle_mask=None,
                 subcycle_predictor="cell", switch_policy="hydraulic", **options):
        try:
            from gpu_execution.leaf import LeafSurface
        except ImportError as exc:
            raise ImportError("Install the GPU Execution direct wheel with leaf support") from exc
        if (implicit_gravity or subcycle_mask is not None) and not getattr(LeafSurface, "supports_subcycles", False):
            raise RuntimeError("Update the GPU Execution direct wheel for local pressure and subcycling")
        if switch_policy == "measured" and not getattr(LeafSurface, "supports_measured_switching", False):
            raise RuntimeError("Update GPU Execution for measured switching")
        if subcycle_predictor == "face" and not getattr(LeafSurface, "supports_face_prediction", False):
            raise RuntimeError("Update GPU Execution for local face prediction")
        self._surface = LeafSurface
        super().__init__(grid, implicit_gravity=implicit_gravity, subcycle_mask=subcycle_mask, **options)
        self._validate_schedule(switch_policy, subcycle_predictor)
        self.switch_policy = switch_policy
        self.subcycle_predictor = subcycle_predictor
        self.device = device

    def prepare(self):
        if self._closed:
            raise RuntimeError("Vulkan leaf worker is closed")
        if self._record_shear:
            raise NotImplementedError("Direct leaf execution does not record bed shear")
        if self._plan is None:
            self._plan = self._surface.from_floodwarp(self)
            try:
                if self._plan.settings.get("leaf_separate_fields"):
                    self._plan.separate_fields()
                if self.maximum_substep is not None:
                    if not hasattr(self._plan, "set_maximum_substep"):
                        raise RuntimeError("Update GPU Execution to limit the fast mesh step")
                    self._plan.set_maximum_substep(self.maximum_substep)
            except BaseException:
                self._discard()
                raise
            self._mirror = self.cells.q.numpy().copy(), self.cells.totals.numpy().copy()
        return dict(self._plan.settings, backend=self.backend, maximum_substep=self.maximum_substep,
                    cells=self.graph.n, faces=self.faces.axis.size)

    def _finish_exchange(self, receipt, down, *, gross=None):
        raise NotImplementedError("Direct leaf hydraulics support prescribed source rates only")
