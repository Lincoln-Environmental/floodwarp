# SPDX-License-Identifier: AGPL-3.0-only
"""Accepted-clock observations and physical controls on a signed mesh."""
from contextlib import contextmanager
from time import perf_counter

import numpy as np


def _array(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"Expected finite {name} values with shape {shape}")
    return array.astype(np.float64, copy=False)


def _samples(solver, observations):
    groups = {}
    target = []
    shift = []
    pos = 0
    for row in observations:
        time = float(row.time)
        ids = np.atleast_1d(row.nodes)
        size = solver.faces.axis.size if row.field == "volume" else solver.graph.n
        components = 3 if row.field == "q" else 1
        if (not np.isfinite(time) or time <= solver.time or ids.ndim != 1 or not len(ids)
                or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= size
                or type(row.component) is not int or not 0 <= row.component < components):
            raise ValueError("Invalid local hydraulic observation")
        fields = [row.field]
        if row.field == "q":
            fields = [("depth", "hu", "hv")[row.component]]
        if row.field == "stage":
            fields = ["depth", "bed"]
        scale = _array(np.broadcast_to(row.scale, ids.shape), ids.shape, "observation scale")
        shift.append(_array(np.broadcast_to(row.offset, ids.shape), ids.shape, "observation offset"))
        dest = np.arange(pos, pos+len(ids))
        pos += len(ids)
        for field in fields:
            groups.setdefault(time, []).append((field, ids, scale, dest))
    if not groups:
        raise ValueError("Supply local observations")
    times = sorted(groups)
    fields = []
    factors = []
    for time in times:
        entries = []
        for name, ids, scale, dest in groups[time]:
            entries.append((name, ids))
            target.append(dest)
            factors.append(scale)
        fields.append(entries)
    return (np.diff(times, prepend=solver.time), fields, np.concatenate(target),
            np.concatenate(factors), np.concatenate(shift))


class LocalTrajectory:
    """Read-only snapshot of single-rate hydraulics under one forcing configuration.

    The public boundary vector follows faces.boundary_value. Entries are stage
    (m), per-face discharge (m³/s) or friction slope, according to boundary
    type. Closed and free sides have no continuous controls. Fixed face types,
    dry decisions and the accepted clock are held in each linearization.
    """

    _keys = ("q", "bed", "manning", "rain", "infil", "boundary")

    def __init__(self, solver, observations, budget, limit):
        if type(budget) is not int or not 1 <= budget <= 33:
            raise ValueError("Use 1 to 33 checkpoints including the root")
        if not hasattr(solver._surface, "record_observations"):
            raise RuntimeError("Update GPU Execution for signed-grid derivatives")
        durations, groups, self._dest, self._scale, self._offset = _samples(solver, observations)
        self._budget = budget-1
        self._n = solver.graph.n
        faces = solver.faces
        m = solver.graph.m
        kind = faces.kind.numpy()[m:]
        self._stage = kind == 3
        self._inlet = kind == 4
        self._normal = kind == 5
        self._length = faces.geometry.numpy()[m:, 0].copy()
        self._rating_cells = np.maximum(faces.conn.left.numpy()[m:],
                                        faces.conn.right.numpy()[m:])[self._normal]
        self._n0 = solver.cells.roughness.numpy().copy()
        self._values = faces.boundary_value.numpy().copy()
        boundary = self._values.copy()
        boundary[self._inlet] *= self._length[self._inlet]
        boundary[self._normal] = (boundary[self._normal]*self._n0[self._rating_cells])**2
        boundary.flags.writeable = False
        self.boundary = boundary
        self._controls = {}
        start = perf_counter()
        if solver.backend == "direct_vulkan":
            if not getattr(solver._surface, "supports_local_actions", False):
                raise RuntimeError("Update the direct Vulkan worker for local derivatives")
            options = dict(action_capacity=(limit, self._dest.size))
        else:
            options = dict(threads=solver.threads)
        self._plan = solver._surface.from_floodwarp(solver, **options)
        try:
            ready = perf_counter()
            if solver.backend == "direct_vulkan":
                setup_transfers = self._plan.take_transfers()
            report = self._plan.record_observations(durations, groups, limit=limit)
            self.predictions = self._read(report.pop("predictions"))
            self.stops = report.pop("stops")
            dt = report.pop("clock")
            self.schedule = np.column_stack((solver.time+np.r_[0., np.cumsum(dt[:-1])], dt))
            self.diagnostics = dict(report, prepare_s=ready-start, record_s=perf_counter()-ready,
                                    backend=solver.backend, checkpoints=budget)
            if solver.backend == "direct_vulkan":
                self.diagnostics.update(adapter=self._plan.settings["device"],
                                        pipeline_s=self._plan.settings["pipeline_s"],
                                        allocated_bytes=self._plan.settings["allocated_bytes"],
                                        setup_transfers=setup_transfers,
                                        record_transfers=self._plan.take_transfers())
            else:
                self.diagnostics["threads"] = solver.threads
        except BaseException:
            self.close()
            raise

    def _read(self, values, *, tangent=False):
        output = np.zeros_like(self._offset) if tangent else self._offset.copy()
        np.add.at(output, self._dest, values*self._scale)
        return output

    def _validate(self, fields):
        values = {}
        for name, value in fields.items():
            if name not in self._keys:
                raise ValueError(f"Unknown local control {name!r}")
            shape = self.boundary.shape if name == "boundary" else ((self._n, 3) if name == "q" else (self._n,))
            values[name] = _array(value, shape, name)
        return values

    def _physical(self, controls):
        n = controls.get("manning", self._n0)[self._rating_cells]
        b = controls.get("boundary", self.boundary)
        slope = b[self._normal]
        if np.any(n <= 0.) or np.any(slope <= 0.) or np.any(b[self._inlet] <= 0.):
            raise ValueError("Inflow, rating slope and normal-depth Manning n must be positive")
        rating = self._values[self._normal]*np.sqrt(slope/self.boundary[self._normal])
        return b, n, slope, rating*(self._n0[self._rating_cells]/n)

    def _planes(self, controls, direction=None):
        result = dict(controls if direction is None else direction)
        if "q" in result:
            q = result.pop("q")
            result.update(depth=q[:, 0], hu=q[:, 1], hv=q[:, 2])
        if "boundary" in result or "manning" in result and self._normal.any():
            b, n, slope, rating = self._physical(controls)
            if direction is None:
                values = self._values.copy()
                values[self._stage] = b[self._stage]
                values[self._inlet] = b[self._inlet]/self._length[self._inlet]
                values[self._normal] = rating
            else:
                values = np.zeros_like(b)
                if "boundary" in direction:
                    db = direction["boundary"]
                    values[self._stage] = db[self._stage]
                    values[self._inlet] = db[self._inlet]/self._length[self._inlet]
                    values[self._normal] = .5*rating*db[self._normal]/slope
                if "manning" in direction:
                    values[self._normal] -= rating*direction["manning"][self._rating_cells]/n
            result["boundary"] = values
        return result

    def _account(self, kind, stats):
        if self.diagnostics["backend"] == "direct_vulkan":
            stats.update(self._plan.take_transfers())
            if kind == "reverse":
                stats["additional_forward_steps"] = stats["replay_steps"] - len(self.schedule)
        self.diagnostics[kind] = stats

    def replay(self, *, controls=None):
        """Evaluate absolute replacement fields, retaining the original accepted step lengths."""
        fields = dict(self._controls)
        if controls is not None:
            fields.update(self._validate(controls))
        stats, values = self._plan.fixed_action(controls=self._planes(fields))
        self._account("replay", stats)
        return self._read(values)

    @contextmanager
    def linearized_trial(self, controls):
        """Compute derivatives at a trial state without modifying the live solver."""
        old, prediction = self._controls, self.predictions
        self._controls = dict(old, **self._validate(controls))
        try:
            if self._plan.settings.get("leaf_forward_roots") and self._budget:
                stats, values = self._plan.fixed_action(controls=self._planes(self._controls),
                                                        checkpoints=self._budget)
                self._account("replay", stats)
                self.predictions = self._read(values)
            else:
                self.predictions = self.replay()
            yield self
        finally:
            self._controls, self.predictions = old, prediction

    def jvp(self, direction):
        controls = self._controls
        stats, values = self._plan.fixed_action(controls=self._planes(controls),
                                                direction=self._planes(controls, self._validate(direction)))
        self._account("tangent", stats)
        return self._read(values, tangent=True)

    def vjp(self, forcing, *, fields=None):
        names = self._keys if fields is None else tuple(fields)
        if not names or not set(names).issubset(self._keys):
            raise ValueError("Invalid local gradient fields")
        weights = _array(forcing, self.predictions.shape, "observation seed")
        options = {}
        if self._plan.settings.get("leaf_selected_gradients"):
            planes = set(names)
            if "q" in planes:
                planes.remove("q")
                planes.update(("depth", "hu", "hv"))
            # Normal-depth rating coefficients depend on the local n.
            if "manning" in planes and self._normal.any():
                planes.add("boundary")
            options["gradients"] = planes
        stats, grad = self._plan.fixed_action(controls=self._planes(self._controls),
                                              seed=weights[self._dest]*self._scale,
                                              checkpoints=self._budget, **options)
        stats["gradient_bytes"] = sum(field.nbytes for field in grad.values())
        self._account("reverse", stats)
        if "boundary" in grad:
            _, n, slope, rating = self._physical(self._controls)
            db = grad["boundary"]
            db[self._inlet] /= self._length[self._inlet]
            if "manning" in names:
                np.add.at(grad["manning"], self._rating_cells, -db[self._normal]*rating/n)
            db[self._normal] *= .5*rating/slope
        if "q" in names:
            grad["q"] = np.column_stack((grad["depth"], grad["hu"], grad["hv"]))
        return {name: grad[name].copy() for name in names}

    def close(self):
        self._plan.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
