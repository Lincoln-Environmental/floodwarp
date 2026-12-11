"""Accepted water packets and coefficient preparation retained on a Warp device.

Field arrays are flat FP64 in ascending logical-z order; tensors are (N,3,3).
Host configuration is uploaded at construction. Resident inputs never download
their fields. Public ``to_host`` is an explicit diagnostic/interchange export.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np
import warp as wp

from ..backend.precision import PrecisionPolicy
from . import device_flow_kernels as kernels
from .device_geometry import device_geometry
from .flow import FlowInterval
from .model import _dispersion_tensor


def _field(values, geometry, size, name):
    if isinstance(values, wp.array):
        if values.dtype != wp.float64 or values.device != geometry.device or values.size != size:
            raise ValueError(f"{name} must be FP64 with {size} entries on {geometry.device}.")
        return values.flatten()
    raw = np.asarray(values, dtype=np.float64)
    if raw.ndim == 0:
        return geometry.constant(raw.item(), size)
    if raw.size != size:
        raise ValueError(f"{name} must be scalar or contain {size} entries.")
    return geometry.upload(raw.reshape(-1))


def _boundary(values, geometry, name, result=None, flags=None):
    if result is None:
        result = wp.empty(geometry.n_faces, dtype=wp.float64, device=geometry.device)
    result.fill_(float("nan"))
    if values is None:
        return result
    if not isinstance(values, Mapping) or any(side not in geometry.side_face_indices for side in values):
        raise ValueError(f"{name} must map physical xmin/xmax/ymin/ymax/zmin/zmax sides.")
    if flags is None:
        flags = wp.zeros(1, dtype=wp.int32, device=geometry.device)
    else:
        flags.zero_()
    for side, data in values.items():
        indices = geometry.side_face_indices[side].ravel()
        if isinstance(data, wp.array):
            supplied = _field(data, geometry, indices.size, name)
        else:
            raw = np.asarray(data, dtype=np.float64)
            if raw.ndim == 0:
                if not np.isfinite(raw.item()) or raw.item() < 0.0:
                    raise ValueError(f"{name}[{side}] must be finite and nonnegative.")
                supplied = geometry.constant(raw.item(), indices.size)
            else:
                try:
                    raw = np.broadcast_to(raw, geometry.side_face_indices[side].shape)
                except ValueError as error:
                    raise ValueError(f"{name}[{side}] has incompatible shape.") from error
                if np.any(~np.isfinite(raw)) or np.any(raw < 0.0):
                    raise ValueError(f"{name}[{side}] must be finite and nonnegative.")
                supplied = _field(raw, geometry, indices.size, name)
        key = "boundary_" + side
        if not hasattr(geometry, key):
            setattr(geometry, key, geometry.upload(indices, wp.int32))
        wp.launch(kernels.scatter_boundary, dim=indices.size,
            inputs=[getattr(geometry, key), supplied, result, flags], device=geometry.device)
    if int(flags.numpy()[0]):
        raise ValueError(f"{name} must contain finite nonnegative concentrations.")
    return result


def _boundary_configuration(values, geometry, name):
    """Upload immutable prescribed side data once, before numerical preparation."""
    if values is None:
        return None
    if not isinstance(values, Mapping) or any(side not in geometry.side_face_indices for side in values):
        raise ValueError(f"{name} must map physical xmin/xmax/ymin/ymax/zmin/zmax sides.")
    result = {}
    for side, data in values.items():
        shape = geometry.side_face_indices[side].shape
        if isinstance(data, wp.array):
            result[side] = _field(data, geometry, int(np.prod(shape)), name)
            continue
        raw = np.asarray(data, dtype=np.float64)
        if raw.ndim == 0:
            if not np.isfinite(raw.item()) or raw.item() < 0.0:
                raise ValueError(f"{name}[{side}] must be finite and nonnegative.")
            result[side] = float(raw.item())
            continue
        if raw.ndim == 1 and raw.size == int(np.prod(shape)):
            raw = raw.reshape(shape)
        try:
            raw = np.broadcast_to(raw, shape)
        except ValueError as error:
            raise ValueError(f"{name}[{side}] has incompatible shape.") from error
        if np.any(~np.isfinite(raw)) or np.any(raw < 0.0):
            raise ValueError(f"{name}[{side}] must be finite and nonnegative.")
        result[side] = geometry.upload(raw.reshape(-1))
    return MappingProxyType(result)


def _geometry_struct(geometry):
    result = getattr(geometry, "kernel_geometry", None)
    if result is None:
        result = kernels.FlowGeometry()
        for name in kernels.FlowGeometry.vars:
            if name == "terrain":
                result.terrain = int(geometry.terrain)
            else:
                setattr(result, name, getattr(geometry, name))
        geometry.kernel_geometry = result
    return result


@dataclass(frozen=True)
class DeviceFlowInterval:
    """Owned or read-only borrowed resident arrays for one accepted interval.

    Native receipt arrays are owned snapshots. A caller supplying mutable Warp
    arrays must keep them unchanged until its transaction completes. Explicit
    ``to_host()`` returns the established immutable host packet.
    """

    grid: Any
    start_time: float
    end_time: float
    device: Any
    water_volume_start: Any
    water_volume_end: Any
    qx_volume: Any
    qy_volume: Any
    qz_volume: Any
    dispersion: Any = 0.0
    inflow_concentrations: Any = None
    dispersion_boundaries: Any = None
    injection_volume: Any = 0.0
    injection_concentration: Any = 0.0
    extraction_volume: Any = 0.0
    evaporation_volume: Any = 0.0
    mass_loading: Any = 0.0
    absolute_face_volumes: Any = None
    label: str | None = None
    dispersion_configuration: Any = None
    dispersion_token: Any = None
    device_resident: ClassVar[bool] = True
    _prepared: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def __post_init__(self):
        start, end = float(self.start_time), float(self.end_time)
        if not np.isfinite(start) or not np.isfinite(end) or not np.isfinite(end - start) or end <= start:
            raise ValueError("Resident flow requires finite increasing interval times.")
        if self.label is not None and not isinstance(self.label, str):
            raise TypeError("label must be a string or None.")
        object.__setattr__(self, "start_time", start)
        object.__setattr__(self, "end_time", end)
        geometry = device_geometry(self.grid, self.device)
        object.__setattr__(self, "device", geometry.device)
        for name in ("inflow_concentrations", "dispersion_boundaries"):
            object.__setattr__(self, name, _boundary_configuration(getattr(self, name), geometry, name))
        for name in ("water_volume_start", "water_volume_end", "injection_volume",
                "injection_concentration", "extraction_volume", "evaporation_volume", "mass_loading"):
            object.__setattr__(self, name, _field(getattr(self, name), geometry, self.grid.size, name))
        sizes = (self.grid.nz * self.grid.ny * (self.grid.nx + 1),
            self.grid.nz * (self.grid.ny + 1) * self.grid.nx,
            (self.grid.nz + 1) * self.grid.ny * self.grid.nx)
        for name, size in zip(("qx_volume", "qy_volume", "qz_volume"), sizes, strict=True):
            object.__setattr__(self, name, _field(getattr(self, name), geometry, size, name))
        if self.absolute_face_volumes is not None:
            if len(self.absolute_face_volumes) != 3:
                raise ValueError("absolute_face_volumes requires all three axes.")
            object.__setattr__(self, "absolute_face_volumes", tuple(
                _field(value, geometry, size, "absolute_face_volumes")
                for value, size in zip(self.absolute_face_volumes, sizes, strict=True)))
        if isinstance(self.dispersion, wp.array):
            if self.dispersion.dtype != wp.float64 or self.dispersion.device != geometry.device or self.dispersion.size != self.grid.size * 9:
                raise ValueError("Resident dispersion must be FP64 with shape (N,3,3).")
            object.__setattr__(self, "dispersion", self.dispersion.reshape((self.grid.size, 3, 3)))
        else:
            configuration = np.asarray(self.dispersion, dtype=np.float64).copy()
            configuration.flags.writeable = False
            key = (configuration.shape, configuration.tobytes())
            cache = getattr(geometry, "dispersion_cache", None)
            if cache is None:
                cache = {}
                geometry.dispersion_cache = cache
            if key not in cache:
                tensor = _dispersion_tensor(configuration, self.grid.shape).reshape(self.grid.size, 3, 3)
                if len(cache) >= 8:
                    cache.clear()
                cache[key] = geometry.upload(tensor)
            object.__setattr__(self, "dispersion", cache[key])
            object.__setattr__(self, "dispersion_configuration", configuration)
            object.__setattr__(self, "dispersion_token", key)

    @property
    def duration(self):
        return self.end_time - self.start_time

    @property
    def shape(self):
        return self.grid.shape

    @classmethod
    def from_host(cls, interval, grid, device):
        fields = {name: getattr(interval, name) for name in FlowInterval.__dataclass_fields__ if name != "_"}
        return cls(grid=grid, device=device, **fields)

    def prepare(self, grid, precision_policy=None, water_balance_atol=1.0e-12, water_balance_rtol=1.0e-10, *, workspace=None, cache=True, build_coefficients=True):
        """Validate resident forcing, optionally reusing an execution-owned workspace.

        The default prepared object is retained by this packet. Controllers use
        ``cache=False`` and their own ``workspace`` to avoid retaining numerical
        scratch arrays in accepted hydraulic history.
        """
        if grid is not self.grid:
            raise ValueError("Resident packet must use its captured grid object.")
        policy = precision_policy or PrecisionPolicy()
        if workspace is not None:
            if workspace.grid is not grid or workspace.device != self.device or workspace.precision_policy != policy or workspace.build_coefficients != build_coefficients:
                raise ValueError("Resident workspace cannot change grid, device or precision.")
            workspace.rebind(self, water_balance_atol, water_balance_rtol)
            return workspace
        if not cache:
            return PreparedDeviceFlowInterval(self, policy, water_balance_atol, water_balance_rtol, build_coefficients=build_coefficients)
        key = (str(policy.storage_dtype), str(policy.reduction_dtype), float(water_balance_atol), float(water_balance_rtol), bool(build_coefficients))
        if key not in self._prepared:
            self._prepared[key] = PreparedDeviceFlowInterval(self, policy, water_balance_atol, water_balance_rtol, build_coefficients=build_coefficients)
        return self._prepared[key]

    def to_host(self):
        fields = {}
        face_shapes = ((self.grid.nz, self.grid.ny, self.grid.nx + 1),
            (self.grid.nz, self.grid.ny + 1, self.grid.nx),
            (self.grid.nz + 1, self.grid.ny, self.grid.nx))
        shapes = dict(zip(("qx_volume", "qy_volume", "qz_volume"), face_shapes, strict=True))
        geometry = device_geometry(self.grid, self.device)
        for name in FlowInterval.__dataclass_fields__:
            if name == "_":
                continue
            value = getattr(self, name)
            if isinstance(value, wp.array):
                value = value.numpy().copy()
                if name == "dispersion":
                    value = value.reshape(self.grid.shape + (3, 3))
                else:
                    value = value.reshape(shapes.get(name, self.grid.shape))
            elif name in ("inflow_concentrations", "dispersion_boundaries") and value is not None:
                value = {side: array.numpy().copy().reshape(geometry.side_face_indices[side].shape)
                    if isinstance(array, wp.array) else array for side, array in value.items()}
            elif name == "absolute_face_volumes" and value is not None:
                value = tuple(array.numpy().copy().reshape(shape)
                    for array, shape in zip(value, face_shapes, strict=True))
            fields[name] = value
        return FlowInterval(**fields)


class DeviceTransportProblem:
    """Persistent stage arrays; prepared stages are internal numerical workspaces."""

    device_resident = True

    def __init__(self, prepared):
        self.prepared = prepared
        self.geometry = prepared.geometry
        geometry = self.geometry
        self.grid, self.shape, self.size, self.n_faces = geometry.grid, geometry.shape, geometry.size, geometry.n_faces
        self.storage_dtype = prepared.precision_policy.storage_dtype
        self.precision_policy = prepared.precision_policy
        self.allow_dry = True
        for name in ("active", "left", "right", "axis", "side", "cell_faces", "neighbours", "centres", "cell_widths", "dispersion_indptr", "dispersion_indices"):
            setattr(self, name, getattr(geometry, name))
        cell_count = self.size if prepared.build_coefficients else 0
        face_count = self.n_faces if prepared.build_coefficients else 0
        entries = geometry.dispersion_indices.size if prepared.build_coefficients else 0
        self.water_volume = wp.empty(cell_count, dtype=wp.float64, device=geometry.device)
        self.dispersion_data = wp.empty(entries, dtype=wp.float64, device=geometry.device)
        self.dispersion_offset = wp.empty(face_count, dtype=wp.float64, device=geometry.device)
        self.linear_diagonal = wp.empty(cell_count, dtype=wp.float64, device=geometry.device)
        self.explicit_rate = wp.zeros_like(self.linear_diagonal)
        self.gradient = wp.empty((cell_count, 7, 3), dtype=wp.float64, device=geometry.device)
        self.gradient_offset = wp.empty((cell_count, 3), dtype=wp.float64, device=geometry.device)
        self.flags = wp.zeros(1, dtype=wp.int32, device=geometry.device)
        self.statistics = wp.zeros(2, dtype=wp.float64, device=geometry.device)
        self.fields = kernels.FlowFields()
        self.bind(prepared)
        self.maximum_explicit_rate = 0.0
        self.maximum_water = 0.0

    def bind(self, prepared):
        """Retain stage storage and refresh references to the current packet."""
        self.prepared = prepared
        if not prepared.build_coefficients:
            self.water_volume = prepared.water_start
        fields = self.fields
        fields.water = self.water_volume
        for name, source in (("water_rate", "water_rate"), ("injection", "injection_rate"),
                ("concentration", "injection_concentration"), ("extraction", "extraction_rate"),
                ("evaporation", "water_loss_rate"), ("loading", "mass_loading_rate"),
                ("injection_mass", "injection_mass"), ("source", "source"),
                ("face_flow", "face_flow"), ("inflow", "inflow"), ("boundary", "boundary"),
                ("dispersion", "dispersion")):
            setattr(self, source, getattr(prepared, source))
            setattr(fields, name, getattr(prepared, source))
        fields.gradient, fields.gradient_offset = self.gradient, self.gradient_offset
        fields.coefficients, fields.offset = self.dispersion_data, self.dispersion_offset
        fields.diagonal, fields.explicit_rate = self.linear_diagonal, self.explicit_rate
        self.time = None

    def evaluate(self, time):
        if time == self.time:
            return self
        parent = self.prepared
        fraction = (time - parent.start_time) / parent.duration
        wp.launch(kernels.affine_water, dim=self.size,
            inputs=[parent.water_start, parent.water_end, fraction, self.water_volume], device=parent.device)
        self.flags.zero_()
        self.statistics.zero_()
        wp.launch(kernels.prepare_gradients, dim=self.size,
            inputs=[parent.kernel_geometry, self.fields], device=parent.device)
        wp.launch(kernels.prepare_face_coefficients, dim=self.n_faces,
            inputs=[parent.kernel_geometry, self.fields, self.flags], device=parent.device)
        wp.launch(kernels.prepare_diagonal_rate, dim=self.size,
            inputs=[parent.kernel_geometry, self.fields, self.flags, self.statistics], device=parent.device)
        if int(self.flags.numpy()[0]):
            raise ValueError("Resident transport coefficients have invalid geometry or overflow.")
        metrics = self.statistics.numpy()
        self.maximum_explicit_rate = float(metrics[0])
        self.maximum_water = float(metrics[1])
        self.time = float(time)
        return self


class PreparedDeviceFlowInterval:
    """Device-validated accepted water with cached fixed transport topology."""

    device_resident = True

    def __init__(self, interval, policy, atol, rtol, *, build_coefficients=True):
        if not np.isfinite(atol) or not np.isfinite(rtol) or atol < 0.0 or rtol < 0.0:
            raise ValueError("Water tolerances must be finite and nonnegative.")
        self.interval, self.grid = interval, interval.grid
        self.device, self.geometry = interval.device, device_geometry(interval.grid, interval.device)
        self.kernel_geometry = _geometry_struct(self.geometry)
        self.shape = interval.grid.shape
        self.start_time, self.end_time, self.duration = interval.start_time, interval.end_time, interval.duration
        self.precision_policy, self.label = policy, interval.label
        self.build_coefficients = bool(build_coefficients)
        self.water_balance_atol, self.water_balance_rtol = float(atol), float(rtol)
        self.water_start, self.water_end = interval.water_volume_start, interval.water_volume_end
        self.active = self.geometry.active
        for name in ("injection_volume", "injection_concentration", "extraction_volume", "evaporation_volume", "mass_loading", "dispersion", "dispersion_configuration", "dispersion_token", "qx_volume", "qy_volume", "qz_volume", "absolute_face_volumes"):
            setattr(self, name, getattr(interval, name))
        reuse = hasattr(self, "_flags")
        if not reuse:
            self._flags = wp.zeros(1, dtype=wp.int32, device=self.device)
            self._metrics = wp.zeros(2, dtype=wp.float64, device=self.device)
            for name in ("water_rate", "injection_rate", "extraction_rate", "water_loss_rate", "mass_loading_rate", "injection_mass", "source"):
                setattr(self, name, wp.zeros(self.grid.size, dtype=wp.float64, device=self.device))
            self.face_flow = wp.zeros(self.geometry.n_faces, dtype=wp.float64, device=self.device)
            self._absolute = wp.empty(self.geometry.n_faces, dtype=wp.float64, device=self.device)
            self._no_absolute = wp.empty(0, dtype=wp.float64, device=self.device)
        self.inflow = _boundary(interval.inflow_concentrations, self.geometry, "inflow_concentrations",
            getattr(self, "inflow", None), self._flags)
        self.boundary = _boundary(interval.dispersion_boundaries, self.geometry, "dispersion_boundaries",
            getattr(self, "boundary", None), self._flags)
        offset = 0
        for value in (self.qx_volume, self.qy_volume, self.qz_volume):
            wp.copy(self.face_flow, value, dest_offset=offset, count=value.size)
            offset += value.size
        wp.launch(kernels.scale_field, dim=self.face_flow.size,
            inputs=[self.face_flow, 1.0 / self.duration, self.face_flow], device=self.device)
        if reuse:
            self._start_problem.bind(self)
            self._end_problem.bind(self)
        else:
            self._start_problem = DeviceTransportProblem(self)
            self._end_problem = DeviceTransportProblem(self) if self.build_coefficients else self._start_problem
        wp.launch(kernels.prepare_sources, dim=self.grid.size,
            inputs=[self.water_start, self.water_end, self.injection_volume,
                self.extraction_volume, self.evaporation_volume, self.mass_loading,
                self.duration, self._start_problem.fields], device=self.device)
        absolute = self._no_absolute
        if self.absolute_face_volumes is not None:
            absolute = self._absolute
            offset = 0
            for value in self.absolute_face_volumes:
                wp.copy(absolute, value, dest_offset=offset, count=value.size)
                offset += value.size
        self._flags.zero_()
        self._metrics.zero_()
        wp.launch(kernels.validate_cells, dim=self.grid.size,
            inputs=[self.kernel_geometry, self._start_problem.fields, self.water_start,
                self.water_end, atol, rtol, self._flags, self._metrics], device=self.device)
        wp.launch(kernels.validate_faces, dim=self.geometry.n_faces,
            inputs=[self.kernel_geometry, self._start_problem.fields, absolute, self.duration,
                atol, rtol, self._flags, self._metrics], device=self.device)
        flags = int(self._flags.numpy()[0])
        if flags:
            errors = {1: "non-finite or negative water/source data", 2: "nonzero inactive inventory/source",
                4: "water transfers do not balance storage", 8: "dry-throughout water transfers",
                16: "dispersion must be finite symmetric positive semidefinite", 32: "non-finite face flow",
                64: "flow touches inactive cells", 128: "unresolved face-flow reversal",
                256: "boundary inflow needs finite nonnegative concentration"}
            raise ValueError("Resident flow validation: " + "; ".join(message for code, message in errors.items() if flags & code))
        values = self._metrics.numpy()
        self.water_balance_error, self.maximum_inflow_concentration = float(values[0]), float(values[1])
        self.metrics = {"water_balance_error": self.water_balance_error,
            "maximum_inflow_concentration": self.maximum_inflow_concentration}
        if self.build_coefficients:
            self._start_problem.evaluate(self.start_time)

    def rebind(self, interval, water_balance_atol=None, water_balance_rtol=None):
        """Reuse this controller-owned scratch space for the next accepted packet."""
        if interval.grid is not self.grid or interval.device != self.device:
            raise ValueError("Resident workspace cannot change grid or device.")
        atol = self.water_balance_atol if water_balance_atol is None else water_balance_atol
        rtol = self.water_balance_rtol if water_balance_rtol is None else water_balance_rtol
        self.__init__(interval, self.precision_policy, atol, rtol, build_coefficients=self.build_coefficients)
        return self

    def water_at(self, time):
        value = float(time)
        if value < self.start_time or value > self.end_time or not np.isfinite(value):
            raise ValueError("Requested time is outside the prepared resident interval.")
        if value == self.start_time:
            return self.water_start
        if value == self.end_time:
            return self.water_end
        result = wp.empty(self.grid.size, dtype=wp.float64, device=self.device)
        wp.launch(kernels.affine_water, dim=self.grid.size,
            inputs=[self.water_start, self.water_end, (value - self.start_time) / self.duration, result], device=self.device)
        return result

    def problem_at(self, time, *, role="end"):
        if not self.build_coefficients:
            raise ValueError("Field-only preparation does not construct an ADE operator.")
        value = float(time)
        if value < self.start_time or value > self.end_time or not np.isfinite(value):
            raise ValueError("Requested stage is outside the resident interval.")
        if role == "start" or value == self.start_time:
            return self._start_problem.evaluate(value)
        return self._end_problem.evaluate(value)

    def water_matches(self, values):
        self._flags.zero_()
        wp.launch(kernels.compare_water, dim=self.grid.size,
            inputs=[self.water_start, values, self.active, self._flags], device=self.device)
        return (int(self._flags.numpy()[0]) & 1) == 0

    def changes_dry_status(self, start, end):
        self._flags.zero_()
        wp.launch(kernels.compare_water, dim=self.grid.size,
            inputs=[start, end, self.active, self._flags], device=self.device)
        return bool(int(self._flags.numpy()[0]) & 2)

    def slice(self, start_time, end_time):
        """Restrict time bounds while preserving the original validated rates."""
        return PreparedDeviceFlowWindow(self, start_time, end_time)


class PreparedDeviceFlowWindow:
    """Resident view of an affine water path without re-forming its ledger."""

    device_resident = True

    def __init__(self, parent, start_time, end_time):
        self._parent = parent
        self.start_time, self.end_time = float(start_time), float(end_time)
        if not np.isfinite(self.start_time) or not np.isfinite(self.end_time) or self.end_time <= self.start_time:
            raise ValueError("A prepared flow window requires finite increasing times.")
        if self.start_time < parent.start_time or self.end_time > parent.end_time:
            raise ValueError("Requested window is outside the prepared resident interval.")
        self.duration = self.end_time - self.start_time
        self.water_start = parent.water_at(self.start_time)
        self.water_end = parent.water_at(self.end_time)

    def __getattr__(self, name):
        return getattr(self._parent, name)

    def _checked_time(self, time):
        value = float(time)
        if not np.isfinite(value) or value < self.start_time or value > self.end_time:
            raise ValueError("Requested time is outside the prepared resident window.")
        return value

    def water_at(self, time):
        return self._parent.water_at(self._checked_time(time))

    def problem_at(self, time, *, role="end"):
        return self._parent.problem_at(self._checked_time(time), role=role)

    def water_matches(self, values):
        self._flags.zero_()
        wp.launch(kernels.compare_water, dim=self.grid.size,
            inputs=[self.water_start, values, self.active, self._flags], device=self.device)
        return (int(self._flags.numpy()[0]) & 1) == 0

    def slice(self, start_time, end_time):
        return PreparedDeviceFlowWindow(self._parent,
            self._checked_time(start_time), self._checked_time(end_time))
