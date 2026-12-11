"""Resident native receipt conversion, retaining physical face-volume signs.

Only configuration and fixed geometry are accepted from the host here. Native
water inventories, transfers, source splits and donor checks stay on device.
"""

from dataclasses import replace

import numpy as np
import warp as wp

from .device_flow import DeviceFlowInterval, _field
from .device_geometry import device_geometry
from .model import _dispersion_tensor

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.kernel
def _scale(values: wp.array(dtype=wp.float64), factor: wp.float64,
        result: wp.array(dtype=wp.float64)):
    cell = wp.tid()
    result[cell] = values[cell] * factor


@wp.kernel
def _surface_cells(depth_start: wp.array(dtype=wp.float64), depth_end: wp.array(dtype=wp.float64),
        added: wp.array(dtype=wp.float64), removed: wp.array(dtype=wp.float64),
        area: wp.array(dtype=wp.float64), start: wp.array(dtype=wp.float64),
        end: wp.array(dtype=wp.float64), injection: wp.array(dtype=wp.float64),
        extraction: wp.array(dtype=wp.float64)):
    cell = wp.tid()
    start[cell] = depth_start[cell] * area[cell]
    end[cell] = depth_end[cell] * area[cell]
    injection[cell] = added[cell] * area[cell]
    extraction[cell] = removed[cell] * area[cell]


@wp.kernel
def _reserve_source(actual: wp.array(dtype=wp.float64), linked: wp.array(dtype=wp.float64),
        remaining: wp.array(dtype=wp.float64), status: wp.array(dtype=wp.int32)):
    cell = wp.tid()
    value = linked[cell]
    if not wp.isfinite(value) or value < wp.float64(0.0):
        wp.atomic_or(status, 0, 1)
    elif value > actual[cell]:
        wp.atomic_or(status, 0, 2)
    if value != wp.float64(0.0):
        wp.atomic_or(status, 0, 4)
    remaining[cell] = actual[cell] - value


@wp.kernel
def _reverse_field(native: wp.array(dtype=wp.float64), nx: int, ny: int, nz: int,
        components: int, result: wp.array(dtype=wp.float64)):
    index = wp.tid()
    cell = index // components
    component = index % components
    plane = nx * ny
    target = (nz - 1 - cell // plane) * plane + cell % plane
    result[target * components + component] = native[index]


@wp.kernel
def _tensor_field(native: wp.array(dtype=wp.float64), kind: int, count: int,
        reverse: int, nx: int, ny: int, nz: int, surface: int,
        result: wp.array(dtype=wp.float64), status: wp.array(dtype=wp.int32)):
    index = wp.tid()
    cell, component = index // 9, index % 9
    row, column = component // 3, component % 3
    source = cell
    if count == 1:
        source = 0
    value = wp.float64(0.0)
    if kind == 1:
        if row == column:
            value = native[source]
        if surface != 0 and row == 2:
            value = wp.float64(0.0)
    elif kind == 3:
        if row == column:
            value = native[source * 3 + row]
    else:
        value = native[source * 9 + component]
    if surface != 0 and (row == 2 or column == 2) and value != wp.float64(0.0):
        wp.atomic_or(status, 0, 1)
    target = cell
    if reverse != 0:
        plane = nx * ny
        target = (nz - 1 - cell // plane) * plane + cell % plane
    result[target * 9 + component] = value


@wp.kernel
def _richards_cells(ids: wp.array(dtype=wp.int32), nx: int, ny: int, nz: int,
        theta_start: wp.array(dtype=wp.float64), theta_end: wp.array(dtype=wp.float64),
        cell_volume: wp.array(dtype=wp.float64),
        source_in: wp.array(dtype=wp.float64), source_out: wp.array(dtype=wp.float64),
        fraction: wp.array(dtype=wp.float64), start: wp.array(dtype=wp.float64),
        end: wp.array(dtype=wp.float64), injection: wp.array(dtype=wp.float64),
        extraction: wp.array(dtype=wp.float64), evaporation: wp.array(dtype=wp.float64),
        status: wp.array(dtype=wp.int32)):
    cell = wp.tid()
    source = ids[cell]
    plane = nx * ny
    target = (nz - 1 - source // plane) * plane + source % plane
    amount = fraction[source]
    if not wp.isfinite(amount) or amount < wp.float64(0.0) or amount > wp.float64(1.0):
        wp.atomic_or(status, 0, 1)
    if (not wp.isfinite(theta_start[cell]) or not wp.isfinite(theta_end[cell])
            or theta_start[cell] < wp.float64(0.0) or theta_start[cell] > wp.float64(1.0)
            or theta_end[cell] < wp.float64(0.0) or theta_end[cell] > wp.float64(1.0)):
        wp.atomic_or(status, 0, 2)
    # Match the established transport theta*V ordering exactly. Native
    # hydraulic V can differ by one rounding unit (dx*dy*dz versus dz*dy*dx).
    start[target] = theta_start[cell] * cell_volume[target]
    end[target] = theta_end[cell] * cell_volume[target]
    injection[target] = source_in[cell]
    extraction[target] = source_out[cell] * (wp.float64(1.0) - amount)
    evaporation[target] = source_out[cell] * amount


@wp.kernel
def _fraction_bounds(fraction: wp.array(dtype=wp.float64), status: wp.array(dtype=wp.int32)):
    cell = wp.tid()
    value = fraction[cell]
    if not wp.isfinite(value) or value < wp.float64(0.0) or value > wp.float64(1.0):
        wp.atomic_or(status, 0, 1)


@wp.kernel
def _richards_internal(ids: wp.array(dtype=wp.int32), owner: wp.array(dtype=wp.int32),
        axis: wp.array(dtype=wp.int32), nx: int, ny: int, nz: int,
        volume: wp.array(dtype=wp.float64), absolute: wp.array(dtype=wp.float64),
        qx: wp.array(dtype=wp.float64), qy: wp.array(dtype=wp.float64),
        qz: wp.array(dtype=wp.float64), ax: wp.array(dtype=wp.float64),
        ay: wp.array(dtype=wp.float64), az: wp.array(dtype=wp.float64)):
    face = wp.tid()
    cell = ids[owner[face]]
    i = cell % nx
    j = cell // nx % ny
    k = nz - 1 - cell // (nx * ny)
    value, gross = volume[face], absolute[face]
    if axis[face] == 0:
        target = (k * ny + j) * (nx + 1) + i + 1
        qx[target] = value
        ax[target] = gross
    elif axis[face] == 1:
        target = (k * (ny + 1) + j + 1) * nx + i
        qy[target] = value
        ay[target] = gross
    else:
        target = (k * ny + j) * nx + i
        qz[target] = -value
        az[target] = gross


@wp.kernel
def _richards_boundary(ids: wp.array(dtype=wp.int32), owner: wp.array(dtype=wp.int32),
        local: wp.array(dtype=wp.int32), nx: int, ny: int, nz: int,
        volume: wp.array(dtype=wp.float64), absolute: wp.array(dtype=wp.float64),
        qx: wp.array(dtype=wp.float64), qy: wp.array(dtype=wp.float64),
        qz: wp.array(dtype=wp.float64), ax: wp.array(dtype=wp.float64),
        ay: wp.array(dtype=wp.float64), az: wp.array(dtype=wp.float64)):
    face = wp.tid()
    cell = ids[owner[face]]
    i = cell % nx
    j = cell // nx % ny
    k = nz - 1 - cell // (nx * ny)
    value, gross = volume[face], absolute[face]
    side = local[face]
    if side == 0:
        target = (k * ny + j) * (nx + 1) + i
        qx[target] = -value
        ax[target] = gross
    elif side == 1:
        target = (k * ny + j) * (nx + 1) + i + 1
        qx[target] = value
        ax[target] = gross
    elif side == 2:
        target = (k * (ny + 1) + j) * nx + i
        qy[target] = -value
        ay[target] = gross
    elif side == 3:
        target = (k * (ny + 1) + j + 1) * nx + i
        qy[target] = value
        ay[target] = gross
    elif side == 4:
        target = ((k + 1) * ny + j) * nx + i
        qz[target] = value
        az[target] = gross
    else:
        target = (k * ny + j) * nx + i
        qz[target] = -value
        az[target] = gross


@wp.kernel
def _top_links(qz: wp.array(dtype=wp.float64), linked: wp.array(dtype=wp.float64),
        offset: int, status: wp.array(dtype=wp.int32)):
    cell = wp.tid()
    actual = -qz[offset + cell]
    value = linked[cell]
    if not wp.isfinite(value):
        wp.atomic_or(status, 0, 1)
    elif value * actual < wp.float64(0.0) or wp.abs(value) > wp.abs(actual):
        wp.atomic_or(status, 0, 2)
    if value != wp.float64(0.0):
        wp.atomic_or(status, 0, 4)
    if actual - value > wp.float64(0.0):
        wp.atomic_or(status, 0, 8)


@wp.kernel
def _remove_top_link(linked: wp.array(dtype=wp.float64), offset: int,
        qz: wp.array(dtype=wp.float64), absolute: wp.array(dtype=wp.float64)):
    cell = wp.tid()
    qz[offset + cell] = qz[offset + cell] + linked[cell]
    absolute[offset + cell] = absolute[offset + cell] - wp.abs(linked[cell])


def _zeros(geometry, count=None):
    return wp.zeros(geometry.size if count is None else count, dtype=wp.float64, device=geometry.device)


def _status(geometry):
    if not hasattr(geometry, "native_status"):
        geometry.native_status = wp.zeros(1, dtype=wp.int32, device=geometry.device)
    geometry.native_status.zero_()
    return geometry.native_status


def _zero_configuration(value):
    return not isinstance(value, wp.array) and np.asarray(value).ndim == 0 and float(value) == 0.0


def _native_field(values, geometry, name, reverse=False):
    shape = tuple(values.shape) if isinstance(values, wp.array) else np.asarray(values).shape
    accepted = ((), geometry.grid.shape, (geometry.size,))
    if geometry.grid.nz == 1:
        accepted += ((geometry.grid.ny, geometry.grid.nx),)
    if shape not in accepted:
        raise ValueError(f"{name} must be scalar or native cell-shaped data.")
    field = _field(values, geometry, geometry.size, name)
    if not reverse or (not isinstance(values, wp.array) and np.asarray(values).ndim == 0):
        return field
    result = wp.empty_like(field)
    grid = geometry.grid
    wp.launch(_reverse_field, dim=field.size,
        inputs=[field, grid.nx, grid.ny, grid.nz, 1, result], device=geometry.device)
    return result


def _validate_packet(packet, geometry, absolute, relative):
    workspace = getattr(geometry, "native_validation_workspace", None)
    geometry.native_validation_workspace = packet.prepare(geometry.grid,
        water_balance_atol=absolute, water_balance_rtol=relative,
        workspace=workspace, cache=False, build_coefficients=False)


def _dispersion(values, geometry, *, surface=False, reverse=False):
    grid = geometry.grid
    if not isinstance(values, wp.array):
        raw = np.asarray(values, dtype=np.float64)
        key = (surface, reverse, raw.shape, raw.tobytes())
        cache = getattr(geometry, "native_dispersion_cache", None)
        if cache is None:
            cache = {}
            geometry.native_dispersion_cache = cache
        if key not in cache:
            if surface:
                from .native_floodwarp import _native_surface_dispersion

                tensor = _native_surface_dispersion(raw, grid)
            else:
                tensor = _dispersion_tensor(raw, grid.shape)
            if reverse:
                tensor = tensor[::-1]
            configuration = np.array(tensor, copy=True)
            configuration.flags.writeable = False
            if len(cache) >= 8:
                cache.clear()
            cache[key] = (geometry.upload(tensor.reshape(grid.size, 3, 3)), configuration)
        device_tensor, configuration = cache[key]
        return device_tensor, key, configuration
    if values.dtype != wp.float64 or values.device != geometry.device:
        raise ValueError("Native resident dispersion must use FP64 on the water device.")
    shape = tuple(values.shape)
    if shape == (3,):
        kind, count = 3, 1
    elif shape == (3, 3):
        kind, count = 9, 1
    elif values.size == grid.size:
        kind, count = 1, grid.size
    elif values.size == grid.size * 3:
        kind, count = 3, grid.size
    elif values.size == grid.size * 9:
        kind, count = 9, grid.size
    else:
        raise ValueError("Native resident dispersion requires scalar, diagonal or tensor cell data.")
    result = _zeros(geometry, grid.size * 9)
    status = _status(geometry)
    wp.launch(_tensor_field, dim=result.size,
        inputs=[values.flatten(), kind, count, int(reverse), grid.nx, grid.ny, grid.nz,
            int(surface), result, status], device=geometry.device)
    if surface and int(status.numpy()[0]):
        raise ValueError("Native surface dispersion must contain horizontal components only.")
    return result.reshape((grid.size, 3, 3)), None, None


def floodwarp_device_interval(grid, receipt, *, dispersion=0.0, inflow_concentrations=None,
        dispersion_boundaries=None, injection_concentration=0.0, mass_loading_rate=0.0,
        linked_injection_volume=0.0, linked_extraction_volume=0.0,
        water_balance_atol=1.0e-12, water_balance_rtol=1.0e-10):
    if grid.nz != 1 or tuple(receipt.shape) != (grid.ny, grid.nx):
        raise ValueError("Native hydraulic and transport grid shapes differ.")
    geometry = device_geometry(grid, receipt.device)
    if not hasattr(geometry, "native_surface_area"):
        geometry.native_surface_area = geometry.upload((grid.dy[:, None] * grid.dx[None, :]).reshape(-1))
    start, end, injection, extraction = (_zeros(geometry) for _ in range(4))
    wp.launch(_surface_cells, dim=grid.size,
        inputs=[receipt.water_depth_start, receipt.water_depth_end, receipt.injection_depth,
            receipt.extraction_depth, geometry.native_surface_area, start, end, injection, extraction],
        device=geometry.device)
    loading = _native_field(mass_loading_rate, geometry, "mass_loading_rate")
    mass = _zeros(geometry)
    wp.launch(_scale, dim=grid.size, inputs=[loading, receipt.duration, mass], device=geometry.device)
    tensor, token, configuration = _dispersion(dispersion, geometry, surface=True)
    zero_faces = geometry.constant(0.0, 2 * grid.size)
    packet = DeviceFlowInterval(grid, receipt.start_time, receipt.end_time, geometry.device,
        start, end, receipt.qx_volume, receipt.qy_volume, zero_faces,
        dispersion=tensor, dispersion_token=token, dispersion_configuration=configuration,
        inflow_concentrations=inflow_concentrations, dispersion_boundaries=dispersion_boundaries,
        injection_volume=injection,
        injection_concentration=_native_field(injection_concentration, geometry, "injection_concentration"),
        extraction_volume=extraction, mass_loading=mass,
        absolute_face_volumes=(*receipt.absolute_face_volumes, zero_faces),
        label=f"FloodWarp {receipt.method} accepted step {receipt.step_index}")
    _validate_packet(packet, geometry, water_balance_atol, water_balance_rtol)
    changes = {}
    for name, requested in (("injection_volume", linked_injection_volume),
            ("extraction_volume", linked_extraction_volume)):
        if _zero_configuration(requested):
            continue
        if not isinstance(requested, wp.array) and np.asarray(requested).shape not in (
                (), grid.shape, (grid.ny, grid.nx)):
            raise ValueError(f"linked_{name} must be nonnegative scalar or cell-shaped m3.")
        linked = _native_field(requested, geometry, "linked_" + name)
        remaining = _zeros(geometry)
        status = _status(geometry)
        wp.launch(_reserve_source, dim=grid.size,
            inputs=[getattr(packet, name), linked, remaining, status], device=geometry.device)
        flags = int(status.numpy()[0])
        if flags & 1:
            raise ValueError(f"linked_{name} must be nonnegative scalar or cell-shaped m3.")
        if flags & 2:
            raise ValueError(f"A shared link cannot exceed the actual native {name}.")
        if flags & 4:
            changes[name] = remaining
    return replace(packet, **changes) if changes else packet


def richardswarp_device_interval(grid, receipt, *, dispersion=0.0, injection_concentration=0.0,
        evaporation_fraction=0.0, inflow_concentrations=None, dispersion_boundaries=None,
        linked_top_volume=0.0, water_balance_atol=1.0e-12, water_balance_rtol=1.0e-10):
    if tuple(receipt.shape) != grid.shape:
        raise ValueError("Native receipt and physical transport shapes differ.")
    if receipt.has_nonzero_contacts:
        raise ValueError("Nonzero native contacts require conservative shared-link transport")
    geometry = device_geometry(grid, receipt.device)
    fraction = _native_field(evaporation_fraction, geometry, "evaporation_fraction")
    status = _status(geometry)
    wp.launch(_fraction_bounds, dim=grid.size, inputs=[fraction, status], device=geometry.device)
    start, end, injection, extraction, evaporation = (_zeros(geometry) for _ in range(5))
    wp.launch(_richards_cells, dim=receipt.cell_ids.size,
        inputs=[receipt.cell_ids, grid.nx, grid.ny, grid.nz, receipt.theta_start, receipt.theta_end,
            geometry.cell_volume, receipt.source_injection_volume,
            receipt.source_extraction_volume, fraction, start, end, injection, extraction,
            evaporation, status], device=geometry.device)
    flags = int(status.numpy()[0])
    if flags & 1:
        raise ValueError("evaporation_fraction must lie in [0,1].")
    if flags & 2:
        raise ValueError("Retention theta must lie between zero and one.")
    sizes = (grid.nz * grid.ny * (grid.nx + 1), grid.nz * (grid.ny + 1) * grid.nx,
        (grid.nz + 1) * grid.ny * grid.nx)
    faces = tuple(_zeros(geometry, size) for size in sizes)
    absolute = tuple(_zeros(geometry, size) for size in sizes)
    if receipt.internal_owner.size:
        wp.launch(_richards_internal, dim=receipt.internal_owner.size,
            inputs=[receipt.cell_ids, receipt.internal_owner, receipt.internal_axis,
                grid.nx, grid.ny, grid.nz, receipt.internal_water_volume,
                receipt.internal_absolute_water_volume, *faces, *absolute], device=geometry.device)
    if receipt.boundary_owner.size:
        wp.launch(_richards_boundary, dim=receipt.boundary_owner.size,
            inputs=[receipt.cell_ids, receipt.boundary_owner, receipt.boundary_local,
                grid.nx, grid.ny, grid.nz, receipt.boundary_water_volume,
                receipt.boundary_absolute_water_volume, *faces, *absolute], device=geometry.device)
    supplied = dict(inflow_concentrations or {})
    validation_inflow = dict(supplied)
    linked = None
    has_link = False
    if not _zero_configuration(linked_top_volume):
        if not isinstance(linked_top_volume, wp.array) and np.asarray(linked_top_volume).shape not in ((), (grid.ny, grid.nx)):
            raise ValueError("linked_top_volume must be finite scalar or (ny,nx) signed m3.")
        linked = _field(linked_top_volume, geometry, grid.ny * grid.nx, "linked_top_volume")
        status = _status(geometry)
        wp.launch(_top_links, dim=linked.size,
            inputs=[faces[2], linked, grid.size, status], device=geometry.device)
        flags = int(status.numpy()[0])
        if flags & 1:
            raise ValueError("linked_top_volume must be finite scalar or (ny,nx) signed m3.")
        if flags & 2:
            raise ValueError("A shared top link must have the actual native direction and not exceed its volume.")
        has_link = bool(flags & 4)
        if has_link and "zmax" not in supplied:
            if flags & 8:
                raise ValueError("External top inflow remaining after shared links needs zmax concentration.")
            validation_inflow["zmax"] = 0.0
    tensor, token, configuration = _dispersion(dispersion, geometry, reverse=True)
    concentration = _native_field(injection_concentration, geometry, "injection_concentration", reverse=True)
    packet = DeviceFlowInterval(grid, receipt.start_time, receipt.end_time, geometry.device,
        start, end, *faces, dispersion=tensor, dispersion_token=token,
        dispersion_configuration=configuration,
        inflow_concentrations=validation_inflow, dispersion_boundaries=dispersion_boundaries,
        injection_volume=injection, injection_concentration=concentration,
        extraction_volume=extraction, evaporation_volume=evaporation,
        absolute_face_volumes=absolute, label=f"RichardsWarp {receipt.time_scheme} accepted water step")
    _validate_packet(packet, geometry, water_balance_atol, water_balance_rtol)
    if has_link:
        qz, az = wp.clone(faces[2]), wp.clone(absolute[2])
        wp.launch(_remove_top_link, dim=linked.size,
            inputs=[linked, grid.size, qz, az], device=geometry.device)
        packet = replace(packet, qz_volume=qz,
            absolute_face_volumes=(absolute[0], absolute[1], az), inflow_concentrations=supplied)
    return packet
