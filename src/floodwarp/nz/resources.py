"""Check the full grid and independent native-terrain preparation costs."""

import math
import os
from pathlib import Path

import warp as wp

from floodwarp.ui_runner import resolve_device


NATIVE_DIAGNOSTIC_BUFFER_M = 100.0
HOST_BUDGET_FRACTION = 0.8
NATIVE_BYTES_PER_PIXEL = 64
DIAGNOSTIC_BYTES_PER_CELL = 1024
PREPARATION_RESERVE_BYTES = 1024**3
PREPARATION_HEADROOM = 1.25


def available_host_memory():
    info = Path('/proc/meminfo')
    available = None
    if info.is_file():
        for line in info.read_text().splitlines():
            if line.startswith('MemAvailable:'):
                available = int(line.split()[1]) * 1024
                break
    if available is None and hasattr(os, 'sysconf'):
        try:
            available = int(os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE'))
        except OSError, ValueError:
            pass
    for limit_file, used_file in (
        ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current'),
        ('/sys/fs/cgroup/memory/memory.limit_in_bytes', '/sys/fs/cgroup/memory/memory.usage_in_bytes'),
    ):
        limit_path, used_path = Path(limit_file), Path(used_file)
        if limit_path.is_file() and used_path.is_file():
            limit = limit_path.read_text().strip()
            if limit != 'max':
                free = max(0, int(limit) - int(used_path.read_text()))
                available = free if available is None else min(available, free)
    return available


def preflight_grid(
    *,
    shape,
    active_cells,
    resolution_m,
    duration_s,
    device,
    allocation,
    solver_method,
    native_recovery_required,
):
    """Estimate the current solver's allocation with no timing extrapolation."""
    rows, cols = shape
    cells = rows * cols
    if min(shape) <= 0 or not 0 < active_cells <= cells:
        raise ValueError('Invalid NZ grid envelope or active count')
    host = available_host_memory()
    target = wp.get_device(ident=resolve_device(requested=device or 'auto'))
    host_budget = int(HOST_BUDGET_FRACTION * host) if host is not None else 7 * 1024**3
    device_budget = int(target.free_memory) if target.is_cuda else host_budget
    required = allocation['bytes_per_cell'] * cells + allocation['reserve_bytes']
    reasons = []
    if required > device_budget:
        reasons.append(
            'Current solver allocation estimate exceeds available memory; the full domain is retained'
        )
    result = dict(
        shape=list(shape),
        allocated_cells=cells,
        active_cells=active_cells,
        device_name=target.name,
        available_device_bytes=device_budget,
        available_host_bytes=host,
        estimated_vram_bytes=required,
        memory_basis=allocation['basis'],
        solver_method=solver_method,
        estimated_runtime=None,
        runtime_note='No matching runtime measurement',
        event_duration_s=duration_s,
        native_recovery_required=native_recovery_required,
    )
    if native_recovery_required:
        buffer_m = 2 * NATIVE_DIAGNOSTIC_BUFFER_M
        padding = 2 * math.ceil(NATIVE_DIAGNOSTIC_BUFFER_M / resolution_m)
        diagnostic_cells = (rows + padding) * (cols + padding)
        native_pixels = math.ceil(rows * resolution_m + buffer_m) * math.ceil(cols * resolution_m + buffer_m)
        diagnostic_budget = math.ceil(
            (diagnostic_cells * DIAGNOSTIC_BYTES_PER_CELL + PREPARATION_RESERVE_BYTES) * PREPARATION_HEADROOM
        )
        native_budget = math.ceil(
            (native_pixels * NATIVE_BYTES_PER_PIXEL + PREPARATION_RESERVE_BYTES) * PREPARATION_HEADROOM
        )
        result.update(
            hydraulic_diagnostic_budget_bytes=diagnostic_budget, native_preparation_budget_bytes=native_budget
        )
        if diagnostic_budget > device_budget:
            reasons.append('Hydraulic terrain preparation exceeds the available device memory budget')
        if host is not None and native_budget > host_budget:
            reasons.append(
                'Native 1 m preparation exceeds 80% of available host memory; the full domain is retained'
            )
    result.update(accepted=not reasons, rejection_reasons=reasons)
    return result
