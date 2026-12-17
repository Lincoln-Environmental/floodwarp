"""Immutable FP64 axis tables shared by all surface kernels.

One record per column, then per row. The two ratios convert a neighbouring
difference to an increment over the local cell. Empty tables use scalar widths.
"""
import numpy as np
import warp as wp


def upload(dx, dy, nx, ny, device):
    if not np.ndim(dx) and not np.ndim(dy):
        return wp.empty(0, dtype=wp.vec3d, device=device)
    axes = []
    for width, count in ((dx, nx), (dy, ny)):
        w = np.broadcast_to(width, count)
        d = .5 * (w[:-1] + w[1:])
        axes.append(np.column_stack((w, w / np.r_[w[0], d], w / np.r_[d, w[-1]])))
    return wp.array(np.vstack(axes), dtype=wp.vec3d, device=device)


@wp.func
def cell_size(metrics: wp.array(dtype=wp.vec3d), k: int, nx: int, dx: wp.float64, dy: wp.float64):
    if metrics.shape[0] == 0:
        return wp.vec2d(dx, dy)
    return wp.vec2d(metrics[k % nx][0], metrics[nx + k / nx][0])


@wp.func
def increments(metrics: wp.array(dtype=wp.vec3d), k: int, nx: int, axis: int):
    if metrics.shape[0] == 0:
        return wp.vec2d(wp.float64(1.0))
    index = wp.where(axis == 0, k % nx, nx + k / nx)
    return wp.vec2d(metrics[index][1], metrics[index][2])


@wp.func
def face_span(metrics: wp.array(dtype=wp.vec3d), face: int, nx: int, axis: int, width: wp.float64):
    if metrics.shape[0] == 0:
        return width
    return metrics[wp.where(axis == 0, nx + face / (nx + 1), face % nx)][0]


@wp.func
def normal_spacing(metrics: wp.array(dtype=wp.vec3d), a: int, b: int, nx: int, axis: int, width: wp.float64):
    # Both adjacent cells must satisfy the CFL restriction.
    if metrics.shape[0] == 0:
        return width
    left = wp.max(a, 0)
    right = wp.max(b, 0)
    i = wp.where(axis == 0, left % nx, nx + left / nx)
    j = wp.where(axis == 0, right % nx, nx + right / nx)
    if a < 0:
        return metrics[j][0]
    if b < 0:
        return metrics[i][0]
    return wp.min(metrics[i][0], metrics[j][0])
