# SPDX-License-Identifier: AGPL-3.0-or-later
"""Persistent matrix-free Warp FGMRES for the transport equation.

The workspace ownership, flexible right-preconditioned Arnoldi iteration and
true-residual restart structure adapt DarcyWarp's ``solvers/fgmres.py`` at
9e7b6286a89c31ca140fb7ccb716d1df13c6ee71 (AGPL-3.0-or-later). Groundwater
physics is excluded. Full vectors retain the transport storage precision;
reductions and the small host Hessenberg problem use FP64.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..backend.warp_backend import require_warp
from ..backend.warp_vector import WarpVectorOps, _REDUCTION_CHUNK, reduction_width, store_partial

wp = require_warp()


@wp.kernel(enable_backward=False)
def _project_dot(
    work: wp.array(dtype=Any),
    direction: wp.array(dtype=Any),
    following: wp.array(dtype=Any),
    active: wp.array(dtype=wp.int32),
    column: wp.array(dtype=wp.float64),
    slot: int,
    squared_norm: bool,
    partials: wp.array(dtype=wp.float64),
):
    # The first two entries are the unmodified squared norm and first
    # projection coefficient. Later dots consume the preceding update.
    tid = wp.tid()
    width = reduction_width()
    begin = tid / width * _REDUCTION_CHUNK
    end = wp.min(begin + _REDUCTION_CHUNK, work.shape[0])
    alpha = work.dtype(0.0)
    if slot >= 2:
        alpha = work.dtype(-column[slot - 1])
    total = wp.float64(0.0)
    for i in range(begin + tid % width, end, width):
        value = work[i]
        if slot >= 2:
            value += alpha * direction[i]
            work[i] = value
        if active[i] != 0:
            other = value
            if not squared_norm:
                other = following[i]
            total += wp.float64(value) * wp.float64(other)
    store_partial(tid, total, partials)


@wp.kernel(enable_backward=False)
def _normalized_copy(
    source: wp.array(dtype=Any),
    inverse_norm: wp.float64,
    dest: wp.array(dtype=Any),
):
    i = wp.tid()
    dest[i] = dest.dtype(inverse_norm) * source[i]


for _dtype in (wp.float32, wp.float64):
    _array = wp.array(dtype=_dtype)
    wp.overload(_project_dot, {"work": _array, "direction": _array, "following": _array})
    wp.overload(_normalized_copy, {"source": _array, "dest": _array})


@dataclass(slots=True)
class WarpKrylovResult:
    """Outcome of a solve whose full solution remains in its workspace."""

    converged: bool
    iterations: int
    residual: float


class WarpFGMRESWorkspace:
    """Own reusable vectors for a fixed-size flexible GMRES solve.

    :param size: Number of flattened cells in the three-dimensional grid.
    :param dtype: Concentration storage dtype, FP32 or FP64.
    :param active: Persistent device array containing the active-cell mask.
    :param device: Warp execution device.
    :param restart: Maximum Arnoldi vectors per restart.
    """

    def __init__(
        self, *, size: int, dtype: Any, active: Any, device: Any, restart: int
    ) -> None:
        if int(restart) < 1:
            raise ValueError("restart must be positive.")
        self.size = int(size)
        self.dtype = np.dtype(dtype)
        self.device = wp.get_device(device)
        self.restart = int(restart)
        self.active = active
        self.vectors = WarpVectorOps(
            device=self.device,
            dtype=self.dtype,
            size=self.size,
            reduction_dtype=np.float64,
        )
        # Each vector is filled before use. Allocate only reached directions.
        self.basis = [self.vectors.empty()]
        self.preconditioned = []
        self._column = wp.empty(2 * self.restart + 2, dtype=wp.float64, device=self.device)
        self._entries = [self._column[i:i + 1] for i in range(self._column.size)]
        self.solution = self.vectors.zeros()
        self.residual = self.vectors.zeros()
        self.work = self.vectors.zeros()
        self.applied = self.vectors.zeros()

    def _norm(self, values: Any) -> float:
        self._project(values, values, values, 0)
        squared = self.vectors.scalar_to_host(self._entries[0])
        if not np.isfinite(squared) or squared < 0.0:
            return float("nan")
        return float(np.sqrt(squared))

    def _true_residual(
        self, rhs: Any, apply_operator: Callable[[Any, Any], None]
    ) -> float:
        apply_operator(self.solution, self.applied)
        self.vectors.linear_combination(rhs, 1.0, self.applied, -1.0, self.residual)
        return self._norm(self.residual)

    def _project(self, work: Any, direction: Any, following: Any, slot: int) -> None:
        # Preserve the fixed FP64 reduction tree of WarpVectorOps.dot.
        # The last block writes directly to the next device coefficient.
        count = self.vectors.partial_size
        entry = self._entries[slot]
        wp.launch(
            _project_dot, dim=count * self.vectors.partial_width, device=self.device,
            inputs=[work, direction, following, self.active, self._column, slot, following is work],
            outputs=[self.vectors.partials_a if count > 1 else entry],
        )
        self.vectors.reduce_partials(entry)

    def _orthogonalize(self, column, hessenberg):
        """Two ordered modified Gram-Schmidt passes, one small host read."""
        n = column + 1
        self._project(self.work, self.work, self.work, 0)
        self._project(self.work, self.work, self.basis[0], 1)
        for sweep in range(2):
            for row in range(n):
                following = self.basis[row + 1] if row < column else self.basis[0]
                if sweep == 1 and row == column:
                    # The last dot uses the updated work vector on both sides.
                    following = self.work
                self._project(self.work, self.basis[row], following, 2 + sweep * n + row)
        entries = self._column[:2 * n + 2].numpy()
        if not np.isfinite(entries).all() or entries[0] < 0.0 or entries[-1] < 0.0:
            return float("nan"), float("nan")
        hessenberg[:n, column] = entries[1:n + 1] + entries[n + 1:2 * n + 1]
        return float(np.sqrt(entries[0])), float(np.sqrt(entries[-1]))

    def _normalize(self, source, norm, destination):
        wp.launch(_normalized_copy, dim=self.size, device=self.device,
                  inputs=[source, wp.float64(1.0 / norm)], outputs=[destination])

    def solve(
        self,
        *,
        rhs: Any,
        initial: Any,
        apply_operator: Callable[[Any, Any], None],
        apply_preconditioner: Callable[[Any, Any], None],
        relative_tolerance: float,
        absolute_tolerance: float,
        maximum_iterations: int,
    ) -> WarpKrylovResult:
        """Solve with device vectors and an independently recomputed residual.

        Relative tolerance is measured against the initial true residual,
        matching the package's NumPy Krylov convention. Only reduction scalars
        and the restart-sized Hessenberg problem reach the host.

        :param rhs: Device right-hand side.
        :param initial: Device initial guess, copied without changing the input.
        :param apply_operator: Callback writing the linear action to its output.
        :param apply_preconditioner: Callback writing a right-preconditioned vector.
        :param relative_tolerance: Relative true-residual threshold.
        :param absolute_tolerance: Absolute true-residual threshold.
        :param maximum_iterations: Total permitted Arnoldi iterations.
        """
        if (
            not np.isfinite(relative_tolerance)
            or not np.isfinite(absolute_tolerance)
            or relative_tolerance < 0.0
            or absolute_tolerance < 0.0
            or int(maximum_iterations) < 0
        ):
            raise ValueError(
                "Linear tolerances must be finite/nonnegative and iterations nonnegative."
            )
        self.vectors.copy(initial, self.solution)
        beta = self._true_residual(rhs, apply_operator)
        tolerance = max(float(absolute_tolerance), float(relative_tolerance) * beta)
        if not np.isfinite(beta):
            return WarpKrylovResult(False, 0, beta)
        if beta <= tolerance:
            return WarpKrylovResult(True, 0, beta)
        iterations = 0
        maximum = int(maximum_iterations)
        machine_epsilon = float(np.finfo(self.dtype).eps)
        while iterations < maximum:
            self._normalize(self.residual, beta, self.basis[0])
            hessenberg = np.zeros((self.restart + 1, self.restart), dtype=np.float64)
            cosine = np.zeros(self.restart, dtype=np.float64)
            sine = np.zeros(self.restart, dtype=np.float64)
            transformed_rhs = np.zeros(self.restart + 1, dtype=np.float64)
            transformed_rhs[0] = beta
            used = 0
            arnoldi_breakdown = False
            for column in range(min(self.restart, maximum - iterations)):
                if column == len(self.preconditioned):
                    self.preconditioned.append(self.vectors.empty())
                apply_preconditioner(self.basis[column], self.preconditioned[column])
                apply_operator(self.preconditioned[column], self.work)
                original_norm, next_norm = self._orthogonalize(column, hessenberg)
                if not np.isfinite(original_norm) or not np.isfinite(next_norm):
                    return WarpKrylovResult(False, iterations, float("nan"))
                hessenberg[column + 1, column] = next_norm
                threshold = machine_epsilon * max(original_norm, np.finfo(float).tiny)
                arnoldi_breakdown = next_norm <= threshold
                if not arnoldi_breakdown:
                    if column + 1 == len(self.basis):
                        self.basis.append(self.vectors.empty())
                    self._normalize(self.work, next_norm, self.basis[column + 1])
                for row in range(column):
                    first = hessenberg[row, column]
                    second = hessenberg[row + 1, column]
                    hessenberg[row, column] = cosine[row] * first + sine[row] * second
                    hessenberg[row + 1, column] = (
                        -sine[row] * first + cosine[row] * second
                    )
                denominator = float(
                    np.hypot(hessenberg[column, column], hessenberg[column + 1, column])
                )
                if not np.isfinite(denominator) or denominator == 0.0:
                    arnoldi_breakdown = True
                    break
                cosine[column] = hessenberg[column, column] / denominator
                sine[column] = hessenberg[column + 1, column] / denominator
                hessenberg[column, column] = denominator
                hessenberg[column + 1, column] = 0.0
                transformed_rhs[column + 1] = -sine[column] * transformed_rhs[column]
                transformed_rhs[column] *= cosine[column]
                used = column + 1
                iterations += 1
                if abs(transformed_rhs[column + 1]) <= tolerance or arnoldi_breakdown:
                    break
            if used == 0:
                return WarpKrylovResult(False, iterations, beta)
            try:
                coefficients = np.linalg.solve(
                    hessenberg[:used, :used], transformed_rhs[:used]
                )
            except np.linalg.LinAlgError:
                return WarpKrylovResult(False, iterations, beta)
            for column in range(used):
                self.vectors.axpy(
                    self.preconditioned[column],
                    float(coefficients[column]),
                    self.solution,
                )
            beta = self._true_residual(rhs, apply_operator)
            if not np.isfinite(beta):
                return WarpKrylovResult(False, iterations, beta)
            if beta <= tolerance:
                return WarpKrylovResult(True, iterations, beta)
            if arnoldi_breakdown:
                return WarpKrylovResult(False, iterations, beta)
        return WarpKrylovResult(False, iterations, beta)
