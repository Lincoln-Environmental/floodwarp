"""Coloured finite-volume Jacobian and geometric V-cycle for pseudo-transient GMRES."""

import numpy as np
from scipy.sparse.linalg import splu


def host(values):
    return values.get() if hasattr(values, "get") else np.asarray(values)


def libraries(*, gpu):
    if gpu:
        import cupy as xp
        from cupyx.scipy import sparse
        from cupyx.scipy.sparse import linalg
    else:
        import numpy as xp
        from scipy import sparse
        from scipy.sparse import linalg
    return xp, sparse, linalg


class CellStencil:
    """A colour may perturb multiple cells only when their residual supports are disjoint."""

    def __init__(self, *, mask, radius, xp):
        self.ids = np.flatnonzero(mask).astype(np.int32)
        y, x = np.nonzero(mask)
        ny, nx = mask.shape
        compact = np.full(mask.shape, -1, dtype=np.int32)
        compact[mask] = np.arange(self.ids.size, dtype=np.int32)
        modulus = 1 + 2 * radius * (radius + 1)
        colors = (x + (2 * radius + 1) * y) % modulus
        self.groups = []
        for color in np.unique(colors):
            cols = np.flatnonzero(colors == color).astype(np.int32)
            rows, columns = [], []
            for dy in range(-radius, radius + 1):
                half = radius - abs(dy)
                for dx in range(-half, half + 1):
                    ry, rx = y[cols] + dy, x[cols] + dx
                    legal = (ry >= 0) & (rx >= 0) & (ry < ny) & (rx < nx)
                    row = compact[ry[legal], rx[legal]]
                    keep = row >= 0
                    rows.append(row[keep])
                    columns.append(cols[legal][keep])
            self.groups.append(
                tuple(xp.asarray(a) for a in (cols, np.concatenate(rows), np.concatenate(columns)))
            )
        self.coords = np.column_stack((y, x))
        self.gids = xp.asarray(self.ids)

    def assemble(self, *, op, base, rates, scale, sparse, film_rows=None, lag_traces=False):
        """Columns of W J W^-1 on the current wet/dry and compression branch."""
        xp = op.xp
        ids = self.gids
        dof = xp.arange(3, dtype=xp.int32)
        row_sets, col_sets, values = [], [], []
        film_values, film_ri, film_ci = [], [], []
        if film_rows is not None:
            film_index = xp.full(len(ids), -1, dtype=xp.int32)
            film_index[film_rows] = xp.arange(len(film_rows), dtype=xp.int32)
            film_base = op.film_force[ids].copy()
        h = base[ids, 0]
        dry = op.surface.dry_depth
        magnitude = xp.maximum(h, dry)
        relative = np.sqrt(np.finfo(float).eps)
        delta = relative * magnitude[:, None] * scale
        # Remain on the selected side of both reconstruction ramp endpoints.
        for bound in (dry, 2 * dry):
            cross = (h <= bound) & (h > 0.0) & (h + delta[:, 0] >= bound)
            delta[cross, 0] *= -1.0
        for cols, rows, columns in self.groups:
            if film_rows is not None:
                observed = film_index[rows] >= 0
                fr, fc = rows[observed], columns[observed]
            for component in range(3):
                op.state[ids[cols], component] = base[ids[cols], component] + delta[cols, component]
                op.evaluate(freeze="traces" if lag_traces else True)
                change = (op.residual[ids[rows]] - rates[ids[rows]]) / delta[columns, component, None]
                block = change * scale[columns, component, None] / scale[rows]
                row_sets.append((3 * rows[:, None] + dof).ravel())
                col_sets.append(xp.repeat(3 * columns + component, 3))
                values.append(block.ravel())
                if film_rows is not None:
                    derivative = (op.film_force[ids[fr]] - film_base[fr]) / delta[fc, component, None]
                    film_values.append((derivative * scale[fc, component, None] / scale[fr, 1, None]).ravel())
                    film_ri.append((2 * film_index[fr, None] + dof[:2]).ravel())
                    film_ci.append(xp.repeat(3 * fc + component, 2))
                op.state[ids[cols], component] = base[ids[cols], component]
        op.evaluate()
        size = 3 * len(self.ids)

        def matrix(terms, rows, cols, shape):
            coefficients = xp.concatenate(terms)
            nonzero = coefficients != 0.0
            return sparse.coo_matrix(
                (coefficients[nonzero], (xp.concatenate(rows)[nonzero], xp.concatenate(cols)[nonzero])),
                shape=shape,
            ).tocsr()

        hydraulic = matrix(values, row_sets, col_sets, (size, size))
        if film_rows is None:
            return hydraulic
        return hydraulic, matrix(film_values, film_ri, film_ci, (2 * len(film_rows), size))


def pseudo_shift(*, matrix, tau, sparse, xp):
    # Assemble the diagonal in COO, including scalar rows with no Jacobian
    # entry (an initially dry source). This uses the same CSR path on both devices.
    coo = matrix.tocoo()
    diag = xp.arange(matrix.shape[0], dtype=xp.int32)
    rows = xp.concatenate((coo.row, diag))
    cols = xp.concatenate((coo.col, diag))
    values = xp.concatenate((coo.data, xp.full(len(diag), 1.0 / tau)))
    return sparse.coo_matrix((values, (rows, cols)), shape=matrix.shape).tocsr()


class GeometricCycle:
    """Galerkin aggregation of 2x2 cells; wet hydraulic blocks relax together."""

    def __init__(self, *, matrix, coordinates, xp, sparse, linalg, coarse_size=90):
        self.levels = []
        self.xp = xp
        a = matrix
        coords = coordinates
        while a.shape[0] > coarse_size:
            parents, index = np.unique(coords // 2, axis=0, return_inverse=True)
            if len(parents) == len(coords):
                break
            n = a.shape[0]
            target = (3 * index[:, None] + np.arange(3)).astype(np.int32).ravel()
            prolong = sparse.coo_matrix(
                (xp.ones(n), (xp.arange(n, dtype=xp.int32), xp.asarray(target))), shape=(n, 3 * len(parents))
            ).tocsr()
            restrict = prolong.T.tocsr()
            coo = a.tocoo()
            diagonal = coo.row // 3 == coo.col // 3
            blocks = xp.zeros((n // 3, 3, 3))
            rows = coo.row[diagonal]
            blocks[rows // 3, rows % 3, coo.col[diagonal] % 3] = coo.data[diagonal]
            # SVD pseudoinverse is limited to the 3 x 3 smoother blocks.
            inverse = xp.linalg.pinv(blocks)
            self.levels.append((a, prolong, restrict, inverse))
            a = (restrict @ a @ prolong).tocsr()
            coords = parents
        coarse = a.get() if hasattr(a, "get") else a
        self.coarse = splu(coarse.tocsc())
        self.operator = linalg.LinearOperator(matrix.shape, matvec=self.apply, dtype=np.float64)

    def cycle(self, *, level, rhs):
        if level == len(self.levels):
            return self.xp.asarray(self.coarse.solve(host(rhs)))
        a, prolong, restrict, inverse = self.levels[level]

        def smooth(residual):
            return self.xp.einsum("ijk,ik->ij", inverse, residual.reshape(-1, 3)).ravel()

        x = (2.0 / 3.0) * smooth(rhs)
        x += prolong @ self.cycle(level=level + 1, rhs=restrict @ (rhs - a @ x))
        return x + (2.0 / 3.0) * smooth(rhs - a @ x)

    def apply(self, rhs):
        return self.cycle(level=0, rhs=rhs)


def gmres_step(
    *,
    matrix,
    rhs,
    coordinates,
    xp,
    sparse,
    linalg,
    forcing,
    iterations,
    constraints=None,
    film_rhs=None,
    tau=None,
):
    mg = GeometricCycle(matrix=matrix, coordinates=coordinates, xp=xp, sparse=sparse, linalg=linalg)
    preconditioner = mg.operator
    if constraints is not None:
        # Retain momentum projection on a film. The extra reaction equations
        # constrain the linearized step via Lagrange multipliers. The negative
        # dual shift is numerical only and vanishes in the Newton limit.
        n = len(rhs)
        dual_size = len(film_rhs)
        transpose = constraints.T.tocsr()
        dual_scale = 1.0 / tau + tau * xp.asarray(constraints.multiply(constraints).sum(axis=1)).ravel()
        primal = matrix

        def bordered_action(vector):
            return xp.concatenate(
                (primal @ vector[:n] + transpose @ vector[n:], constraints @ vector[:n] - vector[n:] / tau)
            )

        def bordered_precondition(vector):
            return xp.concatenate((mg.apply(vector[:n]), -vector[n:] / dual_scale))

        matrix = linalg.LinearOperator(
            (n + dual_size, n + dual_size), matvec=bordered_action, dtype=np.float64
        )
        preconditioner = linalg.LinearOperator(matrix.shape, matvec=bordered_precondition, dtype=np.float64)
        rhs = xp.concatenate((rhs, film_rhs))
    restart = min(24, len(rhs), iterations)
    options = dict(restart=restart, M=preconditioner)
    if xp is np:
        options.update(rtol=forcing, atol=0.0, maxiter=max(1, iterations // restart))
    else:
        options.update(rtol=forcing, atol=0.0, maxiter=iterations)
    step, info = linalg.gmres(matrix, rhs, **options)
    ratio = float(xp.linalg.norm(rhs - matrix @ step) / xp.linalg.norm(rhs))
    # A hydraulic jump can defeat block Jacobi on the finest patch. On a
    # genuinely small patch use the same pivoted coarse solver as the V-cycle.
    if (
        constraints is None
        and matrix.shape[0] <= 1024
        and (not np.isfinite(ratio) or ratio > max(0.5, 2 * forcing))
    ):
        coarse = matrix.get() if hasattr(matrix, "get") else matrix
        try:
            step = xp.asarray(splu(coarse.tocsc()).solve(host(rhs)))
            ratio = float(xp.linalg.norm(rhs - matrix @ step) / xp.linalg.norm(rhs))
            info = 0 if ratio <= forcing else info
        except RuntimeError:
            pass
    return step[: 3 * len(coordinates)], int(info), ratio, len(mg.levels) + 1
