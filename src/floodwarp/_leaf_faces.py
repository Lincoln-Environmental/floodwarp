# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conservative DISV face operators on extruded, axis-aligned leaf grids.

The horizontal reconstruction specialises the MODFLOW 6.6.2 XT3D method
(USGS TM 6-A56, Xt3dAlgorithm.f90, abwts/abhats/qconds) to diagonal K.
With no tensor rotation the vertical gradient decouples. Only connections
with a tangential offset need the neighbouring horizontal gradients.
"""

import numpy as np
from scipy import sparse


def _incidence(left, right, size):
    n = left.size
    return sparse.csr_matrix(
        (np.tile([1.0, -1.0], n), np.column_stack((left, right)).ravel(), np.arange(0, 2 * n + 1, 2)),
        shape=(n, size),
    )


def _half_faces(cells, primary, incidence, directions, length, normal, distance, area_k, sign):
    """One-sided normal flux per unit primary drop and secondary drops."""
    c = sign * directions[primary]
    t = np.column_stack((-c[:, 1], c[:, 0]))
    neighbours = incidence[:, cells].T.tocsr()
    owner = np.repeat(np.arange(len(cells)), np.diff(neighbours.indptr))
    keep = neighbours.indices != primary[owner]
    owner, edge, orientation = owner[keep], neighbours.indices[keep], neighbours.data[keep]
    v = directions[edge] * orientation[:, None]
    along = np.einsum("ij,ij->i", v, c[owner])
    across = np.einsum("ij,ij->i", v, t[owner])
    # Infer the tangential component from other centre-to-centre drops.
    # Weight each sample by distance from the primary face intersection.
    delta = 0.5 * length[edge, None] * v - distance[owner, None] * c[owner]
    omega = np.abs(across) * np.linalg.norm(delta, axis=1)

    def total(values):
        return np.bincount(owner, weights=values, minlength=len(primary))

    beta = ((1 + 1e-10) * total(omega)[owner] - omega) * across
    denom = total(beta * across)[owner]
    beta = np.divide(beta, denom, out=np.zeros_like(beta), where=denom > 0)
    max_component = np.zeros(len(primary))
    np.maximum.at(max_component, owner, np.abs(across))
    beta *= np.minimum(1.0, max_component[owner] / 1.0e-10)
    rows = np.arange(len(primary))
    sigma_c = sign * area_k * c[rows, normal]
    sigma_t = sign * area_k * t[rows, normal]
    a = (sigma_c - sigma_t * total(beta * along)) / distance
    b = sigma_t[owner] * beta * orientation / length[edge]
    return a, (owner, edge, b), max_component


def _horizontal(grid, thickness, kx, ky, unit_stencil):
    layer = np.repeat(np.arange(len(thickness)), len(grid.left))
    face = np.tile(np.arange(len(grid.left)), len(thickness))
    west_or_south, east_or_north, axis = grid.left[face], grid.right[face], grid.axis[face]
    left, right = grid.n * layer + west_or_south, grid.n * layer + east_or_north
    kl = np.where(axis == 0, kx[layer, west_or_south], ky[layer, west_or_south])
    kr = np.where(axis == 0, kx[layer, east_or_north], ky[layer, east_or_north])
    dl, dr = grid.widths[west_or_south, axis] / 2, grid.widths[east_or_north, axis] / 2
    # GWF NEWTON uses a shared full thickness for the two half faces.
    area = 0.5 * grid.span[face] * (thickness[layer, west_or_south] + thickness[layer, east_or_north])
    diagonal = area / (dl / kl + dr / kr)
    fraction = dl / (dl + dr) if unit_stencil else None
    split = np.flatnonzero(grid.level[west_or_south] != grid.level[east_or_north])
    if not split.size:
        return (
            left,
            right,
            fraction,
            sparse.diags(diagonal, shape=(left.size, left.size), format="csr"),
        )

    conn = _incidence(left, right, thickness.size)
    # Keep centre displacements in local coordinates even for projected grids.
    if hasattr(grid, "_leaves"):
        data = np.asarray(grid._leaves)
        xy = (data[:, :2]+.5*data[:, 2:])*grid._unit
    else:
        xy = grid.centres
    vectors = xy[east_or_north]-xy[west_or_south]
    length = np.linalg.norm(vectors, axis=1)
    direction = vectors / length[:, None]
    scale = length[split] / (dl + dr)[split]
    args = (split, conn, direction, length, axis[split])
    a, (i, j, b), tangent_l = _half_faces(left[split], *args, scale * dl[split], (area * kl)[split], 1)
    c, (m, n, d), tangent_r = _half_faces(right[split], *args, scale * dr[split], (area * kr)[split], -1)
    # A cut-out may leave a fine corner with no independent tangential
    # sample or a singular primary coefficient. Fall back on that subface
    # only, with the physical half-cell resistances retained on both sides.
    plain_l, plain_r = (area*kl/dl)[split], (area*kr/dr)[split]
    weak = ((tangent_l < 1.e-10) | (tangent_r < 1.e-10)
            | (a <= 1.e-10*plain_l) | (c <= 1.e-10*plain_r))
    a[weak], c[weak] = plain_l[weak], plain_r[weak]
    b[weak[i]], d[weak[m]] = 0., 0.
    # Eliminate the common face head, enforcing continuity of the flux.
    diagonal[split] = a * c / (a + c)
    if unit_stencil:
        # With scalar coefficients each entire XT3D row scales by the
        # weighted harmonic mean. Both half-stencils scale with their own K.
        fraction[split] = c / (a + c)
    other = sparse.csr_matrix(
        (np.r_[b * (c / (a + c))[i], -d * (a / (a + c))[m]], (np.r_[split[i], split[m]], np.r_[j, n])),
        shape=(len(left), len(left)),
    )
    return left, right, fraction, (sparse.diags(diagonal) + other).tocsr()


def _terrain_weights(grid, surface, thickness, kz, weights, vertical):
    """Transform head drops and fluxes between vertical and terrain coordinates.

    Work entirely in face differences. The horizontal rows remove the vertical
    head gradient across offset centres. Through a constant-depth face the
    downward flux per plan area is -q_z + grad(surface) dot q_horizontal.
    """
    nz, n = thickness.shape
    nf = len(grid.left)
    nh, nv = nz*nf, len(vertical)
    u = np.arange(nv)
    v = u+n
    dz = thickness.ravel()
    kv = kz.ravel()
    # Recover dH/dz at cells from vertical head drops (one-sided at the
    # surface and bottom). The primary vertical connections are top-down.
    ends = np.r_[u, v]
    col = np.tile(u, 2)
    count = np.bincount(ends, minlength=nz*n)
    gradient = sparse.csr_matrix((2./((dz[u]+dz[v])[col]*count[ends]), (ends, col)),
                                 shape=(nz*n, nv))
    faces = np.arange(nh)
    l, r = grid.left, grid.right
    dl, dr = grid.widths[l, grid.axis], grid.widths[r, grid.axis]
    delta = surface[l]-surface[r]
    rows = np.tile(faces, 2)
    cols = np.r_[np.tile(l, nz), np.tile(r, nz)] + (rows//nf)*n
    values = np.r_[np.tile(delta*dr/(dl+dr), nz), np.tile(delta*dl/(dl+dr), nz)]
    shift = sparse.csr_matrix((values, (rows, cols)), shape=(nh, nz*n))
    horizontal = sparse.hstack((weights, -(weights @ shift @ gradient)), format="csr")

    # Use the same horizontal reconstruction for surface slopes and heads.
    one = np.ones((1, n))
    unit = _horizontal(grid, one, one, one, False)[-1]
    slope = -(unit @ delta)/grid.span
    cell = np.r_[l, r]
    face = np.tile(np.arange(nf), 2)
    key = 2*cell+grid.axis[face]
    span = np.bincount(key, grid.span[face])[key]
    local_slope = np.bincount(key, (grid.span*slope)[face])[key]/span
    gather = sparse.csr_matrix((local_slope/span, (cell, face)), shape=(n, nf))
    velocity = sparse.kron(sparse.diags(1./thickness[:, 0]), gather, format="csr")
    resistance = dz/kv
    f = resistance[u]/(resistance[u]+resistance[v])
    blend = sparse.csr_matrix((grid.areas[col % n]*np.r_[f, 1.-f], (col, ends)),
                              shape=(nv, nz*n))
    down = sparse.hstack((sparse.csr_matrix((nv, nh)), sparse.diags(vertical)), format="csr")
    return sparse.vstack((horizontal, down+blend @ velocity @ horizontal), format="csr")


class LeafFaces:
    """Saturated conductances on a stack of active local leaves."""

    def __init__(self, grid, thickness, kx, ky, kz, *, unit_stencil=False, surface=None):
        left, right, fraction, weights = _horizontal(grid, thickness, kx, ky, unit_stencil)
        u = np.arange(thickness.size-grid.n)
        v = u+grid.n
        dz, kv = thickness.ravel(), kz.ravel()
        c = 2.*grid.areas[u % grid.n]/(dz[u]/kv[u] + dz[v]/kv[v])
        if unit_stencil:
            self.fraction = np.r_[fraction, dz[u]/(dz[u]+dz[v])]
        self.left = np.r_[left, u]
        self.right = np.r_[right, v]
        if surface is not None and u.size and left.size and np.ptp(surface) > 0.:
            self.weights = _terrain_weights(grid, surface, thickness, kz, weights, c)
        else:
            self.weights = sparse.block_diag(
                (weights, sparse.diags(c, shape=(len(c), len(c)))), format="csr"
            )
        self.weights.sum_duplicates()
        self.weights.eliminate_zeros()
        if not np.isfinite(self.weights.data).all() or np.any(self.weights.diagonal() <= 0.):
            raise ValueError("Invalid face conductance. Check material and terrain geometry.")
