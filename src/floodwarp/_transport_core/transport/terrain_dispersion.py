"""Conservative physical-tensor dispersion on native terrain face moments.

The water transfers already integrate the native physical faces. Only the
dispersive constitutive law needs these geometric moments: one shared face
normal, face centre and pair of physical cell centres. A cell-centred Jacobian
transformation followed by Cartesian tensor averaging does not preserve an
affine physical concentration on a varying DEM.

The normal resistance is harmonic. Its nonorthogonal correction uses a physical
gradient reconstructed from connected wet cells and prescribed boundary values.
This is affine-exact when those sample displacements span physical space. In a
rank-deficient isolated or thin component, only the resolved physical gradient
is retained; unobserved derivatives are not invented. Like the existing full
tensor Cartesian scheme, this centred correction is not universally monotone.
The unchanged transport acceptance and donor-budget checks still apply.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .model import TransportProblem


def _physical_gradient_stencils(
    problem: TransportProblem,
    centres: np.ndarray,
    face_centres: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return linear physical-gradient stencils without crossing dry/masked cells."""
    indices = np.full((problem.size, 7), -1, dtype=np.int32)
    weights = np.zeros((problem.size, 7, 3), dtype=np.float64)
    offsets = np.zeros((problem.size, 3), dtype=np.float64)
    wet = problem.active & (problem.water_volume > 0.0)
    for cell in np.flatnonzero(wet):
        displacements = []
        samples = []
        for side in range(6):
            neighbour = int(problem.neighbours[cell, side])
            if neighbour >= 0:
                if wet[neighbour]:
                    displacements.append(centres[neighbour] - centres[cell])
                    samples.append((neighbour, 0.0))
                continue
            face = int(problem.cell_faces[cell, side])
            exterior = problem.left[face] < 0 or problem.right[face] < 0
            prescribed = problem._dispersive_boundary[face]
            if exterior and np.isfinite(prescribed):
                displacements.append(face_centres[face] - centres[cell])
                samples.append((-1, float(prescribed)))
        if not samples:
            continue
        displacement = np.asarray(displacements, dtype=np.float64)
        lengths = np.linalg.norm(displacement, axis=1)
        if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
            raise ValueError("Terrain gradient samples need finite positive distances.")
        # Unit-length rows avoid weighting a tall/thin cell purely by its aspect
        # ratio. Each column then acts on a concentration difference divided by
        # that sample's distance. pinv preserves exactly the resolved subspace.
        directions = displacement / lengths[:, None]
        coefficients = np.linalg.pinv(
            directions, rcond=64.0 * np.finfo(np.float64).eps
        ) / lengths[None, :]
        indices[cell, 0] = cell
        slot = 1
        for sample, (neighbour, prescribed) in enumerate(samples):
            coefficient = coefficients[:, sample]
            weights[cell, 0] -= coefficient
            if neighbour >= 0:
                indices[cell, slot] = neighbour
                weights[cell, slot] = coefficient
                slot += 1
            else:
                offsets[cell] += coefficient * prescribed
    return indices, weights, offsets


def _add_gradient(
    row: dict[int, float],
    cell: int,
    factor: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    offsets: np.ndarray,
) -> float:
    """Add one gradient contraction to a face row and return its affine offset."""
    for slot in range(indices.shape[1]):
        index = int(indices[cell, slot])
        if index >= 0:
            value = float(np.dot(factor, weights[cell, slot]))
            row[index] = row.get(index, 0.0) + value
    return float(np.dot(factor, offsets[cell]))


def prepare_terrain_dispersion(
    problem: TransportProblem,
    conductivity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare shared physical face-flux CSR for ``K = theta * D``.

    The grid supplies native physical face moments in the same x/y/z order as
    ``TransportProblem``. Normals point in the positive logical direction, while
    ``conductivity`` is expressed in the physical Cartesian basis. Geometry is
    fixed; water content and therefore every conductivity coefficient are rebuilt
    for each transient stage by the existing problem-preparation path.

    For an internal face, let ``d = r_right - r_left``, ``n`` be its unit normal,
    ``delta`` the positive normal distances to its centre, and ``k = n.K.n``.
    The shared flux is ``T*(C_left-C_right) + (T*d-A*k_effective).gradient``.
    Here ``T=A/sum(delta/k)`` and ``k_effective`` is the resistance-weighted
    vector ``K.n``. This eliminates the common interface concentration while
    preserving a single normal flux across discontinuous conductivities.
    """
    if not np.any(conductivity):
        return (
            np.zeros(problem.n_faces + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.zeros(problem.n_faces, dtype=np.float64),
        )
    centres = np.asarray(problem.grid.physical_cell_centres(), dtype=np.float64)
    face_centres, area_vectors = problem.grid.physical_face_geometry()
    face_centres = np.asarray(face_centres, dtype=np.float64)
    area_vectors = np.asarray(area_vectors, dtype=np.float64)
    if (
        centres.shape != (problem.size, 3)
        or face_centres.shape != (problem.n_faces, 3)
        or area_vectors.shape != (problem.n_faces, 3)
    ):
        raise ValueError("Terrain cell and face moments have incompatible shapes.")
    if (
        not np.all(np.isfinite(centres[problem.active]))
        or not np.all(np.isfinite(face_centres[problem._open_face]))
        or not np.all(np.isfinite(area_vectors[problem._open_face]))
    ):
        raise ValueError("Active terrain cell and face moments must be finite.")
    areas = np.linalg.norm(area_vectors, axis=1)
    positive_components = area_vectors[np.arange(problem.n_faces), problem.axis]
    if (
        not np.all(np.isfinite(areas[problem._open_face]))
        or np.any(areas[problem._open_face] <= 0.0)
        or np.any(positive_components[problem._open_face] <= 0.0)
    ):
        raise ValueError(
            "Terrain face normals must be finite and point in the positive "
            "logical direction."
        )
    gradient_indices, gradient_weights, gradient_offsets = _physical_gradient_stencils(
        problem, centres, face_centres
    )
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    offsets = np.zeros(problem.n_faces, dtype=np.float64)
    for face in range(problem.n_faces):
        row: dict[int, float] = {}
        if not problem._open_face[face]:
            indptr.append(len(indices))
            continue
        left, right = int(problem.left[face]), int(problem.right[face])
        area = areas[face]
        normal = area_vectors[face] / area
        if left >= 0 and right >= 0:
            conormal_left = conductivity[left] @ normal
            conormal_right = conductivity[right] @ normal
            kl = float(np.dot(normal, conormal_left))
            kr = float(np.dot(normal, conormal_right))
            if kl <= 0.0 or kr <= 0.0:
                indptr.append(len(indices))
                continue
            dl = float(np.dot(normal, face_centres[face] - centres[left]))
            dr = float(np.dot(normal, centres[right] - face_centres[face]))
            if dl <= 0.0 or dr <= 0.0:
                raise ValueError(
                    "Terrain cell centres must straddle each physical face."
                )
            resistance_left = dl / kl
            resistance_right = dr / kr
            resistance = resistance_left + resistance_right
            conductance = area / resistance
            effective_conormal = (
                resistance_left * conormal_left + resistance_right * conormal_right
            ) / resistance
            correction = (
                conductance * (centres[right] - centres[left])
                - area * effective_conormal
            )
            row[left] = conductance
            row[right] = -conductance
            for cell, fraction in ((left, dr / (dl + dr)), (right, dl / (dl + dr))):
                offsets[face] += _add_gradient(
                    row,
                    cell,
                    fraction * correction,
                    gradient_indices,
                    gradient_weights,
                    gradient_offsets,
                )
        else:
            prescribed = problem._dispersive_boundary[face]
            if not np.isfinite(prescribed):
                indptr.append(len(indices))
                continue
            cell = left if left >= 0 else right
            orientation = 1.0 if left >= 0 else -1.0
            conormal = conductivity[cell] @ normal
            kn = float(np.dot(normal, conormal))
            if kn <= 0.0:
                indptr.append(len(indices))
                continue
            displacement = face_centres[face] - centres[cell]
            distance = orientation * float(np.dot(normal, displacement))
            if distance <= 0.0:
                raise ValueError(
                    "Terrain boundary faces must lie outside their cell centres."
                )
            conductance = area * kn / distance
            row[cell] = orientation * conductance
            offsets[face] = -orientation * conductance * prescribed
            correction = orientation * conductance * displacement - area * conormal
            offsets[face] += _add_gradient(
                row,
                cell,
                correction,
                gradient_indices,
                gradient_weights,
                gradient_offsets,
            )
        for index in sorted(row):
            if row[index] != 0.0:
                indices.append(index)
                data.append(row[index])
        indptr.append(len(indices))
    if len(indices) >= np.iinfo(np.int32).max:
        raise ValueError("Dispersive stencil exceeds the supported int32 index range.")
    coefficients = np.asarray(data, dtype=np.float64)
    if not np.all(np.isfinite(coefficients)) or not np.all(np.isfinite(offsets)):
        raise ValueError(
            "Dispersion coefficients overflow at the requested geometry and scale."
        )
    return (
        np.asarray(indptr, dtype=np.int32),
        np.asarray(indices, dtype=np.int32),
        coefficients,
        offsets,
    )
