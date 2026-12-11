"""Warp kernels for resident accepted-water validation and ADE coefficients."""

import warp as wp

Matrix63d = wp.types.matrix(shape=(6, 3), dtype=wp.float64)


@wp.struct
class FlowGeometry:
    active: wp.array(dtype=wp.int32)
    left: wp.array(dtype=wp.int32)
    right: wp.array(dtype=wp.int32)
    axis: wp.array(dtype=wp.int32)
    side: wp.array(dtype=wp.int32)
    open_face: wp.array(dtype=wp.int32)
    cell_faces: wp.array2d(dtype=wp.int32)
    neighbours: wp.array2d(dtype=wp.int32)
    centres: wp.array2d(dtype=wp.float64)
    cell_widths: wp.array2d(dtype=wp.float64)
    cell_volume: wp.array(dtype=wp.float64)
    face_area: wp.array(dtype=wp.float64)
    physical_centres: wp.array(dtype=wp.vec3d)
    face_centres: wp.array(dtype=wp.vec3d)
    normals: wp.array(dtype=wp.vec3d)
    areas: wp.array(dtype=wp.float64)
    sample_distances: wp.array2d(dtype=wp.float64)
    sample_directions: wp.array3d(dtype=wp.float64)
    boundary_gradient_indices: wp.array3d(dtype=wp.int32)
    boundary_gradient_weights: wp.array3d(dtype=wp.float64)
    dispersion_indptr: wp.array(dtype=wp.int32)
    dispersion_indices: wp.array(dtype=wp.int32)
    cell_indptr: wp.array(dtype=wp.int32)
    cell_indices: wp.array(dtype=wp.int32)
    terrain: int


@wp.struct
class FlowFields:
    water: wp.array(dtype=wp.float64)
    water_rate: wp.array(dtype=wp.float64)
    injection: wp.array(dtype=wp.float64)
    concentration: wp.array(dtype=wp.float64)
    extraction: wp.array(dtype=wp.float64)
    evaporation: wp.array(dtype=wp.float64)
    loading: wp.array(dtype=wp.float64)
    injection_mass: wp.array(dtype=wp.float64)
    source: wp.array(dtype=wp.float64)
    face_flow: wp.array(dtype=wp.float64)
    inflow: wp.array(dtype=wp.float64)
    boundary: wp.array(dtype=wp.float64)
    dispersion: wp.array3d(dtype=wp.float64)
    gradient: wp.array3d(dtype=wp.float64)
    gradient_offset: wp.array2d(dtype=wp.float64)
    coefficients: wp.array(dtype=wp.float64)
    offset: wp.array(dtype=wp.float64)
    diagonal: wp.array(dtype=wp.float64)
    explicit_rate: wp.array(dtype=wp.float64)


@wp.kernel
def affine_water(start: wp.array(dtype=wp.float64), end: wp.array(dtype=wp.float64),
        fraction: wp.float64, output: wp.array(dtype=wp.float64)):
    cell = wp.tid()
    value = start[cell]
    if fraction == wp.float64(1.0):
        value = end[cell]
    elif fraction != wp.float64(0.0):
        value = (wp.float64(1.0) - fraction) * start[cell] + fraction * end[cell]
    output[cell] = value


@wp.kernel
def scale_field(values: wp.array(dtype=wp.float64), factor: wp.float64,
        result: wp.array(dtype=wp.float64)):
    index = wp.tid()
    result[index] = values[index] * factor


@wp.kernel
def prepare_sources(start: wp.array(dtype=wp.float64), end: wp.array(dtype=wp.float64),
        injection: wp.array(dtype=wp.float64), extraction: wp.array(dtype=wp.float64),
        evaporation: wp.array(dtype=wp.float64), loading: wp.array(dtype=wp.float64),
        duration: wp.float64, fields: FlowFields):
    cell = wp.tid()
    fields.water_rate[cell] = (end[cell] - start[cell]) / duration
    fields.injection[cell] = injection[cell] / duration
    fields.extraction[cell] = extraction[cell] / duration
    fields.evaporation[cell] = evaporation[cell] / duration
    fields.loading[cell] = loading[cell] / duration
    injected = fields.injection[cell] * fields.concentration[cell]
    fields.injection_mass[cell] = injected
    fields.source[cell] = injected + fields.loading[cell]


@wp.kernel
def validate_cells(geometry: FlowGeometry, fields: FlowFields,
        start: wp.array(dtype=wp.float64), end: wp.array(dtype=wp.float64),
        atol: wp.float64, rtol: wp.float64, flags: wp.array(dtype=wp.int32),
        metrics: wp.array(dtype=wp.float64)):
    cell = wp.tid()
    source = fields.injection[cell]
    sink = fields.extraction[cell]
    loss = fields.evaporation[cell]
    loading = fields.loading[cell]
    concentration = fields.concentration[cell]
    valid = (wp.isfinite(start[cell]) and wp.isfinite(end[cell]) and wp.isfinite(source)
        and wp.isfinite(sink) and wp.isfinite(loss) and wp.isfinite(loading)
        and wp.isfinite(concentration) and start[cell] >= wp.float64(0.0)
        and end[cell] >= wp.float64(0.0) and source >= wp.float64(0.0)
        and sink >= wp.float64(0.0) and loss >= wp.float64(0.0)
        and loading >= wp.float64(0.0) and concentration >= wp.float64(0.0))
    if not valid:
        wp.atomic_or(flags, 0, 1)
    if geometry.active[cell] == 0:
        if start[cell] != wp.float64(0.0) or end[cell] != wp.float64(0.0) or source != wp.float64(0.0) or sink != wp.float64(0.0) or loss != wp.float64(0.0) or loading != wp.float64(0.0):
            wp.atomic_or(flags, 0, 2)
    else:
        divergence = wp.float64(0.0)
        throughput = wp.float64(0.0)
        for side in range(6):
            rate = fields.face_flow[geometry.cell_faces[cell, side]]
            orientation = wp.float64(-1.0)
            if side % 2 != 0:
                orientation = wp.float64(1.0)
            divergence += orientation * rate
            throughput += wp.abs(rate)
        defect = fields.water_rate[cell] + divergence - source + sink + loss
        scale = wp.abs(fields.water_rate[cell]) + throughput + source + sink + loss
        if not wp.isfinite(defect) or not wp.isfinite(scale) or wp.abs(defect) > atol + rtol * scale:
            wp.atomic_or(flags, 0, 4)
        if start[cell] == wp.float64(0.0) and end[cell] == wp.float64(0.0) and throughput + source + sink + loss > wp.float64(0.0):
            wp.atomic_or(flags, 0, 8)
        wp.atomic_max(metrics, 0, wp.abs(defect))
        wp.atomic_max(metrics, 1, concentration)
    tensor = wp.mat33d(0.0)
    scale_d = wp.float64(0.0)
    asymmetry = wp.float64(0.0)
    for row in range(3):
        for column in range(3):
            value = fields.dispersion[cell, row, column]
            if not wp.isfinite(value):
                wp.atomic_or(flags, 0, 16)
            scale_d = wp.max(scale_d, wp.abs(value))
            asymmetry = wp.max(asymmetry, wp.abs(value - fields.dispersion[cell, column, row]))
            tensor[row, column] = wp.float64(0.5) * (value + fields.dispersion[cell, column, row])
    if scale_d > wp.float64(0.0):
        if asymmetry > wp.float64(1.4210854715202004e-14) * scale_d:
            wp.atomic_or(flags, 0, 16)
        eigenvectors, eigenvalues = wp.eig3(tensor / scale_d)
        if wp.min(eigenvalues[0], wp.min(eigenvalues[1], eigenvalues[2])) < wp.float64(-5.684341886080802e-14):
            wp.atomic_or(flags, 0, 16)


@wp.kernel
def validate_faces(geometry: FlowGeometry, fields: FlowFields,
        absolute: wp.array(dtype=wp.float64), duration: wp.float64,
        atol: wp.float64, rtol: wp.float64, flags: wp.array(dtype=wp.int32),
        metrics: wp.array(dtype=wp.float64)):
    face = wp.tid()
    rate = fields.face_flow[face]
    if not wp.isfinite(rate):
        wp.atomic_or(flags, 0, 32)
    if geometry.open_face[face] == 0 and rate != wp.float64(0.0):
        wp.atomic_or(flags, 0, 64)
    if absolute.shape[0] > 0:
        net = wp.abs(rate) * duration
        gross = absolute[face]
        tolerance = atol * duration + rtol * wp.max(gross, net)
        if not wp.isfinite(gross) or gross < wp.float64(0.0) or wp.abs(gross - net) > tolerance:
            wp.atomic_or(flags, 0, 128)
    side = geometry.side[face]
    if side >= 0 and geometry.open_face[face] != 0:
        incoming = (side % 2 == 0 and rate > wp.float64(0.0)) or (side % 2 != 0 and rate < wp.float64(0.0))
        value = fields.inflow[face]
        if incoming and not wp.isfinite(value):
            wp.atomic_or(flags, 0, 256)
        if wp.isfinite(value):
            if value < wp.float64(0.0):
                wp.atomic_or(flags, 0, 256)
            wp.atomic_max(metrics, 1, value)
    if not wp.isfinite(fields.inflow[face]):
        fields.inflow[face] = wp.float64(0.0)


@wp.kernel
def scatter_boundary(indices: wp.array(dtype=wp.int32), values: wp.array(dtype=wp.float64),
        output: wp.array(dtype=wp.float64), flags: wp.array(dtype=wp.int32)):
    index = wp.tid()
    value = values[index]
    if not wp.isfinite(value) or value < wp.float64(0.0):
        wp.atomic_or(flags, 0, 1)
    output[indices[index]] = value


@wp.func
def is_sample(geometry: FlowGeometry, fields: FlowFields, cell: int, side: int):
    neighbour = geometry.neighbours[cell, side]
    if neighbour >= 0:
        return fields.water[neighbour] > wp.float64(0.0)
    face = geometry.cell_faces[cell, side]
    exterior = geometry.left[face] < 0 or geometry.right[face] < 0
    return exterior and wp.isfinite(fields.boundary[face])


@wp.kernel
def prepare_gradients(geometry: FlowGeometry, fields: FlowFields):
    cell = wp.tid()
    for slot in range(7):
        for axis in range(3):
            fields.gradient[cell, slot, axis] = wp.float64(0.0)
    for axis in range(3):
        fields.gradient_offset[cell, axis] = wp.float64(0.0)
    if geometry.active[cell] == 0 or fields.water[cell] <= wp.float64(0.0):
        return
    if geometry.terrain != 0:
        samples = Matrix63d(0.0)
        for side in range(6):
            if is_sample(geometry, fields, cell, side):
                for axis in range(3):
                    samples[side, axis] = geometry.sample_directions[cell, side, axis]
        # One-sided Jacobi on the actual 6x3 unit-direction matrix retains the
        # reference pinv singular-value cutoff without squaring its condition.
        vectors = wp.mat33d(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        for sweep in range(24):
            changed = int(0)
            for pair in range(3):
                p, q = int(0), int(1)
                if pair == 1:
                    p, q = 0, 2
                elif pair == 2:
                    p, q = 1, 2
                alpha, beta, gamma = wp.float64(0.0), wp.float64(0.0), wp.float64(0.0)
                for side in range(6):
                    alpha += samples[side, p] * samples[side, p]
                    beta += samples[side, q] * samples[side, q]
                    gamma += samples[side, p] * samples[side, q]
                if wp.abs(gamma) > wp.float64(2.220446049250313e-16) * wp.sqrt(alpha * beta):
                    tau = (beta - alpha) / (wp.float64(2.0) * gamma)
                    direction = wp.float64(1.0)
                    if tau < wp.float64(0.0):
                        direction = wp.float64(-1.0)
                    tangent = direction / (wp.abs(tau) + wp.sqrt(wp.float64(1.0) + tau * tau))
                    cosine = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + tangent * tangent)
                    sine = cosine * tangent
                    for side in range(6):
                        a, b = samples[side, p], samples[side, q]
                        samples[side, p] = cosine * a - sine * b
                        samples[side, q] = sine * a + cosine * b
                    for row in range(3):
                        a, b = vectors[row, p], vectors[row, q]
                        vectors[row, p] = cosine * a - sine * b
                        vectors[row, q] = sine * a + cosine * b
                    changed = 1
            if changed == 0:
                break
        values = wp.vec3d(0.0)
        for axis in range(3):
            for side in range(6):
                values[axis] += samples[side, axis] * samples[side, axis]
        maximum = wp.max(values[0], wp.max(values[1], values[2]))
        for side in range(6):
            if is_sample(geometry, fields, cell, side):
                coefficient = wp.vec3d(0.0)
                for column in range(3):
                    if values[column] > wp.float64(2.0194839173657902e-28) * maximum:
                        factor = samples[side, column] / values[column] / geometry.sample_distances[cell, side]
                        for axis in range(3):
                            coefficient[axis] += vectors[axis, column] * factor
                neighbour = geometry.neighbours[cell, side]
                for axis in range(3):
                    fields.gradient[cell, 0, axis] -= coefficient[axis]
                    if neighbour >= 0:
                        fields.gradient[cell, side + 1, axis] = coefficient[axis]
                    else:
                        fields.gradient_offset[cell, axis] += coefficient[axis] * fields.boundary[geometry.cell_faces[cell, side]]
    else:
        for axis in range(3):
            lower = is_sample(geometry, fields, cell, 2 * axis)
            upper = is_sample(geometry, fields, cell, 2 * axis + 1)
            dl = geometry.cell_widths[cell, axis] * wp.float64(0.5)
            dr = dl
            neighbour_l = geometry.neighbours[cell, 2 * axis]
            neighbour_r = geometry.neighbours[cell, 2 * axis + 1]
            if neighbour_l >= 0:
                dl = wp.abs(geometry.centres[neighbour_l, axis] - geometry.centres[cell, axis])
            if neighbour_r >= 0:
                dr = wp.abs(geometry.centres[neighbour_r, axis] - geometry.centres[cell, axis])
            wl, wc, wr = wp.float64(0.0), wp.float64(0.0), wp.float64(0.0)
            if lower and upper:
                wl = -dr / (dl * (dl + dr))
                wc = (dr - dl) / (dl * dr)
                wr = dl / (dr * (dl + dr))
            elif lower:
                wl, wc = -wp.float64(1.0) / dl, wp.float64(1.0) / dl
            elif upper:
                wc, wr = -wp.float64(1.0) / dr, wp.float64(1.0) / dr
            fields.gradient[cell, 0, axis] = wc
            for orientation in range(2):
                side = 2 * axis + orientation
                weight = wl
                if orientation != 0:
                    weight = wr
                if weight != wp.float64(0.0):
                    neighbour = geometry.neighbours[cell, side]
                    if neighbour >= 0:
                        fields.gradient[cell, side + 1, axis] = weight
                    else:
                        fields.gradient_offset[cell, axis] += weight * fields.boundary[geometry.cell_faces[cell, side]]


@wp.func
def conductivity(geometry: FlowGeometry, fields: FlowFields, cell: int):
    result = wp.mat33d(0.0)
    theta = fields.water[cell] / geometry.cell_volume[cell]
    for row in range(3):
        for column in range(3):
            result[row, column] = theta * wp.float64(0.5) * (fields.dispersion[cell, row, column] + fields.dispersion[cell, column, row])
    return result


@wp.func
def gradient_value(geometry: FlowGeometry, fields: FlowFields, cell: int, index: int,
        factor: wp.vec3d):
    result = wp.float64(0.0)
    for slot in range(7):
        neighbour = cell
        if slot > 0:
            neighbour = geometry.neighbours[cell, slot - 1]
        if neighbour == index:
            for axis in range(3):
                result += factor[axis] * fields.gradient[cell, slot, axis]
    return result


@wp.func
def gradient_affine(fields: FlowFields, cell: int, factor: wp.vec3d):
    return factor[0] * fields.gradient_offset[cell, 0] + factor[1] * fields.gradient_offset[cell, 1] + factor[2] * fields.gradient_offset[cell, 2]


@wp.kernel
def prepare_face_coefficients(geometry: FlowGeometry, fields: FlowFields,
        invalid: wp.array(dtype=wp.int32)):
    face = wp.tid()
    first, stop = geometry.dispersion_indptr[face], geometry.dispersion_indptr[face + 1]
    for entry in range(first, stop):
        fields.coefficients[entry] = wp.float64(0.0)
    fields.offset[face] = wp.float64(0.0)
    if geometry.open_face[face] == 0:
        return
    left, right, axis = geometry.left[face], geometry.right[face], geometry.axis[face]
    normal = geometry.normals[face]
    area = geometry.areas[face]
    conductance = wp.float64(0.0)
    correction_l, correction_r = wp.vec3d(0.0), wp.vec3d(0.0)
    offset = wp.float64(0.0)
    orientation = wp.float64(1.0)
    if left >= 0 and right >= 0:
        tensor_l, tensor_r = conductivity(geometry, fields, left), conductivity(geometry, fields, right)
        conormal_l, conormal_r = tensor_l * normal, tensor_r * normal
        kl, kr = wp.dot(normal, conormal_l), wp.dot(normal, conormal_r)
        if kl <= wp.float64(0.0) or kr <= wp.float64(0.0):
            return
        dl = wp.dot(normal, geometry.face_centres[face] - geometry.physical_centres[left])
        dr = wp.dot(normal, geometry.physical_centres[right] - geometry.face_centres[face])
        if dl <= wp.float64(0.0) or dr <= wp.float64(0.0):
            wp.atomic_or(invalid, 0, 1)
            return
        resistance_l, resistance_r = dl / kl, dr / kr
        resistance = resistance_l + resistance_r
        conductance = area / resistance
        if geometry.terrain != 0:
            effective = (resistance_l * conormal_l + resistance_r * conormal_r) / resistance
            correction = conductance * (geometry.physical_centres[right] - geometry.physical_centres[left]) - area * effective
            correction_l = (dr / (dl + dr)) * correction
            correction_r = (dl / (dl + dr)) * correction
        else:
            for transverse in range(3):
                if transverse != axis:
                    cross = (dl * tensor_l[axis, transverse] / kl + dr * tensor_r[axis, transverse] / kr) / resistance
                    correction_l[transverse] = -area * cross * dr / (dl + dr)
                    correction_r[transverse] = -area * cross * dl / (dl + dr)
        offset = gradient_affine(fields, left, correction_l) + gradient_affine(fields, right, correction_r)
    else:
        prescribed = fields.boundary[face]
        if not wp.isfinite(prescribed):
            return
        cell = left
        if cell < 0:
            cell = right
            orientation = wp.float64(-1.0)
        tensor = conductivity(geometry, fields, cell)
        conormal = tensor * normal
        kn = wp.dot(normal, conormal)
        if geometry.terrain != 0 and kn <= wp.float64(0.0):
            return
        displacement = geometry.face_centres[face] - geometry.physical_centres[cell]
        distance = orientation * wp.dot(normal, displacement)
        if distance <= wp.float64(0.0):
            wp.atomic_or(invalid, 0, 1)
            return
        conductance = area * kn / distance
        offset = -orientation * conductance * prescribed
        if geometry.terrain != 0:
            correction_l = orientation * conductance * displacement - area * conormal
            offset += gradient_affine(fields, cell, correction_l)
        else:
            for transverse in range(3):
                if transverse != axis:
                    derivative = wp.float64(0.0)
                    for slot in range(3):
                        sample = geometry.boundary_gradient_indices[face, transverse, slot]
                        if sample >= 0:
                            derivative += geometry.boundary_gradient_weights[face, transverse, slot] * fields.boundary[sample]
                    offset -= area * tensor[axis, transverse] * derivative
    for entry in range(first, stop):
        index = geometry.dispersion_indices[entry]
        value = wp.float64(0.0)
        if left >= 0 and right >= 0:
            if index == left:
                value = conductance
            elif index == right:
                value = -conductance
            value += gradient_value(geometry, fields, left, index, correction_l)
            value += gradient_value(geometry, fields, right, index, correction_r)
        else:
            cell = wp.max(left, right)
            if index == cell:
                value = orientation * conductance
            if geometry.terrain != 0:
                value += gradient_value(geometry, fields, cell, index, correction_l)
        fields.coefficients[entry] = value
        if not wp.isfinite(value):
            wp.atomic_or(invalid, 0, 2)
    fields.offset[face] = offset
    if not wp.isfinite(offset):
        wp.atomic_or(invalid, 0, 2)


@wp.kernel
def prepare_diagonal_rate(geometry: FlowGeometry, fields: FlowFields,
        flags: wp.array(dtype=wp.int32), metrics: wp.array(dtype=wp.float64)):
    cell = wp.tid()
    diagonal, rate = wp.float64(0.0), wp.float64(0.0)
    if geometry.active[cell] != 0:
        outward = fields.extraction[cell]
        for side in range(6):
            sign = wp.float64(-1.0)
            if side % 2 != 0:
                sign = wp.float64(1.0)
            outward += wp.max(sign * fields.face_flow[geometry.cell_faces[cell, side]], wp.float64(0.0))
        diagonal = outward
        demand = outward
        for slot in range(geometry.cell_indptr[cell], geometry.cell_indptr[cell + 1]):
            index = geometry.cell_indices[slot]
            value = wp.float64(0.0)
            for side in range(6):
                sign = wp.float64(-1.0)
                if side % 2 != 0:
                    sign = wp.float64(1.0)
                face = geometry.cell_faces[cell, side]
                for entry in range(geometry.dispersion_indptr[face], geometry.dispersion_indptr[face + 1]):
                    if geometry.dispersion_indices[entry] == index:
                        value += sign * fields.coefficients[entry]
            demand += wp.abs(value)
            if index == cell:
                diagonal += value
        if fields.water[cell] > wp.float64(0.0):
            rate = demand / fields.water[cell]
        elif demand > wp.float64(0.0):
            rate = wp.float64(wp.inf)
        if not wp.isfinite(diagonal) or (fields.water[cell] > wp.float64(0.0) and not wp.isfinite(rate)):
            wp.atomic_or(flags, 0, 4)
    fields.diagonal[cell] = diagonal
    fields.explicit_rate[cell] = rate
    wp.atomic_max(metrics, 0, rate)
    wp.atomic_max(metrics, 1, fields.water[cell])


@wp.kernel
def compare_water(first: wp.array(dtype=wp.float64), second: wp.array(dtype=wp.float64),
        active: wp.array(dtype=wp.int32), flags: wp.array(dtype=wp.int32)):
    cell = wp.tid()
    if first[cell] != second[cell]:
        wp.atomic_or(flags, 0, 1)
    if active[cell] != 0 and ((first[cell] == wp.float64(0.0)) != (second[cell] == wp.float64(0.0))):
        wp.atomic_or(flags, 0, 2)


@wp.kernel
def retained_rows(active: wp.array(dtype=wp.int32), water: wp.array(dtype=wp.float64),
        diagonal: wp.array(dtype=wp.float64), retained: wp.array(dtype=wp.int32)):
    cell = wp.tid()
    retained[cell] = int(active[cell] != 0 and water[cell] == wp.float64(0.0) and diagonal[cell] == wp.float64(0.0))
