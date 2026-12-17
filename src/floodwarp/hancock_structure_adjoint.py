"""Dynamic reverse reductions for Hancock links at shared endpoints.

A thread owns one endpoint. Reconstruct the binding prefix from the same
descending sill order as the forward budget. The second pass distributes
the cotangent to that prefix without retaining per-edge prefix arrays.
"""

import warp as wp

from .hancock_structures import budget_endpoints, update_endpoints


@wp.kernel(enable_backward=False)
def _budget_reverse(
    q: wp.array(dtype=wp.vec3d), bed: wp.array(dtype=wp.float64),
    cells: wp.array(dtype=int), offsets: wp.array(dtype=int), incident: wp.array(dtype=int),
    sill: wp.array(dtype=wp.float64), request: wp.array(dtype=wp.float64),
    head_room: wp.array(dtype=wp.float64), scale: wp.array(dtype=wp.vec2d), areas: wp.array(dtype=wp.float64),
    q_bar: wp.array(dtype=wp.vec3d), sill_bar: wp.array(dtype=wp.float64),
    request_bar: wp.array(dtype=wp.float64), room_bar: wp.array(dtype=wp.float64),
    scale_bar: wp.array(dtype=wp.vec2d),
):
    slot = wp.tid()
    cell = cells[slot]
    area = areas[slot]
    depth = q[cell][0]
    start, end = offsets[slot], offsets[slot+1]
    margin = wp.float64(1.)-wp.float64(2.e-15)
    donate = wp.float64(1.e100)
    receive = wp.float64(1.e100)
    donate_link = int(-1)
    receive_link = int(-1)
    factor = wp.float64(1.)
    prefix = int(-1)
    prefix_total = wp.float64(0.)
    total = wp.float64(0.)
    incoming = wp.float64(0.)
    # Match the tangent's tie convention for min(a, b), preferring b.
    for i in range(start, end):
        side = incident[i]
        link = wp.abs(side)-1
        signed = wp.float64(wp.sign(side))*request[link]
        if signed > wp.float64(0.):
            if head_room[link] <= donate:
                donate = head_room[link]
                donate_link = link
            total += signed
            available = wp.min(depth, wp.max(wp.float64(0.), bed[cell]+depth-sill[i]))*area
            if total >= available:
                candidate = margin*available/total
                if candidate <= factor:
                    factor = candidate
                    prefix = i
                    prefix_total = total
        elif signed < wp.float64(0.):
            if head_room[link] <= receive:
                receive = head_room[link]
                receive_link = link
            incoming -= signed

    donor_bar = wp.float64(0.)
    receiver_bar = wp.float64(0.)
    seed = scale_bar[slot]
    if total > donate and donate/total <= factor:
        # The final joint head limit uses all outgoing requests.
        wp.atomic_add(room_bar, donate_link, seed[0]/total)
        donor_bar = -seed[0]*scale[slot][0]/total
        prefix = end-1
    elif prefix >= 0:
        donor_bar = -seed[0]*factor/prefix_total
        available_bar = seed[0]*margin*area/prefix_total
        above = bed[cell]+depth-sill[prefix]
        if depth < wp.max(wp.float64(0.), above):
            q_bar[cell] += wp.vec3d(available_bar, wp.float64(0.), wp.float64(0.))
        elif above >= wp.float64(0.):
            q_bar[cell] += wp.vec3d(available_bar, wp.float64(0.), wp.float64(0.))
            sill_bar[prefix] -= available_bar
    if incoming > receive:
        wp.atomic_add(room_bar, receive_link, seed[1]/incoming)
        receiver_bar = -seed[1]*scale[slot][1]/incoming

    for i in range(start, end):
        side = incident[i]
        link = wp.abs(side)-1
        sign = wp.float64(wp.sign(side))
        signed = sign*request[link]
        if signed > wp.float64(0.) and i <= prefix:
            wp.atomic_add(request_bar, link, sign*donor_bar)
        elif signed < wp.float64(0.):
            wp.atomic_sub(request_bar, link, sign*receiver_bar)


@wp.kernel(enable_backward=False)
def _update_reverse(
    q: wp.array(dtype=wp.vec3d), cells: wp.array(dtype=int), offsets: wp.array(dtype=int),
    incident: wp.array(dtype=int), actual: wp.array(dtype=wp.float64),
    maximum: wp.array(dtype=wp.float64), old: wp.array(dtype=wp.float64),
    ctrl: wp.array(dtype=wp.float64), areas: wp.array(dtype=wp.float64), dry: wp.float64,
    q_bar: wp.array(dtype=wp.vec3d), actual_bar: wp.array(dtype=wp.float64),
):
    if ctrl[2] > ctrl[17] or ctrl[7] != wp.float64(0.):
        return
    slot = wp.tid()
    cell = cells[slot]
    area = areas[slot]
    start, end = offsets[slot], offsets[slot+1]
    state, seed = q[cell], q_bar[cell]
    incoming = wp.float64(0.)
    outgoing = wp.float64(0.)
    for i in range(start, end):
        side = incident[i]
        volume = wp.float64(wp.sign(side))*actual[wp.abs(side)-1]
        outgoing += wp.max(wp.float64(0.), volume)
        incoming -= wp.min(wp.float64(0.), volume)
    remaining = wp.max(wp.float64(0.), state[0]-outgoing/area)
    dx, dy = seed[1], seed[2]
    if remaining+incoming/area <= dry:
        dx, dy = wp.float64(0.), wp.float64(0.)
    depth_bar = wp.float64(0.)
    remaining_bar = seed[0]
    if outgoing > wp.float64(0.) and state[0] > wp.float64(0.):
        fraction = remaining/state[0]
        ratio_bar = dx*state[1]+dy*state[2]
        remaining_bar += ratio_bar/state[0]
        depth_bar = -fraction*ratio_bar/state[0]
        dx *= fraction
        dy *= fraction
    if state[0]-outgoing/area < wp.float64(0.):
        remaining_bar = wp.float64(0.)
    q_bar[cell] = wp.vec3d(depth_bar+remaining_bar, dx, dy)
    for i in range(start, end):
        side = incident[i]
        sign = wp.float64(wp.sign(side))
        link = wp.abs(side)-1
        volume = sign*actual[link]
        if volume >= wp.float64(0.):
            wp.atomic_sub(actual_bar, link, sign*remaining_bar/area)
        if volume <= wp.float64(0.):
            wp.atomic_sub(actual_bar, link, sign*seed[0]/area)


# Active argument positions in the public kernels. Other inputs include
# non-differentiable layout or maximum-depth diagnostics.
ENDPOINT_PULLBACKS = {
    budget_endpoints: (_budget_reverse, (0, 5, 6, 7, 8)),
    update_endpoints: (_update_reverse, (0, 4)),
}
