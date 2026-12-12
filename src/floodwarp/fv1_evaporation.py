"""Optional finite-supply surface evaporation, with a separate physical ledger."""
import warp as wp

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


@wp.func
def evaporated_state(state: wp.vec3d, remaining: wp.float64):
    fraction = wp.float64(0.)
    if state[0] > wp.float64(0.):
        fraction = remaining/state[0]
    return wp.vec3d(remaining, state[1]*fraction, state[2]*fraction)


@wp.kernel
def evaporate(q: wp.array(dtype=wp.vec3d), active: wp.array(dtype=wp.int32),
        demand: wp.array(dtype=wp.float64), accepted: wp.array(dtype=wp.float64),
        ctrl: wp.array(dtype=wp.float64)):
    cell = wp.tid()
    if active[cell] != 0 and ctrl[7] >= wp.float64(0.):
        state = q[cell]
        removed = wp.min(state[0], ctrl[2]*demand[cell])
        remaining = state[0]-removed
        q[cell] = evaporated_state(state, remaining)
        accepted[cell] += removed


@wp.kernel
def align_source_clock(ctrl: wp.array(dtype=wp.float64)):
    """Use the realized clock increment for both sources and hydraulics.

    :param ctrl: FV1 control after all CFL restrictions have been applied.
    """
    start = ctrl[0]
    limit = ctrl[2]
    endpoint = start+limit
    if endpoint-start > limit:
        # Nonnegative IEEE-754 times sort in unsigned-bit order. Step down
        # one representable endpoint whenever nearest rounding exceeds CFL.
        bits = wp.cast(endpoint, wp.uint64)
        endpoint = wp.cast(bits-wp.uint64(1), wp.float64)
    ctrl[2] = endpoint-start
