"""Optional finite-supply surface evaporation, with a separate physical ledger."""
import warp as wp

from floodwarp.fv1_accumulation import EVAPORATION, withdraw_depth

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


@wp.func
def evaporated_state(state: wp.vec3d, remaining: wp.float64):
    fraction = wp.float64(0.)
    if state[0] > wp.float64(0.):
        fraction = remaining/state[0]
    return wp.vec3d(remaining, state[1]*fraction, state[2]*fraction)


@wp.kernel
def evaporate_with_remainder(q: wp.array(dtype=wp.vec3d), active: wp.array(dtype=wp.int32),
        demand: wp.array(dtype=wp.float64), accepted: wp.array(dtype=wp.float64),
        ctrl: wp.array(dtype=wp.float64), remainder: wp.array2d(dtype=wp.float64)):
    cell = wp.tid()
    if active[cell] != 0 and ctrl[7] >= wp.float64(0.):
        state = q[cell]
        removed = wp.min(state[0], ctrl[2]*demand[cell])
        withdrawal = withdraw_depth(state[0], removed, accepted[cell], remainder, EVAPORATION, cell)
        remaining = withdrawal[0]
        q[cell] = evaporated_state(state, remaining)
        accepted[cell] = withdrawal[1]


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
