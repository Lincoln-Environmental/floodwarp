"""Optional finite-supply surface evaporation, with a separate physical ledger."""
import warp as wp

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


@wp.kernel
def evaporate(q: wp.array(dtype=wp.vec3d), active: wp.array(dtype=wp.int32),
        demand: wp.array(dtype=wp.float64), accepted: wp.array(dtype=wp.float64),
        ctrl: wp.array(dtype=wp.float64)):
    cell = wp.tid()
    if active[cell] != 0 and ctrl[7] >= wp.float64(0.):
        state = q[cell]
        removed = wp.min(state[0], ctrl[2]*demand[cell])
        remaining = state[0]-removed
        fraction = wp.float64(0.)
        if state[0] > wp.float64(0.):
            fraction = remaining/state[0]
        q[cell] = wp.vec3d(remaining, state[1]*fraction, state[2]*fraction)
        accepted[cell] += removed
