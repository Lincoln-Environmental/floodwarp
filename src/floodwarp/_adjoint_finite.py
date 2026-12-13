"""Validate native FP64 inputs, including unobserved and inactive entries."""
import warp as wp


@wp.kernel(enable_backward=False)
def _check(x: wp.array(dtype=wp.float64), invalid: wp.array(dtype=wp.int32)):
    if not wp.isfinite(x[wp.tid()]):
        wp.atomic_max(invalid, 0, 1)


def require_finite(array):
    """Scan on the device and transfer only one status word to the host."""
    if array.size:
        flat = array.view(wp.float64).flatten()
        invalid = wp.zeros(1, dtype=wp.int32, device=array.device)
        wp.launch(_check, dim=flat.size, inputs=[flat, invalid], device=array.device)
        if invalid.numpy()[0]:
            raise ValueError("Expected finite native FP64 values")
