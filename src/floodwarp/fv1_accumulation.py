"""FP64 high and low parts for cell depths and integrated FV1 water fluxes."""
import warp as wp


DEPTH = wp.constant(0)
RAIN = wp.constant(1)
INFILTRATION = wp.constant(2)
EVAPORATION = wp.constant(3)
FACE_X = wp.constant(4)
INFLOW = wp.constant(6)
OUTFLOW = wp.constant(7)


@wp.func
def add_water(high: wp.float64, increment: wp.float64, remainder: wp.array2d(dtype=wp.float64),
              ledger: int, index: int):
    """Preserve the low part of an addition and fold it into the next accepted FP64 value."""
    summed = high+increment
    if remainder.shape[0] > 0:
        moved = summed-high
        low = (high-(summed-moved))+(increment-moved)
        carry = low+remainder[ledger,index]
        rounded = summed+carry
        moved = rounded-summed
        remainder[ledger,index] = (summed-(rounded-moved))+(carry-moved)
        summed = rounded
    return summed


@wp.func
def withdraw_depth(available: wp.float64, removed: wp.float64, cumulative: wp.float64,
                   remainder: wp.array2d(dtype=wp.float64), ledger: int, index: int):
    """Transfer the full represented storage, including its low part, on exact exhaustion."""
    total = add_water(cumulative, removed, remainder, ledger, index)
    remaining = available-removed
    if remainder.shape[0] > 0:
        if available == removed and removed > wp.float64(0.0):
            total = add_water(total, remainder[DEPTH,index], remainder, ledger, index)
            remainder[DEPTH,index] = wp.float64(0.0)
        else:
            remaining = add_water(available, -removed, remainder, DEPTH, index)
    return wp.vec2d(remaining, total)
