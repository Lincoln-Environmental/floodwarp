"""Route a triangular storm down a 1% slope with a free eastern outlet."""

import numpy as np

from floodwarp.inputs import boundary_faces, terrain_from_array
from floodwarp.model import advance, create_model, diagnostics


def storm_model(*, peak_mm_h, device):
    x = np.arange(16) * 5.0
    terrain = terrain_from_array(
        elevation=np.tile(1.0 - 0.01 * x, (12, 1)), dx=5.0, dy=5.0,
        row_order="south_to_north", vertical_datum="local",
    )
    qx, qy = boundary_faces(terrain=terrain)
    qx[:, -1] = 2  # Free outflow on the eastern perimeter.
    times_s = [0, 300, 600, 900]
    rates_m_s = np.array([0, peak_mm_h, 0, 0]) / 3_600_000
    return create_model(
        terrain=terrain, manning_n=0.035, device=device,
        boundary_qx=qx, boundary_qy=qy, rainfall_series=(times_s, rates_m_s),
    )


if __name__ == "__main__":
    model = storm_model(peak_mm_h=72, device="cpu")
    print("time_s  rain_m3  outflow_m3  storage_m3  residual_m3")
    for target in (300, 600, 900):
        advance(model=model, end_time=target)
        row = diagnostics(model=model)
        print(f"{row['time_s']:6.0f}  {row['rain']:7.3f}  "
              f"{row['boundary_outflow']:10.3f}  {row['storage_m3']:10.3f}  "
              f"{row['residual_m3']:11.3g}")
