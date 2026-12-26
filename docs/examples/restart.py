"""Resume the sloping-grid example at the end of the rain."""

from pathlib import Path

from storm import storm_model

from floodwarp.model import advance, diagnostics, load_checkpoint, save_checkpoint

if __name__ == "__main__":
    path = Path("storm-600.npz")
    model = storm_model(peak_mm_h=72, device="cpu")
    advance(model=model, end_time=600)
    save_checkpoint(model=model, path=path)

    resumed = storm_model(peak_mm_h=72, device="cpu")
    load_checkpoint(model=resumed, path=path)
    advance(model=resumed, end_time=900)
    row = diagnostics(model=resumed)
    print(f"{row['time_s']:.0f} seconds, {row['storage_m3']:.3f} m³ stored")
