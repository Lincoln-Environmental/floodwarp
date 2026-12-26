"""Run the installed example inputs after calling python -m floodwarp.ui_example."""

from pathlib import Path

from floodwarp.ui_runner import RunConfig, create_run_directory, execute_run

if __name__ == "__main__":
    inputs = Path("floodwarp-example")
    parent = Path("outputs")
    parent.mkdir(parents=True, exist_ok=True)
    config = RunConfig(
        dem=str(inputs / "dem.tif"), vertical_datum="local",
        domain_mode="raster", domain=str(inputs / "domain.tif"),
        rainfall_csv=str(inputs / "rainfall.csv"), boundary="free",
        duration_s=120, interval_s=30, device="cpu", output_parent=str(parent),
    )
    output = create_run_directory(parent=parent)
    result = execute_run(config=config, output=output)
    print(f"Completed {result['actual_final_time_s']} seconds in {output.resolve()}")
