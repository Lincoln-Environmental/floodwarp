"""Command-line entry points for an installed FloodWarp package."""

import sys

import numpy as np

from floodwarp import __version__
from floodwarp.inputs import terrain_from_array
from floodwarp.model import advance, create_model, diagnostics

USAGE = """Usage: floodwarp {check|ui|--version}

  check      Verify the CPU solver against uniform rain in a closed basin.
  ui         Start the local interface at http://127.0.0.1:8765 (requires [ui]).
  --version  Print the installed version.
"""


def check_installation():
    """Check depth and volume after 100 seconds of rain on a flat, closed grid."""
    terrain = terrain_from_array(
        elevation=np.zeros((8, 10)), dx=5.0, dy=5.0,
        row_order="south_to_north", vertical_datum="local",
    )
    model = create_model(terrain=terrain, rainfall=36.0 / 3_600_000, device="cpu")
    advance(model=model, end_time=100.0)
    result = diagnostics(model=model)
    depth = model.solver.get_water_depth()
    if depth.shape != (8, 10) or not np.allclose(depth, 0.001, rtol=0, atol=1e-14):
        raise ValueError("Expected 1 mm of water in every cell")
    for field, expected in (("time_s", 100.0), ("rain", 2.0), ("storage_m3", 2.0), ("residual_m3", 0.0)):
        if not np.isclose(result[field], expected, rtol=0, atol=1e-12):
            raise ValueError(f"Expected {field} = {expected}, got {result[field]}")
    print(f"FloodWarp {__version__} CPU check passed. Depth 1 mm, storage 2 m³, "
          f"residual {result['residual_m3']:.3g} m³.")


def main(argv=None):
    """Run a command and return its process exit code."""
    args = sys.argv[1:] if argv is None else argv
    if not args or args in (["-h"], ["--help"]):
        print(USAGE, end="")
    elif args == ["--version"]:
        print(f"FloodWarp {__version__}")
    elif args == ["check"]:
        try:
            check_installation()
        except (ValueError, RuntimeError) as error:
            print(f"FloodWarp CPU check failed: {error}", file=sys.stderr)
            return 1
    elif args == ["ui"]:
        from floodwarp.ui import main as launch_ui

        launch_ui()
    else:
        print(USAGE, end="", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
