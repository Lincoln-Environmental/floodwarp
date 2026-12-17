"""FloodWarp surface hydraulics. Copyright Lincoln Agritech Ltd.
Developed by Patrick Durney.

SPDX-License-Identifier: AGPL-3.0-only
"""
from floodwarp.local_inertial_solver import LocalInertialSolver
from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.solver_factory import create_overland_solver
from floodwarp.experimental import ExperimentalSGSWarning

__version__ = "0.2.0.dev0"
__all__ = ["LocalInertialSolver", "FullSWESolver", "create_overland_solver", "ExperimentalSGSWarning"]

from .refinement import GridBuilder, RectilinearGrid
from .local_refinement import LocalGrid, as_local_grid
from .leaf_transport import DEFAULT_LOCAL_ADVECTION
from .local_fv1 import LocalFV1Solver

__all__ += ["GridBuilder", "RectilinearGrid", "LocalGrid", "as_local_grid", "LocalFV1Solver", "DEFAULT_LOCAL_ADVECTION"]

from .local_fv2 import LocalFV2Solver, LocalHancockSolver, LocalMUSCLEulerSolver, create_local_solver

__all__ += ["LocalFV2Solver", "LocalHancockSolver", "LocalMUSCLEulerSolver", "create_local_solver"]
