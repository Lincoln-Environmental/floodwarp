"""Public selection of the standalone hydraulic methods."""
from floodwarp.full_swe_solver import FullSWESolver
from floodwarp.local_inertial_solver import LocalInertialSolver
from floodwarp.solver_defaults import (
    DEFAULT_FULL_SWE_FLUX,
    DEFAULT_FV1_BED_RECONSTRUCTION,
    DEFAULT_HANCOCK_MANNING_PRECISION,
    DEFAULT_SOLVER_METHOD,
    FV1_ENDPOINT_FLUXES,
    canonical_solver_method,
)


def create_overland_solver(*, solver_method=DEFAULT_SOLVER_METHOD, grid=None,
                           ny=None, nx=None, dx=None, dy=None,
                           bed_elevation=0., manning_n=.03, active_mask=None, device="cpu",
                           validation_profile=None, explicit_minimum_dt=None,
                           explicit_maximum_dt=60., adaptive_dt_growth_factor=1.5,
                           hydraulic_geometry_mode="coarse", subgrid_bed_elevation=None,
                           subgrid_resolution_m=None, structures=(), **options):
    """Use grid for local meshes or the four raster dimensions for structured solvers.

    The default adaptive Hancock method is explicit. Pass implicit_gravity=True
    for experimental semi-implicit full-SWE steps. On local grids a boolean
    pressure_mask selects solver rows and subcycle_mask selects a region
    for shorter water steps. Set subcycle_predictor="face" to cap proposals
    using the last accepted face bound. With auto_switch=True a small active region
    uses compact explicit steps until the wet footprint expands.
    See LocalHancockSolver.

    On uniform square rasters the Warp pressure step requires dense execution.
    Vulkan also accepts tiles, with automatic selection for narrow wet columns.
    The solver keeps the explicit update
    where high velocities or exposed faces limit the timestep.
    Small wet fronts take explicit Hancock substeps while the rest of
    the raster takes a single pressure step. Set local_switching=False
    for the original whole-grid switch.
    """
    solver_method = canonical_solver_method(method=solver_method)
    rust_cpu = device == "rust:cpu"
    if rust_cpu and solver_method != "fv1_hancock":
        raise NotImplementedError("Rust CPU requires Hancock hydraulics")
    vulkan = str(device).startswith("vulkan")
    if vulkan:
        if device not in ("vulkan", "vulkan:0"):
            raise ValueError("Use vulkan:0 for the direct FP64 worker")
        if solver_method != "fv1_hancock":
            raise NotImplementedError("Direct Vulkan requires Hancock hydraulics")
    if explicit_minimum_dt is None:
        explicit_minimum_dt = 0. if grid is not None else 1.e-3
    if grid is not None:
        if any(x is not None for x in (nx, ny, dx, dy, active_mask)):
            raise ValueError("Use grid alone for local meshes and grid.restrict() for masks")
        if (hydraulic_geometry_mode != "coarse" or structures or validation_profile is not None
                or subgrid_bed_elevation is not None or subgrid_resolution_m is not None):
            raise ValueError("Local meshes require coarse SWE geometry without structures or profiles")
        from .local_fv2 import create_local_solver

        return create_local_solver(grid, solver_method=solver_method, bed_elevation=bed_elevation,
                                   manning_n=manning_n, device=device, maximum_dt=explicit_maximum_dt,
                                   minimum_dt=explicit_minimum_dt, **options)
    if any(x is None for x in (nx, ny, dx, dy)):
        raise ValueError("Supply local grid or structured nx, ny, dx and dy")
    common = {"ny": ny, "nx": nx, "dx": dx, "dy": dy, "bed_elevation": bed_elevation,
              "manning_n": manning_n, "active_mask": active_mask, "device": device,
              "minimum_dt": explicit_minimum_dt, "maximum_dt": explicit_maximum_dt}
    if solver_method in ("fv1", "fv2", "fv1_muscl_euler", "fv1_hancock"):
        if hydraulic_geometry_mode != "coarse" or subgrid_bed_elevation is not None or subgrid_resolution_m is not None:
            raise ValueError(f"{solver_method.upper()} supports coarse geometry without SGS. Select solver_method='li' for experimental SGS")
        if validation_profile is not None:
            raise ValueError(f"{solver_method.upper()} does not use local-inertial validation profiles")
        if solver_method != "fv1":
            from floodwarp.fv2_solver import FV2Solver, HancockSolver, MUSCLEulerSolver
            methods = {"fv2": FV2Solver, "fv1_muscl_euler": MUSCLEulerSolver, "fv1_hancock": HancockSolver}
            if solver_method == "fv1_hancock":
                options.setdefault("manning_precision", DEFAULT_HANCOCK_MANNING_PRECISION)
            if rust_cpu:
                from floodwarp.rust_hancock import RustHancock
                return RustHancock(**common, structures=structures, **options)
            if vulkan:
                from floodwarp.vulkan_hancock import VulkanHancock
                return VulkanHancock(**common, structures=structures, **options)
            return methods[solver_method](**common, structures=structures, **options)
        if options.get("flux_scheme", DEFAULT_FULL_SWE_FLUX) in FV1_ENDPOINT_FLUXES:
            options.setdefault("bed_reconstruction", DEFAULT_FV1_BED_RECONSTRUCTION)
        return FullSWESolver(**common, structures=structures, **options)
    if solver_method in ("explicit", "li"):
        return LocalInertialSolver(**common, validation_profile=validation_profile,
            adaptive_dt_growth_factor=adaptive_dt_growth_factor,
            hydraulic_geometry_mode=hydraulic_geometry_mode,
            subgrid_bed_elevation=subgrid_bed_elevation,
            subgrid_resolution_m=subgrid_resolution_m, structures=structures, **options)
    raise ValueError("solver_method must be 'li', 'explicit' or one of 'fv1', 'fv2', 'fv1_muscl_euler', 'fv1_hancock'")
