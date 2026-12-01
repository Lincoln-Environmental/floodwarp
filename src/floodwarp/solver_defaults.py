"""Numerical selection for new models and for replaying saved options."""

DEFAULT_SOLVER_METHOD = "fv1_hancock"
DEFAULT_HANCOCK_LIMITER = "adaptive"
DEFAULT_FULL_SWE_FLUX = "contact_hll"
DEFAULT_HANCOCK_MANNING_PRECISION = "fp32_power"
DEFAULT_FV1_BED_RECONSTRUCTION = "limited_linear"
FV1_ENDPOINT_FLUXES = ("contact_hll", "legacy_hll", "low_froude_hll")


def canonical_solver_method(*, method):
    return "fv1_hancock" if method == "hancock" else method


def saved_solver_options(*, options):
    """Resolve omitted numerical options in a saved model configuration."""
    restored = dict(options)
    method = canonical_solver_method(method=restored.get("solver_method", "fv1"))
    restored["solver_method"] = method
    if options.get("solver_method") == "fv1_hancock":
        restored.setdefault("limiter", "mc")
    if method == "fv1":
        restored.setdefault("bed_reconstruction", "constant")
    if method == "fv1_hancock":
        restored.setdefault("manning_precision", "fp64")
    return restored
