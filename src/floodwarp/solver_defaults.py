"""Numerical selection for new models and for replaying saved options."""

DEFAULT_SOLVER_METHOD = "fv1_hancock"
DEFAULT_HANCOCK_LIMITER = "adaptive"
DEFAULT_FULL_SWE_FLUX = "contact_hll"
DEFAULT_HANCOCK_MANNING_PRECISION = "fp32_power"
DEFAULT_FV1_BED_RECONSTRUCTION = "limited_linear"
FV1_ENDPOINT_FLUXES = ("contact_hll", "legacy_hll", "low_froude_hll")
THIN_FILM_FLUX_REVISION = 2


def require_thin_film_flux_revision(*, recorded, expected):
    """Reject restarts with an unrecorded or different thin-film flux."""
    if recorded != expected:
        raise ValueError(
            f"Checkpoint thin-film flux revision {recorded!r} does not match {expected!r}. "
            "Use the producing version to resume this checkpoint, or start a new run from the original inputs."
        )


def canonical_solver_method(*, method):
    return "fv1_hancock" if method == "hancock" else method


def full_swe_precision(*, manning_precision, flux_precision="fp64", predictor_precision="fp64"):
    """Report storage and operator precision separately.

    :param manning_precision: Resolved full-SWE Manning arithmetic option.
    :param flux_precision: Resolved interior face arithmetic option.
    :param predictor_precision: Resolved Hancock predictor arithmetic option.
    """
    mixed = manning_precision == "fp32_power"
    return dict(
        state_storage="float64",
        arithmetic="mixed" if mixed or flux_precision == "fp32_wet" else "float64",
        manning_depth_power="float32" if mixed else "float64",
        face_flux=flux_precision,
        predictor=predictor_precision,
    )


def fv1_cfl_options(*, bed_reconstruction, cfl_depth_bound=None, cfl_trace_revision=None):
    """Resolve the CFL policy and its checkpoint-compatible revision.

    :param bed_reconstruction: Effective FV1 bed reconstruction.
    :param cfl_depth_bound: Explicit depth bound or the reconstruction default.
    :param cfl_trace_revision: Explicit revision or the latest trace algorithm.
    """
    if cfl_depth_bound is None:
        cfl_depth_bound = "trace_envelope" if bed_reconstruction == "limited_linear" else "doubled"
    if cfl_depth_bound not in ("doubled", "trace_envelope"):
        raise ValueError("FV1 cfl_depth_bound requires doubled or trace_envelope")
    trace = cfl_depth_bound == "trace_envelope"
    if trace and bed_reconstruction != "limited_linear":
        raise ValueError("The FV1 trace envelope requires limited-linear bed reconstruction")
    if cfl_trace_revision is None:
        cfl_trace_revision = 2 if trace else 0
    if cfl_trace_revision not in ((1, 2) if trace else (0,)):
        raise ValueError("FV1 trace revision requires the corresponding CFL depth bound")
    return cfl_depth_bound, cfl_trace_revision


def saved_solver_options(*, options):
    """Resolve omitted numerical options in a saved model configuration."""
    restored = dict(options)
    method = canonical_solver_method(method=restored.get("solver_method", "fv1"))
    restored["solver_method"] = method
    if options.get("solver_method") == "fv1_hancock":
        restored.setdefault("limiter", "mc")
    if method == "fv1":
        restored.setdefault("bed_reconstruction", "constant")
        restored.setdefault("cfl_depth_bound", "doubled")
        if restored["cfl_depth_bound"] == "trace_envelope":
            restored.setdefault("cfl_trace_revision", 1)
    if method == "fv1_hancock":
        restored.setdefault("manning_precision", "fp64")
        if restored.get("implicit_gravity"):
            # Saved pressure options predate the local default. Historically
            # only a local solve recorded this flag in its configuration.
            restored.setdefault("local_switching", False)
    return restored
