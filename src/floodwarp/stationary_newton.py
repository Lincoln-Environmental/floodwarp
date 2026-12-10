"""Pseudo-transient Newton–GMRES for the unregularised hydraulic residual."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.ndimage import binary_dilation, label

from floodwarp.stationary_linear import CellStencil, gmres_step, host, libraries, pseudo_shift


@dataclass
class StationaryResult:
    state: np.ndarray
    converged: bool
    reason: str
    diagnostics: dict
    history: list
    wall_s: float


def closed_components(*, operator):
    s = operator.surface
    tx = s._fields["types_x"].numpy().reshape(s.ny, s.nx + 1)
    ty = s._fields["types_y"].numpy().reshape(s.ny + 1, s.nx)
    open_cells = (tx[:, :-1] >= 2) | (tx[:, 1:] >= 2) | (ty[:-1] >= 2) | (ty[1:] >= 2)
    open_cells |= binary_dilation(operator.prescribed)
    regions, count = label(operator.domain)
    closed = np.ones(count + 1, dtype=bool)
    closed[0] = False
    closed[regions[open_cells]] = False
    return regions, np.flatnonzero(closed)


def free_cells(*, op, base, rates, domain, weight, mass_limit, tolerance):
    """Fix strictly quiescent film DOFs, without changing their stored water.

    Include neighbouring positive films in the hydraulic stencil of an
    unresolved cell. The residual is always remeasured on the whole domain.
    """
    xp = op.xp
    h = base[:, 0]
    mobile = h > op.surface.dry_depth
    unresolved = (xp.abs(rates[:, 0]) > mass_limit) | (
        xp.linalg.norm(op.film_force, axis=1) > tolerance * weight[:, 1]
    )
    wet = host((mobile | unresolved) & domain).reshape(op.shape)
    adjacent = xp.asarray(binary_dilation(wet).ravel())
    return domain & (mobile | ((h > 0.0) & adjacent) | ((h == 0.0) & (rates[:, 0] < -mass_limit)))


def implicit_stage(
    *,
    op,
    base,
    weight,
    domain,
    ids,
    constant_volume,
    tau,
    tolerance,
    sparse,
    linalg,
    linear_iterations,
    lag_traces,
    deadline,
    reference,
):
    """Damped Newton correctors for one backward-Euler pseudo-step on a changing wet set."""
    xp = op.xp
    s = op.surface

    def defect():
        primal = (op.residual + (op.state - base) / tau) / weight
        film = op.film_force / weight[:, 1, None]
        # In a backward-Euler *search* step the production dry constraint
        # supplies a reaction. Its unbalanced physical force remains in the
        # outer stopping test and bordered direct Newton model.
        value = float(xp.sqrt(xp.sum(primal[ids] ** 2) / len(ids)))
        return primal, film, value

    best_ratio = np.inf
    records = []
    for corrector in range(8):
        if deadline is not None and perf_counter() >= deadline:
            break
        op.evaluate()
        primal, film, value = defect()
        if corrector > 0 and value <= 0.15 * reference:
            return True, value / reference, records
        anchor = op.state.copy()
        rates = op.residual.copy()
        free = free_cells(
            op=op,
            base=anchor,
            rates=primal * weight,
            domain=domain,
            weight=weight,
            mass_limit=0.0 if len(ids) < 4096 else tolerance / len(ids),
            tolerance=tolerance,
        )
        mask = host(free).reshape(op.shape)
        if not mask.any():
            break
        radius = (
            1 if op.order == 1 or lag_traces else (3 if s.free_boundary_reconstruction == "one_sided" else 2)
        )
        stencil = CellStencil(mask=mask, radius=radius, xp=xp)
        live = stencil.gids
        scale = weight[live]
        jac = stencil.assemble(
            op=op, base=anchor, rates=rates, scale=scale, sparse=sparse, lag_traces=lag_traces
        )
        matrix = pseudo_shift(matrix=jac, tau=tau, sparse=sparse, xp=xp)
        direction, info, ratio, levels = gmres_step(
            matrix=matrix,
            rhs=-primal[live].ravel(),
            coordinates=stencil.coords,
            xp=xp,
            sparse=sparse,
            linalg=linalg,
            forcing=0.03,
            iterations=linear_iterations,
        )
        if not np.isfinite(ratio) or ratio >= 0.8:
            break
        direction = direction.reshape(-1, 3) * scale
        accepted = False
        for power in range(8):
            op.state[live] = anchor[live] + 2.0**-power * direction
            project_state(op=op, live=live, constant_volume=constant_volume)
            op.evaluate()
            _, _, new = defect()
            crosses_wet = (
                corrector == 0
                and power == 0
                and bool(xp.any((anchor[live, 0] <= s.dry_depth) & (op.state[live, 0] > s.dry_depth)))
            )
            # Initialise the new momentum branch before applying a merit test.
            # Acceptance of the complete stage still requires its original
            # measured implicit defect to contract.
            if (new < value or crosses_wet) and np.isfinite(new) and float(op.ctrl.numpy()[7]) == 0.0:
                records.append(
                    dict(
                        corrector=corrector,
                        defect_before=value,
                        defect_after=new,
                        fraction=2.0**-power,
                        krylov_ratio=ratio,
                    )
                )
                best_ratio = new / reference
                accepted = True
                break
            op.state[:] = anchor
        if not accepted:
            op.state[:] = anchor
            break
    return best_ratio < 0.4, best_ratio, records


def project_state(*, op, live, constant_volume):
    xp = op.xp
    trial = op.state[live]
    trial[:, 0] = xp.maximum(trial[:, 0], 0.0)
    trial[trial[:, 0] <= op.surface.dry_depth, 1:] = 0.0
    op.state[live] = trial
    for group, volume in constant_volume:
        total = float(op.state[group, 0].sum())
        if total and volume != total:
            op.state[group, 0] *= volume / total
            shore = group[op.state[group, 0] <= op.surface.dry_depth]
            op.state[shore, 1:] = 0.0


def solve_stationary(
    *,
    operator,
    q,
    tolerance=1.0e-7,
    export_tolerance=1.0e-5,
    max_iterations=70,
    linear_iterations=96,
    initial_tau=None,
    wall_limit_s=None,
    regions=None,
    lag_traces=False,
    implicit_wetting=True,
):
    """Return the best admissible hydraulic fields. Pseudo-time has units of seconds."""
    if (
        not np.isfinite([tolerance, export_tolerance]).all()
        or min(tolerance, export_tolerance) <= 0.0
        or max_iterations < 0
        or linear_iterations < 1
        or (initial_tau is not None and not (0.0 < initial_tau < float("inf")))
        or (wall_limit_s is not None and not (0.0 < wall_limit_s < float("inf")))
    ):
        raise ValueError("invalid stationary solve controls")
    start = perf_counter()
    op, s = operator, operator.surface
    op.set_state(q=q)
    xp, sparse, linalg = libraries(gpu=op.device.is_cuda)
    domain = xp.asarray(op.domain.ravel())
    ids = xp.flatnonzero(domain)
    cells, closed = closed_components(operator=op)
    rainfall = op.source.numpy().reshape(op.shape)
    capacity = op.capacity.numpy().reshape(op.shape)
    net = np.bincount(cells.ravel(), weights=(rainfall - capacity).ravel(), minlength=cells.max() + 1)
    incompatible = closed[net[closed] > 0.0]
    if len(incompatible):
        d = op.diagnostics(regions=regions)
        d["unavoidable_surplus_m3_s"] = float(net[incompatible].sum() * s.dx * s.dy)
        return StationaryResult(
            q.copy(), False, "closed_component_source_exceeds_capacity", d, [], perf_counter() - start
        )

    # Only a hydraulically isolated impermeable component carries an imposed
    # conserved volume. Enforce it in the admissible trial, including at shorelines.
    constant_volume = []
    for component in closed:
        selected = cells == component
        if not np.any(rainfall[selected]) and not np.any(capacity[selected]):
            constant_volume.append((xp.asarray(np.flatnonzero(selected)), float(q[..., 0][selected].sum())))

    step_length = min(s.dx, s.dy)
    initial_speed = np.sqrt(s.gravity * max(s.dry_depth, float(q[..., 0].max())))
    tau = initial_tau if initial_tau is not None else step_length / initial_speed
    tau_reference = tau
    history = []
    best, best_norm = None, np.inf
    pattern = None
    previous_mask = None
    rejected = 0
    reason = "iteration_limit"
    with op.stream:
        for iteration in range(max_iterations + 1):
            op.evaluate()
            diag = op.diagnostics()
            base = op.state.copy()
            rates = op.residual.copy()
            wave = xp.sqrt(s.gravity * xp.maximum(base[:, 0], s.dry_depth))
            weight = xp.stack((xp.ones_like(wave), wave, wave), axis=1)

            def norm():
                scaled = op.residual[ids] / weight[ids]
                film = op.film_force[ids] / wave[ids, None]
                return float(xp.sqrt((xp.sum(scaled**2) + xp.sum(film**2)) / len(ids)))

            entry = norm()
            # Compare accepted states in fixed physical units, independent of
            # the previous line search's frozen wave speeds.
            if entry < best_norm:
                best, best_norm = base.copy(), entry
            budget = diag["global_balance"]
            global_ok = abs(budget["relative_defect"]) <= export_tolerance
            conservation_roundoff = (
                64
                * np.finfo(float).eps
                * max(
                    1.0,
                    budget["export_m3_s"],
                    budget["inflow_m3_s"],
                    budget["source_m3_s"],
                    budget["infiltration_m3_s"],
                    len(ids) * step_length * initial_speed**3 / s.gravity,
                )
            )
            if (
                max(diag["continuity_max_m_s"], diag["scaled_momentum_max_m_s"], diag["scaled_film_max_m_s"])
                <= tolerance
                and (global_ok or abs(budget["defect_m3_s"]) <= conservation_roundoff)
                and abs(budget["assembly_error_m3_s"]) <= conservation_roundoff
                and diag["hydraulic_boundary_valid"]
            ):
                reason = "stationary_equations_converged"
                best = base
                break
            if not diag["hydraulic_boundary_valid"]:
                reason = "inadmissible_boundary_trace"
                break
            if wall_limit_s is not None and perf_counter() - start >= wall_limit_s:
                reason = "wall_limit"
                break
            if iteration == max_iterations:
                break
            gross = max(
                budget["export_m3_s"] + budget["infiltration_m3_s"],
                budget["inflow_m3_s"] + budget["source_m3_s"],
            )
            mass_limit = (
                0.0
                if len(ids) < 4096
                else min(tolerance, export_tolerance * gross / (len(ids) * s.dx * s.dy))
            )
            active = host(
                free_cells(
                    op=op,
                    base=base,
                    rates=rates,
                    domain=domain,
                    weight=weight,
                    mass_limit=mass_limit,
                    tolerance=tolerance,
                )
            ).reshape(op.shape)
            if not active.any():
                reason = "no_admissible_free_cell"
                break
            if previous_mask is None or not np.array_equal(active, previous_mask):
                radius = (
                    1
                    if op.order == 1 or lag_traces
                    else (3 if s.free_boundary_reconstruction == "one_sided" else 2)
                )
                pattern = CellStencil(mask=active, radius=radius, xp=xp)
                previous_mask = active
            live = pattern.gids
            scale = weight[live]
            rhs = -(rates[live] / scale).ravel()
            film_base = op.film_force[live] / wave[live, None]
            failed_film = xp.flatnonzero(xp.linalg.norm(film_base, axis=1) > tolerance)
            constraints, film_rhs = None, None
            if len(failed_film):
                jac, constraints = pattern.assemble(
                    op=op,
                    base=base,
                    rates=rates,
                    scale=scale,
                    sparse=sparse,
                    film_rows=failed_film,
                    lag_traces=lag_traces,
                )
                film_rhs = -film_base[failed_film].ravel()
            else:
                jac = pattern.assemble(
                    op=op, base=base, rates=rates, scale=scale, sparse=sparse, lag_traces=lag_traces
                )
            norm_rhs = float(xp.linalg.norm(rhs)) ** 2
            if film_rhs is not None:
                norm_rhs += float(xp.linalg.norm(film_rhs)) ** 2
            norm_rhs = np.sqrt(norm_rhs)
            if norm_rhs == 0.0:
                reason = "zero_search_residual"
                break
            shifted = pseudo_shift(matrix=jac, tau=tau, sparse=sparse, xp=xp)
            forcing = min(
                0.12,
                max(1.0e-6, 0.1 * np.sqrt(entry / max(history[0]["merit"] if history else entry, tolerance))),
            )
            delta, info, linear_ratio, levels = gmres_step(
                matrix=shifted,
                rhs=rhs,
                coordinates=pattern.coords,
                xp=xp,
                sparse=sparse,
                linalg=linalg,
                forcing=forcing,
                iterations=linear_iterations,
                constraints=constraints,
                film_rhs=film_rhs,
                tau=tau,
            )
            physical = delta.reshape(-1, 3) * scale
            record = dict(
                iteration=iteration,
                merit=entry,
                tau_s=tau,
                free_cells=len(live),
                film_constraint_cells=len(failed_film),
                linear_status=info,
                linear_residual_ratio=linear_ratio,
                mg_levels=levels,
                step_fraction=0.0,
            )
            history.append(record)
            if np.isfinite(linear_ratio) and linear_ratio < 0.8:
                for power in range(9):
                    alpha = 2.0**-power
                    op.state[live] = base[live] + alpha * physical
                    project_state(op=op, live=live, constant_volume=constant_volume)
                    op.evaluate()
                    actual = norm()
                    displacement = ((op.state[live] - base[live]) / scale).ravel()
                    action = jac @ displacement
                    change = ((op.residual[live] - rates[live]) / scale).ravel()
                    error_square = float(xp.linalg.norm(change - action)) ** 2
                    if constraints is not None:
                        change_film = (
                            op.film_force[live[failed_film]] / wave[live[failed_film], None]
                        ).ravel() + film_rhs
                        error_square += float(xp.linalg.norm(change_film - constraints @ displacement)) ** 2
                    model_error = np.sqrt(error_square) / norm_rhs
                    # A successful implicit pseudo-step need not decrease the
                    # instantaneous residual of a nonnormal hyperbolic system.
                    # Test its backward-Euler defect separately from Krylov accuracy.
                    implicit_defect = (
                        float(xp.linalg.norm((op.residual[live] / scale).ravel() + displacement / tau))
                        / norm_rhs
                    )
                    if actual < entry or (power == 0 and actual <= 1.5 * entry and implicit_defect < 0.5):
                        if float(op.ctrl.numpy()[7]) == 0.0:
                            record.update(
                                step_fraction=alpha,
                                trial_merit=actual,
                                model_error=model_error,
                                implicit_defect=implicit_defect,
                            )
                            break
                    op.state[:] = base
            # A moving front can require a finite pseudo-step to transport
            # water into a cell absent from the initial dry active set.
            needs_corrector = record["step_fraction"] < 0.5 and bool(
                xp.any(domain & (base[:, 0] <= s.dry_depth))
            )
            projected_entry = float(xp.sqrt(xp.sum((rates[ids] / weight[ids]) ** 2) / len(ids)))
            if implicit_wetting and needs_corrector and projected_entry > tolerance / np.sqrt(len(ids)):
                fallback = op.state.copy()
                op.state[:] = base
                ok, relative, correctors = implicit_stage(
                    op=op,
                    base=base,
                    weight=weight,
                    domain=domain,
                    ids=ids,
                    constant_volume=constant_volume,
                    tau=tau,
                    tolerance=tolerance,
                    sparse=sparse,
                    linalg=linalg,
                    linear_iterations=linear_iterations,
                    lag_traces=lag_traces,
                    deadline=None if wall_limit_s is None else start + wall_limit_s,
                    reference=projected_entry,
                )
                record["implicit_correctors"] = correctors
                if ok:
                    op.evaluate()
                    actual = norm()
                    alpha = 1.0
                    record.update(step_fraction=alpha, trial_merit=actual, implicit_defect=relative)
                else:
                    op.state[:] = fallback
            if record["step_fraction"] == 0.0:
                op.state[:] = base
                tau *= 0.25
                rejected += 1
                if rejected >= 7:
                    reason = "no_admissible_newton_step"
                    break
            else:
                rejected = 0
                # Switched evolution relaxation. An accurate full implicit
                # prediction can also grow across a constant-source plateau.
                target = (
                    tau_reference * history[0]["merit"] / max(record["trial_merit"], np.finfo(float).tiny)
                )
                if alpha == 1.0 and record["implicit_defect"] < 0.25:
                    target = max(target, tau * 1.5)
                tau = np.clip(target, tau * 0.5, tau * (4.0 if alpha == 1.0 else 1.0))
                tau = min(tau, step_length / initial_speed / np.sqrt(np.finfo(float).eps))
        op.state[:] = best
        op.evaluate()
        final = op.diagnostics(regions=regions)
        return StationaryResult(
            op.q.numpy().reshape(*op.shape, 3),
            reason == "stationary_equations_converged",
            reason,
            final,
            history,
            perf_counter() - start,
        )
