"""Compare event envelopes on a common grid and map Orton Bradley differences."""

from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt

from validation.fv2_orton_matrix import atomic_json


def extent_agreement(*, left, right, mask, thresholds):
    """Calculate threshold overlap on a common active footprint.

    :param left: First event maximum depth, in metres.
    :param right: Second event maximum depth, in metres.
    :param mask: Common active footprint.
    :param thresholds: Event depth thresholds in metres.
    """
    metrics = {}
    for threshold in thresholds:
        a = (left >= threshold) & mask
        b = (right >= threshold) & mask
        union = np.count_nonzero(a | b)
        metrics[round(1000 * threshold)] = dict(
            left_only=int(np.count_nonzero(a & ~b)),
            right_only=int(np.count_nonzero(b & ~a)),
            iou=float(np.count_nonzero(a & b) / union) if union else 1.0,
        )
    return metrics


def characterize(*, left, right, bed, active, by, dx, thresholds, near_stage_m):
    """Locate differences relative to shallow fronts, local relief and stage faces.

    :param left: FV1 maximum depths.
    :param right: Hancock maximum depths.
    :param bed: Common cell-centred terrain.
    :param active: Common active mask.
    :param by: South-first codes for y-normal boundary faces.
    :param dx: Grid spacing in metres.
    :param thresholds: Flood-depth thresholds in metres.
    :param near_stage_m: Distance used for the stage-zone summary.
    """
    thin, hazardous, deep = thresholds
    a, b = (left >= thin) & active, (right >= thin) & active
    mismatched = a ^ b
    either = a | b
    peak = np.maximum(left, right)
    slopes = np.zeros_like(bed)
    for axis in (0, 1):
        canonical_bed = np.moveaxis(bed, axis, 0)
        canonical_mask = np.moveaxis(active, axis, 0)
        gradient = np.abs(np.diff(canonical_bed, axis=0)) / dx
        gradient = np.where(canonical_mask[:-1] & canonical_mask[1:], gradient, 0.0)
        local = np.moveaxis(slopes, axis, 0)
        np.maximum(local[1:], gradient, out=local[1:])
        np.maximum(local[:-1], gradient, out=local[:-1])
    boundary_cells = ((by[:-1] == 3) | (by[1:] == 3)) & active
    distance = distance_transform_edt(~boundary_cells) * dx
    neighbouring = np.where(a, distance_transform_edt(~b), distance_transform_edt(~a))
    differences = np.where(active, left - right, 0.0)
    location = np.unravel_index(np.argmax(np.abs(differences)), active.shape)
    errors = differences[active]
    return dict(
        extent=extent_agreement(left=left, right=right, mask=active, thresholds=thresholds),
        maximum_depth_rmse_m=float(np.sqrt(np.mean(errors**2))),
        largest_point=dict(row_south_first=int(location[0]), column=int(location[1]),
                           fv1_maximum_m=float(left[location]), hancock_maximum_m=float(right[location]),
                           distance_from_stage_m=float(distance[location]),
                           local_max_face_slope=float(slopes[location])),
        depth_difference_quantiles_m=np.percentile(errors, (0, 1, 5, 50, 95, 99, 100)).tolist(),
        mismatched_10mm_cells=int(mismatched.sum()),
        mismatched_below_50mm=int(np.count_nonzero(mismatched & (peak < hazardous))),
        mismatched_at_least_100mm=int(np.count_nonzero(mismatched & (peak >= deep))),
        mismatch_within_stage_band=int(np.count_nonzero(mismatched & (distance <= near_stage_m))),
        mismatch_within_one_cell_of_other_footprint=int(np.count_nonzero(mismatched & (neighbouring <= np.sqrt(2)))),
        mismatch_median_adjacent_slope=float(np.median(slopes[mismatched])) if mismatched.any() else None,
        wet_union_median_adjacent_slope=float(np.median(slopes[either])) if either.any() else None,
    )


def write_map(*, left, right, active, by, dx, thresholds, name, output):
    """Write the signed depth difference and threshold disagreement maps.

    :param left: FV1 maximum depths, south-first.
    :param right: Hancock maximum depths, south-first.
    :param active: Common active mask.
    :param by: Codes for y-normal boundary faces.
    :param dx: Grid spacing in metres.
    :param thresholds: Inundation thresholds in metres.
    :param name: Catchment and time-window label.
    :param output: Figure output path.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    ny, nx = active.shape
    extent = (0, nx * dx / 1000, 0, ny * dx / 1000)
    color = ListedColormap(["#165b8a", "#eeeeee", "#575757", "#be3e1c"])
    levels = BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5], color.N)
    fig, panels = plt.subplots(1, 4, figsize=(13.5, 6.0), sharex=True, sharey=True, layout="constrained")
    stage_row, stage_col = np.nonzero(by == 3)
    raw = 1000 * np.where(active, left - right, np.nan)
    delta = panels[0].imshow(raw, origin="lower", extent=extent, vmin=-50, vmax=50,
                             cmap="RdBu_r", interpolation="nearest")
    panels[0].set_title("FV1 − Hancock")
    fig.colorbar(delta, ax=panels[0], shrink=0.55, extend="both", label="Maximum depth difference (mm)")
    for panel, threshold in zip(panels[1:], thresholds, strict=True):
        a, b = left >= threshold, right >= threshold
        footprint = np.where(active, np.where(a & b, 1, np.where(a, 2, np.where(b, -1, 0))), np.nan)
        panel.imshow(footprint, origin="lower", extent=extent, cmap=color, norm=levels, interpolation="nearest")
        panel.set_title(f"{1000 * threshold:g} mm")
    for panel in panels:
        panel.scatter((stage_col + 0.5) * dx / 1000, stage_row * dx / 1000, s=4.0, color="#32234a")
        panel.set_xlabel("Distance east (km)")
    panels[0].set_ylabel("Distance north (km)")
    panels[2].legend(
        handles=[Patch(color=color(i), label=label) for i, label in
                 ((0, "Hancock only"), (2, "Both"), (3, "FV1 only"))] +
                [Patch(color="#32234a", label="Stage faces")], loc="lower right", fontsize=8,
    )
    fig.suptitle(name)
    fig.savefig(output, dpi=165)
    plt.close(fig)


def characterize_orton(*, directory, archive, reference, output, thresholds, near_stage_m):
    """Summarize the published 20 m Orton comparison and its 48 h RK2 reference.

    :param directory: Location of retained outputs and figure destination.
    :param archive: Prior qualification directory with FV1 and Hancock end fields.
    :param reference: Same-grid adaptive RK2 checkpoint at the rainfall end.
    :param output: Evidence JSON destination.
    :param thresholds: Maximum-depth extent thresholds in metres.
    :param near_stage_m: Width of the near-stage band.
    """
    inputs = archive / "orton20.npz"
    fv1_archive = archive / "corrected-envelope" / "orton.npz"
    hancock_archive = archive / "hancock-hll" / "orton.npz"
    with np.load(inputs) as prepared:
        active, by, bed = (prepared[key] for key in ("active", "by", "bed"))
    with np.load(fv1_archive) as fv1, np.load(hancock_archive) as hancock:
        a, b = fv1["maximum"], hancock["maximum"]
    dx = 20.0
    result = characterize(left=a, right=b, active=active, bed=bed, by=by, dx=dx,
                          thresholds=thresholds, near_stage_m=near_stage_m)
    with np.load(reference) as rk2:
        np.testing.assert_array_equal(active.ravel(), rk2["active"].astype(bool))
        np.testing.assert_array_equal(bed.ravel()[active.ravel()], rk2["bed"][active.ravel()])
        r = rk2["maximum"].reshape(active.shape)
    result["reference"] = dict(
        source=str(reference), end_h=48, candidate_end_h=72,
        fv1=extent_agreement(left=a, right=r, mask=active, thresholds=thresholds),
        hancock=extent_agreement(left=b, right=r, mask=active, thresholds=thresholds),
        fv1_maximum_depth_rmse_m=float(np.sqrt(np.mean((a[active] - r[active])**2))),
        hancock_maximum_depth_rmse_m=float(np.sqrt(np.mean((b[active] - r[active])**2))),
        largest_point_maximum_m=float(r[result["largest_point"]["row_south_first"],
                                        result["largest_point"]["column"]]),
    )
    result["sha256"] = {}
    for name, path in (("inputs", inputs), ("fv1", fv1_archive), ("hancock", hancock_archive), ("rk2", reference)):
        with path.open("rb") as stream:
            result["sha256"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
    write_map(left=a, right=b, active=active, by=by, dx=dx, thresholds=thresholds,
              name="Orton Bradley, 20 m, 72-hour maximum inundation", output=directory / "orton20_extent.png")
    atomic_json(path=output, value=result)


def aggregate_interval_volumes(*, times, discharge, interval_s, horizon_s):
    """Sum native volumes into complete bins on the common comparison window."""
    if horizon_s <= 0 or interval_s <= 0 or horizon_s % interval_s:
        raise ValueError("The comparison window must contain whole intervals")
    ends = np.arange(interval_s, horizon_s + interval_s, interval_s)
    durations = np.diff(times, prepend=0.0)
    bins = np.searchsorted(times, ends)
    if (times.size == 0 or discharge.shape != (times.size, 2) or np.any(durations <= 0)
        or bins[-1] >= times.size or not np.array_equal(times[bins], ends)):
        raise ValueError("Native intervals must cover the full window and align with each bin end")
    stop = bins[-1] + 1
    volumes = discharge[:stop] * durations[:stop, None]
    if not np.isfinite(volumes).all():
        raise ValueError("The comparison window must have finite interval volumes")
    return np.add.reduceat(volumes, np.r_[0, bins[:-1] + 1], axis=0)


def outlet_metrics(*, volumes, interval_s):
    """Return interval-mean net discharge and the exported volume statistics."""
    discharge = (volumes[:, 0] - volumes[:, 1]) / interval_s
    peak = int(np.argmax(discharge))
    return discharge, dict(
        peak_m3_s=float(discharge[peak]),
        peak_interval_end_s=(peak + 1) * interval_s,
        exported_volume_m3=float(volumes[:, 0].sum()),
    )


def compare_orton_hydrographs(*, reference, candidates, historical, interval_s, horizon_s):
    """Compare retained 20 m outlet interval means over the common event window."""
    reference_run = json.loads(reference.read_text())
    reference_history = reference_run["hydrograph"]
    times = np.array([row["t"] for row in reference_history])
    rates = np.array([row["outflow_m3_s"] for row in reference_history])
    if reference_run["ledger"]["boundary_inflow"] != 0.0:
        raise ValueError("The selected reference has no retained interval inflow series")
    volumes = aggregate_interval_volumes(
        times=times, discharge=np.column_stack((rates, np.zeros_like(rates))),
        interval_s=interval_s, horizon_s=horizon_s,
    )
    reference_discharge, reference_metrics = outlet_metrics(volumes=volumes, interval_s=interval_s)
    result = dict(
        comparison_horizon_s=horizon_s, comparison_interval_s=interval_s,
        discharge_definition="Net outlet volume summed within each bin and divided by its duration",
        nrmse_normalization="Reference peak on the common window",
        reference=dict(
            source=str(reference),
            numerical_revision="Adaptive MUSCL with ordered bed/velocity and SSP-RK2, dense",
            archive_interval_s=int(times[0]), archive_horizon_s=int(times[-1]),
            **reference_metrics,
        ),
        candidates={},
    )
    for published, series, revision in candidates:
        run = json.loads(published.read_text())
        if run["provenance"]["forcing"] != reference_run["forcing"]:
            raise ValueError(f"Rainfall forcing differs for {published}")
        if run["provenance"]["geometry"] != reference_run["geometry"]:
            raise ValueError(f"Outlet geometry differs for {published}")
        with np.load(series) as archive:
            volumes = aggregate_interval_volumes(
                times=archive["times"], discharge=archive["discharge"],
                interval_s=interval_s, horizon_s=horizon_s,
            )
        discharge, metrics = outlet_metrics(volumes=volumes, interval_s=interval_s)
        result["candidates"][series.stem] = dict(
            source=str(series), archive_receipt=str(published), numerical_revision=revision,
            archive_interval_s=run["sample_s"], archive_horizon_s=run["end_s"],
            **metrics,
            hydrograph_nrmse=float(np.sqrt(np.mean((discharge - reference_discharge) ** 2))
                                  / reference_metrics["peak_m3_s"]),
            peak_relative_error=metrics["peak_m3_s"] / reference_metrics["peak_m3_s"] - 1,
            peak_timing_s=metrics["peak_interval_end_s"] - reference_metrics["peak_interval_end_s"],
            volume_relative_error=metrics["exported_volume_m3"] / reference_metrics["exported_volume_m3"] - 1,
        )
    older_runs = json.loads(historical.read_text())["measurements"]["orton"]
    for name, revision in (
        ("envelope", "Limited-linear FV1 with endpoint-only trace envelope, revision 1"),
        ("hancock_hll", "Adaptive Hancock with FP32 Manning power and FP32 wet contact-HLL faces"),
    ):
        run = older_runs[name]
        result["candidates"][name] = dict(
            archive_receipt=str(historical), numerical_revision=revision,
            archive_interval_s=run["end_s"] // run["common_intervals"], archive_horizon_s=run["end_s"],
            hydrograph_nrmse=None, peak_m3_s=None, peak_interval_end_s=None,
            peak_relative_error=None, peak_timing_s=None, exported_volume_m3=None, volume_relative_error=None,
            evidence_gap="The native interval series is unavailable. The archived peak and volume "
                         "summaries use the native cadence and full run horizon.",
        )
    return result


def compare_runs(*, directory, case, left_run, right_run, thresholds, reference_channel):
    """Compare two runs sharing the event, terrain and hydrograph sampling.

    :param directory: Prepared and completed event output location.
    :param case: Catchment and resolution identifier.
    :param left_run: First event receipt and array stem.
    :param right_run: Second event receipt and array stem.
    :param thresholds: Flood-depth thresholds in metres.
    :param reference_channel: Optional aligned native channel-mask GeoTIFF.
    """
    with np.load(directory / f"{case}_inputs.npz") as inputs:
        active = inputs["active"].astype(bool)
        dx = json.loads(inputs["settings"].item())["dx"]
    with np.load(directory / f"{left_run}.npz") as fa, np.load(directory / f"{right_run}.npz") as fb:
        ab = fa["maximum"], fb["maximum"]
        a, b = fa["q"], fb["q"]
        pa, pb = fa["peak_state"], fb["peak_state"]
        qa = fa["discharge"][:, 0] - fa["discharge"][:, 1]
        qb = fb["discharge"][:, 0] - fb["discharge"][:, 1]
        times = fa["times"]
        np.testing.assert_array_equal(times, fb["times"])
    dt = np.diff(times, prepend=0.0)
    result = compare_fields(left_max=ab[0], right_max=ab[1], left=a, right=b,
                            left_peak=pa, right_peak=pb, qa=qa, qb=qb, dt=dt,
                            active=active, thresholds=thresholds,
                            channel=channel_support(path=reference_channel, active=active, dx=dx))
    result["left_run"] = left_run
    result["right_run"] = right_run
    return result


def channel_support(*, path, active, dx):
    """Project an aligned 5 m channel mask to the common hydraulic grid.

    :param path: Original prepared channel mask on the 5 m grid.
    :param active: Common active footprint.
    :param dx: Hydraulic spacing in metres.
    """
    if path is None:
        return None
    import rasterio

    with rasterio.open(path) as raster:
        native = raster.read(1, masked=True).filled(0)[::-1] == 1
        factor = round(dx / raster.res[0])
        if factor < 1 or factor * raster.res[0] != dx:
            raise ValueError("Channel raster is not nested in the common grid")
    ny, nx = active.shape
    if ny * factor - native.shape[0] not in range(factor) or nx * factor - native.shape[1] not in range(factor):
        raise ValueError("Channel raster has a different footprint")
    padded = np.pad(native, ((0, ny * factor - native.shape[0]), (0, nx * factor - native.shape[1])))
    return np.asarray(active, dtype=bool) & padded.reshape(ny, factor, nx, factor).any(axis=(1, 3))


def compare_fields(*, left_max, right_max, left, right, left_peak, right_peak, qa, qb,
                   dt, active, thresholds, channel):
    """Summarize hydraulic differences on the common support.

    :param left_max: First event maximum depth in metres.
    :param right_max: Second event maximum depth in metres.
    :param left: First simultaneous final conservative state.
    :param right: Second simultaneous final conservative state.
    :param left_peak: First state at its outlet peak interval end.
    :param right_peak: Second state at its outlet peak interval end.
    :param qa: First interval-mean net discharge in cubic metres per second.
    :param qb: Second interval-mean net discharge in cubic metres per second.
    :param dt: Duration of each discharge interval.
    :param active: Common active footprint.
    :param thresholds: Flood-depth thresholds in metres.
    :param channel: Optional channel footprint on the active grid.
    """
    peak = np.max(np.abs(qa))
    max_delta = left_max[active] - right_max[active]
    left_depth = left[..., 0][active]
    right_depth = right[..., 0][active]
    final_delta = left_depth - right_depth
    max_norm = np.linalg.norm(left_max[active])
    final_norm = np.linalg.norm(left_depth)
    result = dict(
        hydrograph_nrmse=float(np.sqrt(np.average((qa - qb)**2, weights=dt)) / peak) if peak else None,
        extent=extent_agreement(left=left_max, right=right_max, mask=active, thresholds=thresholds),
        maximum_depth_rmse_m=float(np.sqrt(np.mean(max_delta**2))),
        maximum_depth_relative_l2=float(np.linalg.norm(max_delta) / max_norm) if max_norm else None,
        largest_maximum_depth_difference_m=float(np.max(np.abs(max_delta))),
        final_depth_rmse_m=float(np.sqrt(np.mean(final_delta**2))),
        final_depth_relative_l2=float(np.linalg.norm(final_delta) / final_norm) if final_norm else None,
    )
    if channel is not None and channel.any():
        ha, hb = left_peak[..., 0][channel], right_peak[..., 0][channel]
        discharge_a = np.linalg.norm(left_peak[..., 1:][channel], axis=-1)
        discharge_b = np.linalg.norm(right_peak[..., 1:][channel], axis=-1)
        wet = (ha >= thresholds[-1]) & (hb >= thresholds[-1])
        result["channel"] = dict(
            cells=int(channel.sum()),
            maximum_depth_rmse_m=float(np.sqrt(np.mean((left_max[channel] - right_max[channel])**2))),
            peak_snapshot_depth_rmse_m=float(np.sqrt(np.mean((ha - hb)**2))),
            peak_snapshot_speed_p95_m_s=[
                float(np.percentile(discharge_a[wet] / ha[wet], 95)),
                float(np.percentile(discharge_b[wet] / hb[wet], 95)),
            ] if wet.any() else None,
        )
    return result


def compare_purau_reference(*, directory, run, archive, peak_checkpoint, channel_path, thresholds):
    """Compare a complete Purau replay with the frozen historical event.

    :param directory: Current event outputs, sampled on the archived clock.
    :param run: Name of the completed FloodWarp event.
    :param archive: Independent historical result directory.
    :param peak_checkpoint: Archived checkpoint nearest the historical crest.
    :param channel_path: Prepared 5 m channel mask.
    :param thresholds: Maximum-depth extent thresholds in metres.
    """
    history = np.genfromtxt(archive / "hydrograph.csv", delimiter=",", names=True)
    with np.load(archive / "final_fields.npz", allow_pickle=False) as reference:
        active = reference["active_mask"].astype(bool)
        final = reference["conservative_state"]
        maximum = reference["maximum_depth_m"]
    with np.load(peak_checkpoint, allow_pickle=False) as crest:
        peak_q = crest["q"].reshape(*active.shape, 3)
        reference_peak_time = json.loads(crest["metadata"].item())["time"]
    with np.load(directory / f"{run}.npz", allow_pickle=False) as candidate:
        np.testing.assert_array_equal(candidate["times"], history["time_s"])
        record = json.loads((directory / f"{run}.json").read_text())
        channels = channel_support(path=channel_path, active=active, dx=record["configuration"]["dx"])
        result = compare_fields(
            left_max=maximum, right_max=candidate["maximum"], left=final, right=candidate["q"],
            left_peak=peak_q, right_peak=candidate["peak_state"],
            qa=history["mean_outflow_m3_s"] - history["mean_inflow_m3_s"],
            qb=candidate["discharge"][:, 0] - candidate["discharge"][:, 1],
            dt=history["interval_s"], active=active, thresholds=thresholds, channel=channels,
        )
    result.update(reference=str(archive), reference_peak_snapshot_s=reference_peak_time,
                  candidate_peak_snapshot_s=record["peak_interval_end_s"])
    return result


if __name__ == "__main__":
    directory = Path("outputs/final_qualification")
    archives = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/floodwarp-next")
    reference = Path("outputs/fv2_regime_hirds48/final/20m_fv2_adaptive_dense/hour-48.npz")
    receipts = Path("validation/final_qualification")
    hydrograph_reference = Path("validation/fv2_review/regimes/final/20m_fv2_adaptive_dense.json")
    historical_receipt = Path("validation/next_performance_review/qualification.json")
    hydrograph_interval_s = 300
    hydrograph_horizon_s = 48 * 3600
    fv1_candidates = [
        (receipts / f"{name}.json", directory / f"{name}.npz", revision)
        for name, revision in (
            ("orton20_fv1_dense", "Limited-linear FV1 with dry-fan trace revision 2 and uphill-sill condition, dense"),
            ("orton20_fv1_sparse", "Limited-linear FV1 with initial dry-fan trace revision 2, sparse"),
        )
    ]
    evidence = directory / "orton20_spatial.json"
    thresholds = (0.01, 0.05, 0.1)
    near_stage_m = 200.0
    if (archives / "orton20.npz").exists() and reference.exists():
        characterize_orton(directory=directory, archive=archives, reference=reference,
                           output=evidence, thresholds=thresholds, near_stage_m=near_stage_m)
    if all(series.exists() for _, series, _ in fv1_candidates):
        hydrographs = compare_orton_hydrographs(
            reference=hydrograph_reference, candidates=fv1_candidates, historical=historical_receipt,
            interval_s=hydrograph_interval_s, horizon_s=hydrograph_horizon_s,
        )
        atomic_json(path=directory / "orton20_hydrograph_reference.json", value=hydrographs)
    channel_files = {
        "orton": Path("../floodfm_data/examples/purau_point_1575902_5166615_catchment_model/hydrology/channel_mask.tif"),
        "purau": Path("../floodfm_data/examples/purau_point_1579834_5167991_catchment_model/hydrology/channel_mask.tif"),
    }
    for site, case in (("orton", "orton10"), ("purau", "purau5_matched")):
        primary = f"{case}_combined_dense"
        candidates = (f"{case}_fv1_sparse", f"{case}_wet_faces_dense", f"{case}_hancock_dense")
        channel = channel_files[site]
        for candidate in candidates:
            if all((directory / f"{name}.json").exists() for name in (candidate, primary)):
                result = compare_runs(directory=directory, case=case, left_run=candidate,
                                      right_run=primary, thresholds=thresholds,
                                      reference_channel=channel if channel.exists() else None)
                atomic_json(path=directory / f"{candidate}_vs_combined.json", value=result)

    purau_reference = Path("../Overlander/.external/actual_purau_fv1/run_20261101T011449_568400Z")
    purau_peak = purau_reference / "checkpoints/hour_0025.npz"
    for record_path in sorted(directory.glob("purau5_matched_*.json")):
        run = record_path.stem
        if (directory / f"{run}.npz").exists() and purau_peak.exists():
            comparison = compare_purau_reference(directory=directory, run=run, archive=purau_reference,
                peak_checkpoint=purau_peak, channel_path=channel_files["purau"], thresholds=thresholds)
            atomic_json(path=directory / f"{run}_vs_reference.json", value=comparison)
