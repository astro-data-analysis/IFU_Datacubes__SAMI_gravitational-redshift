"""MaNGA quality-aware runner built on the existing SAMI–MaNGA pipeline.

No Gaussian fitter, spectral loader, variance propagator or annulus geometry
is reimplemented here. Rejects lines per annulus, then compares only pairs.
"""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import shift

from .config import load_line_catalog
from .curation import curate_spectrum
from .fitting import fit_emission_line
from .loaders.manga import load_manga_annular_spectra, lsfpost_sigma_at
from .manga_quality import (
    gaussian_core_check, load_selection_config, orientation_check,
    psf_separation_check, spatial_geometry_diagnostic, spectral_coverage_check,
)
from .preparation import prepare_line, predict_line_position
from .redshift import compute_redshift, compute_delta_redshift, compute_delta_velocity
from .results import build_result_row, assemble_results_table
from .uncertainties import summarize_fit_uncertainties


EXCEPTIONS = (ValueError, RuntimeError, KeyError, OSError, np.linalg.LinAlgError)


def _point_psf_fraction(rpsf, mask, x_center, y_center, regions=(1, 3)):
    """Diagnostic ONLY: integral of a centered point-source PSF in each ring."""
    if rpsf is None or rpsf.ndim != 2 or rpsf.shape != mask.shape:
        return dict.fromkeys(regions, float('nan'))
    psf = np.where(np.isfinite(rpsf) & (rpsf > 0), rpsf, 0.0)
    total = psf.sum()
    if total <= 0:
        return dict.fromkeys(regions, float('nan'))
    yy, xx = np.indices(psf.shape)
    yc, xc = (float((yy*psf).sum()/total), float((xx*psf).sum()/total))
    p = shift(psf, (y_center-yc, x_center-xc), order=1, mode="constant", cval=0.0,
              prefilter=False)
    p /= max(p.sum(), 1e-30)
    return {r: float(p[mask == r].sum()) for r in regions}


def measure_manga_quality_cube(
    cube_path, sample_row, *, line_catalog_path, analysis_config_path,
    selection_config_path, arm="red",
):
    """Return (measurements, pairs, coverage, galaxy), never silently drop rejects.

    sample_row must have `plateifu`, `nsa_elpetro_ba`, `nsa_z`.
    Measurements retain original schema and add `selection_*` columns.
    Only `pair_status=keep_line` rows have a *selected* delta_z.
    """
    # The strict historical configuration remains unchanged; new selection YAML is separate.
    from .pipeline import _load_analysis_config

    catalog_path = Path(line_catalog_path).expanduser().resolve()
    analysis_path = Path(analysis_config_path).expanduser().resolve()
    selection_path = Path(selection_config_path).expanduser().resolve()
    cube_path = Path(cube_path).expanduser().resolve()
    catalog = load_line_catalog(catalog_path)
    analysis = _load_analysis_config(analysis_path)
    selection = load_selection_config(selection_path)
    if catalog["wavelength_convention"] != "vacuum":
        raise ValueError("MaNGA LOGCUBE requires a VACUUM line catalogue")
    if arm not in ("red", "blue"):
        raise ValueError("arm must be 'red' or 'blue'")
    plateifu = str(sample_row["plateifu"]).strip()
    orientation = orientation_check(sample_row["nsa_elpetro_ba"], selection)
    group = str(sample_row.get("group", "unknown"))
    galaxy_base = dict(plateifu=plateifu, group=group, **orientation,
                       selection_id=selection["selection_id"], arm=arm,
                       cube_path=str(cube_path),
                       catalog_sha256=sha256(catalog_path.read_bytes()).hexdigest(),
                       analysis_sha256=sha256(analysis_path.read_bytes()).hexdigest(),
                       selection_sha256=sha256(selection_path.read_bytes()).hexdigest())
    if not orientation["orientation_pass"]:
        galaxy = pd.DataFrame([{**galaxy_base, "galaxy_status": "excluded_orientation",
                                "n_lines_kept": 0, "shared_profile_complexity_candidate": False}])
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), galaxy

    z_initial = float(sample_row["nsa_z"])
    if not np.isfinite(z_initial) or z_initial <= -1:
        galaxy = pd.DataFrame([{**galaxy_base, "galaxy_status": "invalid_nsa_z",
                                "n_lines_kept": 0, "shared_profile_complexity_candidate": False}])
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), galaxy
    if not cube_path.is_file():
        galaxy = pd.DataFrame([{**galaxy_base, "galaxy_status": "missing_cube",
                                "n_lines_kept": 0, "shared_profile_complexity_candidate": False}])
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), galaxy

    # Reuses original full-resolution, covariance-aware loader, MASK and binning.
    spectra = load_manga_annular_spectra(cube_path, z_initial=z_initial, arm=arm)
    spectra = {r: curate_spectrum(spectra[r]) for r in (1, 3)}
    mask = np.asarray(spectra[1].metadata["bin_mask_original"])
    geometry = spectra[1].metadata["annulus_geometry"]
    geometry_by_ring = spatial_geometry_diagnostic(mask, geometry, selection)
    with fits.open(cube_path, memmap=True) as hdul:
        header = hdul[0].header
        fwhm_key = "RFWHM" if arm == "red" else "GFWHM"
        fwhm = header.get(fwhm_key)
        rpsf_key = "RPSF" if arm == "red" else "GPSF"
        rpsf = np.asarray(hdul[rpsf_key].data, dtype=float) if rpsf_key in hdul else None
    psf = psf_separation_check(mask, fwhm, selection)
    psf_fractions = _point_psf_fraction(rpsf, mask, geometry["x_center"], geometry["y_center"])

    requested = analysis.get("line_ids") or list(catalog["lines"])
    ids = [line for line in requested if catalog["lines"][line]["enabled"]
           and catalog["lines"][line]["preferred_arm"] == arm]
    measured = []
    pair_rows = []
    coverage_rows = []
    details_by_line = {}
    for line_id in ids:
        details_by_line[line_id] = {}
        for region in (1, 3):
            spectrum = spectra[region]
            detail = {"line_id": line_id, "annulus": region, "fit": None,
                      "redshift": None, "fit_uncertainties": None, "failure_stage": "",
                      "failure_reason": ""}
            try:
                expected = predict_line_position(spectrum, catalog, line_id)
                coverage = spectral_coverage_check(region, expected, spectrum, selection)
            except EXCEPTIONS as exc:
                coverage = {"annulus": region, "valid_pass": False,
                            "valid_reason": "coverage_unavailable", "coverage_error": str(exc)}
            geom = geometry_by_ring[region]
            # Geometric coverage remains diagnostic; SAMI annuli are unchanged.
            spatial_pass = bool(
                coverage["valid_pass"] and psf["psf_pass"]
            )
            reasons = [
                r for r in (coverage["valid_reason"], psf["psf_reason"]) if r
            ]
            detail["spatial_pass"] = spatial_pass
            detail["spatial_reason"] = ";".join(reasons)
            coverage_rows.append({"plateifu": plateifu, "line_id": line_id,
                                  **geom, **coverage, **psf,
                                  "point_psf_fraction": psf_fractions[region],
                                  "spatial_pass": spatial_pass,
                                  "spatial_reason": detail["spatial_reason"]})
            # Keep the science fit for auditing even if a spatial criterion excludes it.
            stage = "preparation"
            try:
                prepared = prepare_line(spectrum, catalog, line_id,
                                        instrumental_sigma_angstrom=lsfpost_sigma_at(
                                            spectrum, predict_line_position(spectrum, catalog, line_id)),
                                        **analysis["preparation"])
                stage = "fitting"
                fit = fit_emission_line(spectrum, prepared, **analysis["fitting"])
                detail["fit"] = fit
                detail["gaussian"] = gaussian_core_check(fit, selection)
                stage = "fit_uncertainties"
                detail["fit_uncertainties"] = summarize_fit_uncertainties(fit)
                stage = "redshift"
                detail["redshift"] = compute_redshift(fit, catalog)
            except EXCEPTIONS as exc:
                detail["failure_stage"], detail["failure_reason"] = stage, str(exc)
                if "gaussian" not in detail:
                    detail["gaussian"] = gaussian_core_check(None, selection)
                    detail["gaussian"]["gaussian_reason"] = f"{stage}: {exc}"
            gauss = detail["gaussian"]
            if not spatial_pass:
                state, reason = "reject", "spatial:"+detail["spatial_reason"]
            elif detail["failure_stage"]:
                state, reason = "fit_failed", f"{detail['failure_stage']}: {detail['failure_reason']}"
            else:
                state, reason = gauss["gaussian_status"], gauss["gaussian_reason"]
            detail["selection_status"], detail["selection_reason"] = state, reason
            details_by_line[line_id][region] = detail

        d1, d3 = details_by_line[line_id][1], details_by_line[line_id][3]
        if all(d["selection_status"] == "accept" for d in (d1, d3)):
            pair_status, pair_reason = "keep_line", ""
        elif any(d["selection_status"] in ("reject", "fit_failed") for d in (d1, d3)):
            pair_status, pair_reason = "exclude_line", ";".join(
                f"annulus_{r}:{details_by_line[line_id][r]['selection_reason']}"
                for r in (1, 3) if details_by_line[line_id][r]["selection_reason"])
        else:
            pair_status, pair_reason = "pending_review", "insufficient_gaussian_core_channels"
        comparison = velocity = None
        if pair_status == "keep_line":
            try:
                comparison = compute_delta_redshift(d1["redshift"], d3["redshift"])
                velocity = compute_delta_velocity(comparison["delta_z"], comparison["delta_z_error_fit"], z_initial)
            except EXCEPTIONS as exc:
                pair_status, pair_reason = "exclude_line", f"comparison_failure: {exc}"
                comparison = velocity = None
        pair_rows.append({"plateifu": plateifu, "line_id": line_id,
                          "annulus_1_decision": d1["selection_status"],
                          "annulus_3_decision": d3["selection_status"],
                          "pair_status": pair_status, "pair_reason": pair_reason,
                          "selected_delta_z": comparison["delta_z"] if comparison else np.nan,
                          "selected_delta_z_error_fit": comparison["delta_z_error_fit"] if comparison else np.nan,
                          "selected_delta_v_km_s": velocity["delta_v_km_s"] if velocity else np.nan})
        for region, detail in ((1, d1), (3, d3)):
            # build_result_row retains all original fit uncertainties and fields.
            note = None
            if region == 1 and comparison is None:
                note = pair_reason or "not_selected"
            original = build_result_row(
                galaxy_id=spectra[region].galaxy_id or plateifu,
                region_id=region, line_id=line_id, catalog_id=catalog["catalog_id"], arm=arm,
                fit=detail["fit"], redshift=detail["redshift"],
                fit_uncertainties=detail["fit_uncertainties"],
                failure_stage=detail["failure_stage"] or None,
                failure_reason=detail["failure_reason"] or None,
                comparison=comparison if region == 1 else None,
                velocity=velocity if region == 1 else None,
                comparison_failure_reason=note,
            )
            measured.append((original, {
                "plateifu": plateifu,
                "selection_status": detail["selection_status"],
                "selection_reason": detail["selection_reason"],
                "spatial_pass": detail["spatial_pass"],
                "spatial_reason": detail["spatial_reason"],
                **{("core_" + k): v for k, v in detail["gaussian"].items()},
            }))

    base = assemble_results_table([r for r, _ in measured])
    # Positional join follows the exact rows just assembled; does not modify base schema.
    extras = pd.DataFrame([d for _, d in measured])
    measurements = pd.concat([base.reset_index(drop=True), extras.reset_index(drop=True)], axis=1)
    pairs = pd.DataFrame(pair_rows)
    coverage = pd.DataFrame(coverage_rows)
    reject_counts = {r: sum(details_by_line[l][r]["gaussian"]["gaussian_status"] == "reject"
                            for l in ids) for r in (1, 3)}
    shared = any(n >= selection["single_gaussian"]["shared_complexity_min_rejected_lines"]
                 for n in reject_counts.values())
    n_kept = int((pairs["pair_status"] == "keep_line").sum()) if len(pairs) else 0
    galaxy = pd.DataFrame([{**galaxy_base, **psf,
                            "point_psf_fraction_annulus_3": psf_fractions[3],
                            "annulus_1_geometric_fraction_approx": geometry_by_ring[1]["geometric_fraction_approx"],
                            "annulus_3_geometric_fraction_approx": geometry_by_ring[3]["geometric_fraction_approx"],
                            "n_lines_kept": n_kept,
                            "n_gaussian_rejected_annulus_1": reject_counts[1],
                            "n_gaussian_rejected_annulus_3": reject_counts[3],
                            "shared_profile_complexity_candidate": shared,
                            "galaxy_status": "has_usable_lines" if n_kept else "no_usable_lines"}])
    measurements.attrs.update({"selection_config": selection,
                               "catalog_path": str(catalog_path), "analysis_path": str(analysis_path),
                               "cube_path": str(cube_path)})
    return measurements, pairs, coverage, galaxy


def measure_manga_quality_sample(sample, data_dir, *, line_catalog_path,
                                 analysis_config_path, selection_config_path,
                                 arm="red", only_group="LINER"):
    """Batch wrapper. Missing cubes and excluded orientations remain in output."""
    if isinstance(sample, (str, Path)):
        sample = pd.read_csv(sample)
    sample = sample.copy()
    sample.columns = sample.columns.str.strip().str.lower()
    sample["plateifu"] = sample["plateifu"].astype(str).str.strip()
    if only_group is not None:
        sample = sample.loc[sample["group"].astype(str).str.upper() == only_group.upper()].copy()
    if sample["plateifu"].duplicated().any():
        raise ValueError("Duplicate plateifu entries in sample")
    all_tables = [[], [], [], []]
    data_dir = Path(data_dir)
    for _, row in sample.iterrows():
        plateifu = row["plateifu"]
        cube = data_dir / f"manga-{plateifu}-LOGCUBE.fits.gz"
        try:
            tables = measure_manga_quality_cube(
                cube, row, line_catalog_path=line_catalog_path,
                analysis_config_path=analysis_config_path,
                selection_config_path=selection_config_path, arm=arm)
        except EXCEPTIONS as exc:
            # Preserve failures by galaxy for resumption, instead of silently dropping.
            tables = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
                      pd.DataFrame([{"plateifu": plateifu, "galaxy_status": "processing_failed",
                                     "failure_reason": f"{type(exc).__name__}: {exc}", "n_lines_kept": 0}]))
        for dst, src in zip(all_tables, tables):
            if len(src):
                dst.append(src)
    return tuple(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
                 for parts in all_tables)
