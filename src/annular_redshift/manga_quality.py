"""MaNGA selection diagnostics, separate from the original fits and variances.

The thresholds are deliberately explicit, adjustable implementation decisions;
Padilla et al. did not publish numerical residual/coverage/PSF cuts.
"""

from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.distance import cdist


def load_selection_config(path):
    """Read/configure selection without changing the strict historical analysis YAML."""
    with Path(path).open(encoding="utf8") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict) or cfg.get("schema_version") != 1:
        raise ValueError("Invalid manga_selection.yaml schema_version")
    required = {"schema_version", "selection_id", "orientation", "radial_coverage", "psf", "single_gaussian"}
    if set(cfg) != required:
        raise ValueError(f"Selection YAML fields must be {sorted(required)}")
    def frac(x, name):
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x) or not 0 <= x <= 1:
            raise ValueError(f"{name} must be a finite fraction within [0, 1]")
    frac(cfg["orientation"]["min_ba"], "orientation.min_ba")
    for key in ("min_valid_fraction_by_annulus", "min_geometric_fraction_by_annulus"):
        cut = cfg["radial_coverage"][key]
        if not isinstance(cut, dict) or set(map(int, cut)) != {1, 3}:
            raise ValueError(f"{key} must define annuli 1 and 3")
        for k, value in cut.items():
            frac(value, f"{key}.{k}")
        cfg["radial_coverage"][key] = {int(k): float(v) for k, v in cut.items()}
    separation = cfg["psf"]["min_separation_fwhm"]
    if isinstance(separation, bool) or not isinstance(separation, (int, float)) or not np.isfinite(separation) or separation <= 0:
        raise ValueError("min_separation_fwhm must be positive")
    gauss = cfg["single_gaussian"]
    for k in ("core_half_width_sigma", "residual_quantile_limit"):
        v = gauss[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0:
            raise ValueError(f"single_gaussian.{k} must be positive")
    for k in ("min_core_channels", "shared_complexity_min_rejected_lines"):
        v = gauss[k]
        if type(v) is not int or v < 1:
            raise ValueError(f"single_gaussian.{k} must be a positive integer")
    for k in ("reject_covariance_invalid", "reject_parameter_at_bound"):
        if type(gauss[k]) is not bool:
            raise ValueError(f"single_gaussian.{k} must be boolean")
    return cfg


def orientation_check(ba, cfg):
    """Require b/a >= threshold; invalid/missing values are not silently accepted."""
    try:
        val = float(ba)
    except (TypeError, ValueError):
        val = float("nan")
    if not np.isfinite(val) or not 0 < val <= 1:
        return {"ba": val, "orientation_pass": False, "orientation_reason": "invalid_or_missing_ba"}
    accepted = bool(val >= cfg["orientation"]["min_ba"])
    return {"ba": val, "orientation_pass": accepted,
            "orientation_reason": "" if accepted else "ba_below_minimum"}


def spatial_geometry_diagnostic(bin_mask, geometry, cfg):
    """Geometry and nominal-area coverage using the EXACT existing bin_mask.

    Nominal area is an approximation from the measured ellipses, *not* a new
    segmentation or a claim of exactly measured footprint completeness.
    """
    mask = np.asarray(bin_mask)
    edges = np.asarray(geometry["radial_edges_pix"], dtype=float)
    q = 1.0 - float(geometry["epsilon"])
    if mask.ndim != 2 or not 0 < q <= 1 or len(edges) < 5:
        raise ValueError("Invalid original MaNGA annulus geometry")
    results = {}
    for ring in (1, 3):
        n = int(np.sum(mask == ring))
        a = float(np.pi * q * (edges[ring]**2 - edges[ring-1]**2))
        frac = float(min(1., n/a)) if a > 0 else float("nan")
        min_fraction = cfg["radial_coverage"]["min_geometric_fraction_by_annulus"][ring]
        passed = bool(np.isfinite(frac) and frac >= min_fraction)
        results[ring] = {"annulus": ring, "n_spaxels_assigned": n,
                         "nominal_elliptical_area_pix2": a,
                         "geometric_fraction_approx": frac,
                         "geometric_pass": passed,
                         "geometric_reason": "" if passed else "incomplete_elliptical_footprint"}
    return results


def spectral_coverage_check(region, wavelength, spectrum, cfg):
    """Fraction of original annulus spaxels usable at nearest line wavelength."""
    counts = np.asarray(spectrum.metadata["n_valid_by_region"][region])
    w = np.asarray(spectrum.wavelength, dtype=float)
    if counts.shape != w.shape:
        raise ValueError("Loader n_valid array does not match wavelength grid")
    index = int(np.argmin(np.abs(w - wavelength)))
    n = int((np.asarray(spectrum.metadata["bin_mask_original"]) == region).sum())
    n_valid = int(counts[index])
    fraction = float(n_valid/n) if n else float("nan")
    minimum = cfg["radial_coverage"]["min_valid_fraction_by_annulus"][region]
    passed = bool(np.isfinite(fraction) and fraction >= minimum)
    return {"annulus": region, "coverage_wavelength_A": float(w[index]),
            "n_spaxels_assigned": n, "n_valid_at_line": n_valid,
            "valid_fraction_at_line": fraction, "valid_pass": passed,
            "valid_reason": "" if passed else "insufficient_valid_spaxels_at_line"}


def psf_separation_check(bin_mask, fwhm_arcsec, cfg, *, pixel_scale_arcsec=0.5, outer_region=3):
    """Require nearest centers of annular pixels >= factor * FWHM.

    The nonoverlap of two FWHM disks is an *operational* screening choice.
    It does not prove zero PSF-wing or extended-source cross contamination.
    """
    central = np.argwhere(np.asarray(bin_mask) == 1)
    outer = np.argwhere(np.asarray(bin_mask) == outer_region)
    try:
        fwhm = float(fwhm_arcsec)
    except (TypeError, ValueError):
        fwhm = float("nan")
    if central.size == 0 or outer.size == 0 or not np.isfinite(fwhm) or fwhm <= 0:
        return {"psf_pass": False, "psf_reason": "missing_annulus_or_invalid_psf",
                "psf_fwhm_arcsec": fwhm, "min_separation_arcsec": float("nan"),
                "separation_in_fwhm": float("nan")}
    min_sep = float(cdist(central, outer).min()*pixel_scale_arcsec)
    ratio = min_sep/fwhm
    passed = bool(ratio >= cfg["psf"]["min_separation_fwhm"])
    return {"psf_pass": passed, "psf_reason": "" if passed else "psf_fwhm_regions_overlap",
            "psf_fwhm_arcsec": fwhm, "min_separation_arcsec": min_sep,
            "separation_in_fwhm": ratio}


def gaussian_core_check(fit, cfg):
    """Test the central interquartile box, allowing isolated wing/outlier values.

    A neighbor-clipped fitting window alone is NOT a rejection.
    The complete fit (and the fitted center) is preserved; nothing is refit.
    """
    if fit is None:
        return {"gaussian_status": "fit_failed", "gaussian_reason": "fit_not_available"}
    gauss = cfg["single_gaussian"]
    flags = fit["flags"]
    if gauss["reject_covariance_invalid"] and flags["covariance_invalid"]:
        return {"gaussian_status": "reject", "gaussian_reason": "covariance_invalid"}
    if gauss["reject_parameter_at_bound"] and flags["parameter_at_bound"]:
        return {"gaussian_status": "reject", "gaussian_reason": "parameter_at_bound"}
    wave = np.asarray(fit["wavelength_fit"], dtype=float)
    residual = np.asarray(fit["diagnostics"]["standardized_residual"], dtype=float)
    mu = float(fit["parameters"]["center"])
    sigma = float(fit["parameters"]["sigma"])
    if wave.shape != residual.shape or sigma <= 0 or not np.isfinite(sigma):
        return {"gaussian_status": "review", "gaussian_reason": "invalid_residual_arrays"}
    core = np.isfinite(residual) & (np.abs(wave - mu) <= gauss["core_half_width_sigma"]*sigma)
    wing = np.isfinite(residual) & ~core
    rc = residual[core]
    rw = residual[wing]
    result = {"n_core": int(rc.size), "n_wing": int(rw.size),
              "q25": float("nan"), "median": float("nan"), "q75": float("nan"),
              "fraction_core_outside_limit": float("nan"),
              "fraction_wing_outside_limit": (float(np.mean(np.abs(rw) > gauss["residual_quantile_limit"]))
                                             if rw.size else float("nan")),
              "chi2_red": float(fit["diagnostics"]["reduced_chi_square"]),
              "fit_window_clipped_by_neighbor": bool(flags["fit_window_clipped_by_neighbor"])}
    if len(rc) < gauss["min_core_channels"]:
        result.update(gaussian_status="review", gaussian_reason="insufficient_core_channels")
        return result
    q25, med, q75 = map(float, np.percentile(rc, [25, 50, 75]))
    lim = float(gauss["residual_quantile_limit"])
    accepted = q25 >= -lim and q75 <= lim
    result.update(q25=q25, median=med, q75=q75,
                  fraction_core_outside_limit=float(np.mean(np.abs(rc) > lim)),
                  gaussian_status="accept" if accepted else "reject",
                  gaussian_reason="" if accepted else "poor_single_gaussian_core")
    return result
