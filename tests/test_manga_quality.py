"""Unit tests of numerical selection only; no astronomy files required."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

file = Path(__file__).resolve().parents[1] / "src/annular_redshift/manga_quality.py"
spec = importlib.util.spec_from_file_location("standalone_manga_quality", file)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
conf = module.load_selection_config(Path(__file__).resolve().parents[1] / "configs/manga_selection.yaml")


def synthetic_fit(residuals):
    x = np.linspace(-1, 1, len(residuals))
    return {"wavelength_fit": x, "parameters": {"center": 0., "sigma": 1.},
            "diagnostics": {"standardized_residual": np.array(residuals), "reduced_chi_square": 4.29},
            "flags": {"covariance_invalid": False, "parameter_at_bound": False,
                      "fit_window_clipped_by_neighbor": True}}


def test_orientation():
    assert module.orientation_check(.704, conf)["orientation_pass"]
    assert not module.orientation_check(.69, conf)["orientation_pass"]
    assert not module.orientation_check(float("nan"), conf)["orientation_pass"]


def test_accept_core_with_three_outliers_like_sii_6717():
    residuals = [-3.5, -2.4, -1.0, -.1, .2, .9, 1.5, 3.2]
    q = module.gaussian_core_check(synthetic_fit(residuals), conf)
    assert q["gaussian_status"] == "accept"
    assert q["fraction_core_outside_limit"] == .375  # three isolated channels; accepted by core-IQR rule
    assert q["fit_window_clipped_by_neighbor"]


def test_reject_distorted_core():
    q = module.gaussian_core_check(synthetic_fit([-10, -8, -5, 7, 8, 10, 12, 14]), conf)
    assert q["gaussian_status"] == "reject"
    assert q["gaussian_reason"] == "poor_single_gaussian_core"


def test_coverage_and_geometry():
    mask = np.zeros((42, 42), dtype=int)
    mask[19:23, 19:23] = 1
    mask[19:24, 33:38] = 4
    geometry = {"radial_edges_pix": [0., 3., 7., 10., 14.], "epsilon": .2}
    geo = module.spatial_geometry_diagnostic(mask, geometry, conf)
    assert not geo[4]["geometric_pass"]
    spec = SimpleNamespace(wavelength=np.array([6000., 6808., 7000.]),
                           metadata={"n_valid_by_region": {1: [16, 13, 16], 4: [25, 16, 25]},
                                     "bin_mask_original": mask})
    cov1 = module.spectral_coverage_check(1, 6808., spec, conf)
    cov4 = module.spectral_coverage_check(4, 6808., spec, conf)
    assert cov1["valid_pass"] and not cov4["valid_pass"]


def test_psf_nonoverlap():
    mask = np.zeros((30, 30), dtype=int)
    mask[10, 10] = 1
    mask[10, 18] = 4
    good = module.psf_separation_check(mask, 2.42, conf)
    assert good["psf_pass"] and good["min_separation_arcsec"] == 4.0
    poor = module.psf_separation_check(mask, 4.2, conf)
    assert not poor["psf_pass"]
