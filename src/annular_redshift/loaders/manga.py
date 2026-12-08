"""MaNGA DR17 LOGCUBE -> existing annular_redshift data models.

Put at ``src/annular_redshift/loaders/manga.py``.

Input: one ORIGINAL MaNGA DRP LOGCUBE (not a DAP model cube).
Geometry: existing build_sami_style_annuli(), unchanged from the notebook.
Flux: arithmetic MEAN over valid spaxels in each annulus, per wavelength.
Variance: 1/N^2 * sum_ij rho_ij sigma_i sigma_j, using griz CORREL tables.

This module does NOT fit line centroids, alter wavelength coordinates, or
propagate *spectral* covariance. It does not infer correlation between the
redshift fit parameters from the flux covariance between annuli.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from scipy import sparse

from ..data_models import AnnularCube, Spectrum
from ..manga_binning import build_sami_style_annuli

BANDS = ("GCORREL", "RCORREL", "ICORREL", "ZCORREL")
REGIONS = (1, 3)
BLUE_WINDOW = (3650.0, 5800.0)


@dataclass
class _Annuli:
    wavelength: np.ndarray
    flux: dict[int, np.ndarray]
    variance: dict[int, np.ndarray]
    n_valid: dict[int, np.ndarray]
    original_bin_mask: np.ndarray
    covariance_13: np.ndarray
    correlation_13: np.ndarray
    metadata: dict[str, Any]
    galaxy_id: str | None
    z_initial: float | None
    arm: str | None
    flux_unit: str | None


def lsfpost_sigma_at(spectrum: Spectrum, expected_wavelength: float) -> float:
    """Representative post-pixel MaNGA LSF sigma [Angstrom] at a line.

    Read the median of the *valid contributing* spaxels at the nearest
    LOGCUBE wavelength channel from Spectrum metadata. This is a robust
    preparation/bound-setting approximation, NOT the exact effective LSF
    of a summed emission line and NOT a convolution/deconvolution model.
    Fail rather than silently falling back to a constant resolution.
    """
    if not np.isfinite(expected_wavelength):
        raise ValueError("Expected wavelength must be finite for LSFPOST lookup")
    wave = np.asarray(spectrum.wavelength, dtype=float)
    med = np.asarray(spectrum.metadata.get("lsfpost_sigma_median_A"), dtype=float)
    n = np.asarray(spectrum.metadata.get("lsfpost_n_valid"))
    if wave.ndim != 1 or med.shape != wave.shape or n.shape != wave.shape:
        raise ValueError("Missing/inconsistent MaNGA LSFPOST metadata")
    if not wave[0] <= expected_wavelength <= wave[-1]:
        raise ValueError("Emission line is outside the LOGCUBE wavelength range")
    idx = int(np.argmin(np.abs(wave - expected_wavelength)))
    sigma = float(med[idx])
    if not np.isfinite(sigma) or sigma <= 0 or n[idx] < 1:
        raise ValueError("No valid LSFPOST measurement near the expected line")
    return sigma


def _read_correlation(hdul: fits.HDUList, ext: str, shape: tuple[int, int]) -> tuple[sparse.csr_matrix, float]:
    """Reconstruct symmetric spatial R from MaNGA's (x,y) table indices.

    The FITS table sometimes records both directions of a pair. Aggregate
    duplicated entries by their MEAN rather than accidentally summing them.
    The zero entries absent from the sparse table are zero *in this model*.
    """
    ny, nx = shape
    data = hdul[ext].data
    if data is None:
        raise ValueError(f"{ext} has no correlation table")
    x1 = np.asarray(data["INDXI_C1"], dtype=np.int64)
    y1 = np.asarray(data["INDXI_C2"], dtype=np.int64)
    x2 = np.asarray(data["INDXJ_C1"], dtype=np.int64)
    y2 = np.asarray(data["INDXJ_C2"], dtype=np.int64)
    rho = np.asarray(data["RHOIJ"], dtype=float)
    if (not np.all(np.isfinite(rho)) or np.any(np.abs(rho) > 1.001)
            or np.any((x1 < 0) | (x1 >= nx) | (x2 < 0) | (x2 >= nx))
            or np.any((y1 < 0) | (y1 >= ny) | (y2 < 0) | (y2 >= ny))):
        raise ValueError(f"Invalid spatial correlation entries in {ext}")

    # The LOGCUBE image is indexed [lambda, y, x], unlike the FITS table.
    i = y1 * nx + x1
    j = y2 * nx + x2
    lo = np.minimum(i, j)
    hi = np.maximum(i, j)
    size = ny * nx
    shape2 = (size, size)
    summed = sparse.coo_matrix((rho, (lo, hi)), shape=shape2).tocsr()
    counts = sparse.coo_matrix((np.ones_like(rho), (lo, hi)), shape=shape2).tocsr()
    counts.data = 1.0 / counts.data
    upper = summed.multiply(counts).tocsr()
    R = (upper + upper.T - sparse.diags(upper.diagonal())).tocsr()
    R.setdiag(1.0)  # every spaxel's own noise is perfectly correlated
    R.eliminate_zeros()
    bbwave = float(hdul[ext].header["BBWAVE"])
    if not np.isfinite(bbwave):
        raise ValueError(f"Invalid BBWAVE for {ext}")
    return R, bbwave


def _galaxy_id(path: Path, header: fits.Header) -> str | None:
    # PLATEIFU identifies an observation, unlike MANGAID which can repeat.
    name = header.get("PLATEIFU")
    if name is not None and str(name).strip():
        return str(name).strip()
    match = re.search(r"manga-(\d+-\d+)-(?:LOG|LIN)CUBE", path.name, re.I)
    return match.group(1) if match else None


def _read_products(path: str | Path, *, z_initial: float | None,
                   arm: str | None, blue_window: tuple[float, float], regions=REGIONS) -> _Annuli:
    path = Path(path).expanduser()
    if arm not in (None, "red", "blue"):
        raise ValueError("arm must be 'red', 'blue' or None")
    if z_initial is not None and (not np.isfinite(z_initial) or z_initial <= -1):
        raise ValueError("z_initial must be finite and > -1")
    if not (len(blue_window) == 2 and np.all(np.isfinite(blue_window))
            and blue_window[0] < blue_window[1]):
        raise ValueError("blue_window must be a finite increasing pair")

    with fits.open(path, memmap=True) as hdul:
        wave = np.array(hdul["WAVE"].data, dtype=float, copy=True)
        header = hdul[0].header.copy()
        flux_hdu = hdul["FLUX"]
        spatial_shape = tuple(flux_hdu.data.shape[1:])
        if (wave.ndim != 1 or not np.all(np.isfinite(wave))
                or not np.all(np.diff(wave) > 0)
                or flux_hdu.data.ndim != 3
                or hdul["IVAR"].data.shape != flux_hdu.data.shape
                or hdul["MASK"].data.shape != flux_hdu.data.shape
                or wave.size != flux_hdu.data.shape[0]):
            raise ValueError("Inconsistent WAVE/FLUX/IVAR/MASK dimensions")

        # SAME blue-image construction as onecube_annuls_matrix_study.ipynb.
        blue = (wave >= blue_window[0]) & (wave <= blue_window[1])
        if not np.any(blue):
            raise ValueError("No blue wavelengths available to build annuli")
        blue_flux = np.asarray(flux_hdu.data[blue], dtype=float)
        blue_ivar = np.asarray(hdul["IVAR"].data[blue], dtype=float)
        blue_mask = np.asarray(hdul["MASK"].data[blue])
        valid_blue = (np.isfinite(blue_flux) & np.isfinite(blue_ivar)
                      & (blue_ivar > 0) & (blue_mask == 0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            blue_image = np.nanmedian(np.where(valid_blue, blue_flux, np.nan), axis=0)
        del blue_flux, blue_ivar, blue_mask, valid_blue
        if not np.any(np.isfinite(blue_image)):
            raise ValueError("No usable blue-image pixels")

        geometry = build_sami_style_annuli(blue_image)
        bin_mask = np.asarray(geometry.bin_mask, dtype=int).copy()
        if bin_mask.shape != spatial_shape:
            raise ValueError("Annulus map shape disagrees with the MaNGA cube")
        if regions == REGIONS and any(not np.any(bin_mask == r) for r in regions):
            raise ValueError("The requested annuli (1, 3) are not both present")

        selection = np.isin(bin_mask, regions)
        selected_flat = np.flatnonzero(selection.ravel(order="C"))
        labels = bin_mask.ravel(order="C")[selected_flat]
        flux_pix = np.asarray(flux_hdu.data[:, selection], dtype=float)
        ivar_pix = np.asarray(hdul["IVAR"].data[:, selection], dtype=float)
        mask_pix = np.asarray(hdul["MASK"].data[:, selection])
        valid = (np.isfinite(flux_pix) & np.isfinite(ivar_pix)
                 & (ivar_pix > 0) & (mask_pix == 0))
        del mask_pix

        # The DR17 LSFPOST extension gives post-pixel Gaussian sigma [Angstrom]
        # for every wavelength and spaxel. Retain one *representative* value
        # per annulus/channel from those spaxels that enter the flux average.
        # This does not construct a flux-weighted effective line profile.
        if "LSFPOST" not in hdul or hdul["LSFPOST"].data.shape != flux_hdu.data.shape:
            raise ValueError("MaNGA LOGCUBE is missing a compatible LSFPOST extension")
        lsf_pix = np.asarray(hdul["LSFPOST"].data[:, selection], dtype=float)
        lsf_by_ring = {}
        for region in regions:
            use = valid & (labels[None, :] == region) & np.isfinite(lsf_pix) & (lsf_pix > 0)
            n_lsf = np.sum(use, axis=1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med_lsf = np.nanmedian(np.where(use, lsf_pix, np.nan), axis=1)
            med_lsf[n_lsf == 0] = np.nan
            lsf_by_ring[region] = (med_lsf, n_lsf)
        del lsf_pix

        n_valid, mean_flux, weighted_sigmas = {}, {}, {}
        sigma_pix = np.divide(1.0, np.sqrt(np.maximum(ivar_pix, 0)),
                              out=np.zeros_like(ivar_pix), where=valid)
        safe_flux = np.where(valid, flux_pix, 0.0)
        for region in regions:
            active = valid & (labels[None, :] == region)
            n = active.sum(axis=1)
            w = np.divide(active.astype(float), n[:, None],
                          out=np.zeros_like(flux_pix), where=(n[:, None] > 0))
            f = np.sum(w * safe_flux, axis=1)
            f[n == 0] = np.nan
            n_valid[region] = n
            mean_flux[region] = f
            weighted_sigmas[region] = (w[:, labels == region] * sigma_pix[:, labels == region]).T  # [spaxel, wave]
        del safe_flux, sigma_pix, flux_pix, ivar_pix, valid

        v1, v3 = weighted_sigmas[1], weighted_sigmas[3]
        anchors = []
        nonzero_cross = {}
        for ext in BANDS:
            full_R, bbwave = _read_correlation(hdul, ext, spatial_shape)
            R = full_R[selected_flat][:, selected_flat].tocsr()
            del full_R
            sub1 = np.flatnonzero(labels == 1)
            sub3 = np.flatnonzero(labels == 3)
            nonzero_cross[ext] = int(R[sub1][:, sub3].nnz)
            variances = []
            for region in regions:
                ix = np.flatnonzero(labels == region)
                v = weighted_sigmas[region]
                variances.append(np.einsum("ij,ij->j", v, R[ix][:, ix] @ v))
            cov = np.einsum("ij,ij->j", v1, R[sub1][:, sub3] @ v3)
            anchors.append((bbwave, np.stack([*variances, cov], axis=-1)))
        anchors.sort(key=lambda item: item[0])
        band_waves = np.array([a[0] for a in anchors])
        if np.any(np.diff(band_waves) <= 0):
            raise ValueError("Non-increasing CORREL anchor wavelengths")
        anchor_cov = np.stack([a[1] for a in anchors])  # [band,wave,component]

        # Same wavelength interpolation as the validated notebook.
        hi = np.clip(np.searchsorted(band_waves, wave, side="right"),
                     1, len(band_waves) - 1)
        lo = hi - 1
        a = np.clip((wave - band_waves[lo]) / (band_waves[hi] - band_waves[lo]),
                    0.0, 1.0)
        indices = np.arange(wave.size)
        combined = ((1.0 - a[:, None]) * anchor_cov[lo, indices]
                    + a[:, None] * anchor_cov[hi, indices])
        cov13 = combined[:, -1]
        for region, var in zip(regions, combined.T):
            if np.any(var < -1e-9):
                raise ValueError("Negative propagated variance")
            variance = np.array(var, copy=True)
            variance[n_valid[region] == 0] = np.nan
            # Zero variance cannot form a finite least-squares weight.
            variance[n_valid[region] > 0] = np.where(
                variance[n_valid[region] > 0] > 0,
                variance[n_valid[region] > 0], np.nan)
            weighted_sigmas[region] = variance

        den = np.sqrt(weighted_sigmas[1] * weighted_sigmas[3])
        rho13 = np.divide(cov13, den, out=np.full(wave.shape, np.nan),
                          where=(den > 0))
        if np.any(np.abs(rho13[np.isfinite(rho13)]) > 1.001):
            raise ValueError("Inter-annulus noise correlation exceeds unity")

        if z_initial is None and "NSA_Z" in header:
            z_try = float(header["NSA_Z"])
            if np.isfinite(z_try) and z_try > -1:
                z_initial = z_try
        meta = {
            "survey": "MaNGA", "product": "DRP LOGCUBE",
            "source_path": str(path.resolve()),
            "flux_extraction": "arithmetic mean of valid spaxels per channel",
            "validity": "finite FLUX, finite IVAR > 0, MASK == 0",
            "variance_method": "griz sparse spatial CORREL, linear wavelength interpolation",
            "spectral_covariance_included": False,
            "spatial_correlations_between_1_and_3": nonzero_cross,
            "covariance_13_flux": cov13.copy(),
            "rho_13_flux": rho13.copy(),
            "annulus_geometry": {
                "x_center": float(geometry.x_center),
                "y_center": float(geometry.y_center),
                "position_angle_image_deg": float(geometry.pa_image_deg),
                "epsilon": float(geometry.epsilon),
                "radial_edges_pix": np.asarray(geometry.edges_pix).tolist(),
                "n_spaxels_per_annulus": np.asarray(geometry.n_spaxels).tolist(),
            },
            "original_spatial_shape": spatial_shape,
            "bin_mask_original": bin_mask,
            "n_valid_by_region": {k: v.copy() for k, v in n_valid.items()},
            "lsfpost_source": "DR17 LOGCUBE LSFPOST; post-pixel sigma in Angstrom",
            "lsfpost_definition": "median of valid contributing spaxels per wavelength/annulus; approximation for fitting bounds, not a convolution",
            "lsfpost_sigma_median_A_by_region": {r: lsf_by_ring[r][0].copy() for r in regions},
            "lsfpost_n_valid_by_region": {r: lsf_by_ring[r][1].copy() for r in regions},
        }
        return _Annuli(
            wavelength=wave, flux=mean_flux,
            variance=weighted_sigmas,
            n_valid=n_valid, original_bin_mask=bin_mask,
            covariance_13=cov13, correlation_13=rho13, metadata=meta,
            galaxy_id=_galaxy_id(path, header), z_initial=z_initial, arm=arm,
            flux_unit=flux_hdu.header.get("BUNIT"),
        )


def load_manga_annular_spectra(
    path: str | Path, *, z_initial: float | None = None,
    arm: str | None = None, blue_window: tuple[float, float] = BLUE_WINDOW,
    all_annuli: bool = False,
) -> dict[int, Spectrum]:
    """Return {1: Spectrum, 3: Spectrum} with covariance-corrected variances.

    Memory-efficient API: use this if integrating MaNGA directly into the
    pipeline's fitting stage (without extracting repeated SAMI-like spaxels).
    MaNGA wavelengths are vacuum, in Angstrom. The line catalogue MUST use
    matching rest-wavelength convention; no conversion is applied here.

    An optional z_initial can be given explicitly. If absent, try NSA_Z from
    the DRP header, otherwise keep None rather than inventing a redshift.
    """
    regions = (1, 2, 3, 4, 5) if all_annuli else REGIONS
    annuli = _read_products(path, z_initial=z_initial,
                            arm=arm, blue_window=blue_window, regions=regions)
    out = {}
    for region in regions:
        meta = dict(annuli.metadata)
        meta["n_valid_spaxels"] = annuli.n_valid[region].copy()
        meta["lsfpost_sigma_median_A"] = annuli.metadata["lsfpost_sigma_median_A_by_region"][region].copy()
        meta["lsfpost_n_valid"] = annuli.metadata["lsfpost_n_valid_by_region"][region].copy()
        meta["extraction"] = {"method": "MaNGA_spaxel_mean_with_spatial_covariance",
                              "region_id": region,
                              "n_spaxels": int((annuli.original_bin_mask == region).sum())}
        out[region] = Spectrum(
            wavelength=annuli.wavelength.copy(),
            flux=annuli.flux[region].copy(),
            variance=annuli.variance[region].copy(),
            region_id=region, wavelength_unit="Angstrom",
            flux_unit=annuli.flux_unit,
            z_initial=annuli.z_initial,
            galaxy_id=annuli.galaxy_id, arm=annuli.arm,
            wavelength_convention="vacuum", spectral_frame="heliocentric",
            mask=None, metadata=meta,
        )
    return out


def load_manga_annular_cube(
    path: str | Path, *, z_initial: float | None = None,
    arm: str | None = None, blue_window: tuple[float, float] = BLUE_WINDOW,
) -> AnnularCube:
    """Return a SAMI-style PRE-BINNED AnnularCube for the existing extractor.

    Each selected ring is filled with its SAME 1D mean spectrum and its SAME
    covariance-corrected variance, following the existing SAMI representation.
    ONLY regions 1 and 3 are populated; other labels become zero (unassigned).
    Spatial coordinates are cropped to their bounding rectangle to save RAM;
    metadata records both the original mask and crop offset.

    The returned ``cube.flux`` is NOT the original MaNGA spaxel-level cube.
    In particular, ``extract_annular_spectrum()`` must just take one repeated
    representative spectrum; it MUST NOT average these values again or divide
    the already propagated variance by the number of ring spaxels.
    """
    annuli = _read_products(path, z_initial=z_initial,
                            arm=arm, blue_window=blue_window)
    selected = np.isin(annuli.original_bin_mask, REGIONS)
    coords = np.argwhere(selected)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    mask = annuli.original_bin_mask[y0:y1, x0:x1].copy()
    mask[~np.isin(mask, REGIONS)] = 0
    nwave = annuli.wavelength.size
    shape = (nwave, *mask.shape)
    flux = np.full(shape, np.nan, dtype=np.float32)
    variance = np.full(shape, np.nan, dtype=np.float32)
    for region in REGIONS:
        is_region = mask == region
        flux[:, is_region] = annuli.flux[region][:, None].astype(np.float32)
        variance[:, is_region] = annuli.variance[region][:, None].astype(np.float32)
    metadata = dict(annuli.metadata)
    metadata["spatial_crop_yx"] = (int(y0), int(y1), int(x0), int(x1))
    metadata["prebinned_regions"] = REGIONS
    return AnnularCube(
        flux=flux, variance=variance,
        wavelength=annuli.wavelength.copy(),
        bin_mask=mask,
        wavelength_unit="Angstrom", flux_unit=annuli.flux_unit,
        z_initial=annuli.z_initial, galaxy_id=annuli.galaxy_id,
        arm=annuli.arm, wavelength_convention="vacuum",
        spectral_frame="heliocentric", metadata=metadata,
    )
