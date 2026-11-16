"""SAMI-inspired five-annulus geometry for MaNGA LOGCUBEs.

Adapted ONLY from the geometry in the supplied SAMI ``binning.py``:
``second_moments``, ``find_galaxy`` and ``prescribed_bin_sami`` (sectors=1,
radial=5, log=False).  Does not implement spectral coaddition/covariance.

Differences from the historical SAMI code:
- Works with arbitrary rectangular 2-D images and modern NumPy.
- Uses the correct (row=y, column=x) coordinate ordering for centring.
- Fails clearly rather than silently substituting circular bins when a
  galaxy measurement fails.
- Marks all non-finite pixels as bin 0.

The radial edges are defined from the finite-image footprint, not from
fixed angular cuts.  Use a consistent footprint for comparisons.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label, median_filter


@dataclass(frozen=True)
class AnnularGeometry:
    bin_mask: np.ndarray             # 0 invalid, 1..5 radial bins
    r_ell_pix: np.ndarray
    edges_pix: np.ndarray
    epsilon: float
    pa_image_deg: float               # position angle in original SAMI image convention
    x_center: float                   # rounded fitted column coordinate
    y_center: float                   # rounded fitted row coordinate
    x_photometric: float
    y_photometric: float
    n_spaxels: np.ndarray             # counts for labels 1..5


def _find_galaxy_sami(image: np.ndarray, fraction: float = 0.05):
    """Port of the moments/connected-component portion of SAMI find_galaxy."""
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or not (0.0 < fraction < 1.0):
        raise ValueError("Expected a 2-D image and fraction in (0, 1).")
    finite = np.isfinite(image)
    if finite.sum() < 10:
        raise ValueError("Insufficient finite pixels to measure galaxy geometry.")

    # SAMI replaces invalid image pixels with -1 prior to find_galaxy().
    working = np.where(finite, image, -1.0)
    smooth = median_filter(working, size=5, mode="constant")
    flat = smooth.ravel()
    threshold_index = min(len(flat)-1, int(len(flat) * (1.0-fraction)))
    threshold = np.partition(flat, threshold_index)[threshold_index]
    components, count = label(smooth > threshold)
    if count == 0:
        raise ValueError("No connected galaxy component above the threshold.")
    sizes = np.bincount(components.ravel())
    sizes[0] = 0  # exclude background
    largest = int(np.argmax(sizes))
    yy, xx = np.where(components == largest)
    weights = np.clip(working[yy, xx], 0.0, None)
    norm = np.sum(weights)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("No positive light in the selected galaxy component.")

    xmed = float(np.sum(weights * xx) / norm)
    ymed = float(np.sum(weights * yy) / norm)
    x2 = float(np.sum(weights * xx * xx) / norm - xmed*xmed)
    y2 = float(np.sum(weights * yy * yy) / norm - ymed*ymed)
    xy = float(np.sum(weights * xx * yy) / norm - xmed*ymed)
    d = np.sqrt(((x2-y2)/2)**2 + xy**2)
    a2 = (x2 + y2)/2 + d
    b2 = (x2 + y2)/2 - d
    if not (np.isfinite(a2) and np.isfinite(b2) and a2 > 0 and b2 > 0):
        raise ValueError("Invalid second moments; cannot determine ellipticity.")
    eps = 1 - np.sqrt(b2/a2)
    pa = np.degrees(np.arctan2(2*xy, x2-y2) / 2) + 90.0
    return float(eps), float(pa), xmed, ymed


def build_sami_style_annuli(
    image: np.ndarray, *, n_radial: int = 5, fraction: float = 0.05
) -> AnnularGeometry:
    """Make radial bins as in SAMI's prescribed_bin_sami(sectors=1, radial=5).

    Uses the measured ``find_galaxy`` light-weighted centroid, rounded to
    integer pixels, as the SAMI implementation does. Radii span 0..max
    elliptical distance among finite pixels; no fixed arcsecond boundaries.
    ``image`` should be a representative blue spectral image on a NaN-masked
    spatial footprint (the original SAMI code uses spectral *median*).
    """
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError("image must be 2-D")
    if not isinstance(n_radial, (int, np.integer)) or n_radial < 2:
        raise ValueError("n_radial must be an integer >= 2")
    eps, pa, xmed, ymed = _find_galaxy_sami(image, fraction=fraction)
    q = 1.0 - eps
    if not 0 < q <= 1:
        raise ValueError("Invalid fitted axis ratio.")

    # SAMI rounds the fitted photometric centroid to the nearest pixel.
    xc, yc = float(np.round(xmed)), float(np.round(ymed))
    yy, xx = np.indices(image.shape, dtype=float)
    dy = yy - yc
    dx = xx - xc
    pa_rad = np.deg2rad(pa)
    # Same image-angle rotation as SAMI, with y=row, x=column explicit.
    major = dy*np.cos(pa_rad) - dx*np.sin(pa_rad)
    minor = dy*np.sin(pa_rad) + dx*np.cos(pa_rad)
    r_ell = np.hypot(major, minor/q)

    finite = np.isfinite(image)
    r_max = float(np.max(r_ell[finite]))
    if r_max <= 0:
        raise ValueError("Nonpositive outer radius.")
    edges = np.linspace(0., r_max, n_radial+1)
    # SAMI uses radii[0]=-1 and np.digitize(..., right=True), giving ids 1..n.
    cut_edges = edges.copy()
    cut_edges[0] = -1.
    ids = np.zeros(image.shape, dtype=np.int16)
    ids[finite] = np.digitize(r_ell[finite], cut_edges, right=True)
    if not np.all((ids[finite] >= 1) & (ids[finite] <= n_radial)):
        raise RuntimeError("Unexpected radial bin labels")
    counts = np.array([np.count_nonzero(ids == i) for i in range(1, n_radial+1)])
    return AnnularGeometry(
        bin_mask=ids, r_ell_pix=r_ell, edges_pix=edges,
        epsilon=eps, pa_image_deg=pa,
        x_center=xc, y_center=yc, x_photometric=xmed, y_photometric=ymed,
        n_spaxels=counts,
    )
