"""Check patched loader/LSFPOST on a real MaNGA DR17 LOGCUBE.

Run from your repository root:
    python scripts/check_manga_lsfpost.py /path/to/manga-7958-3702-LOGCUBE.fits.gz
"""
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from annular_redshift.loaders.manga import load_manga_annular_spectra, lsfpost_sigma_at

if len(sys.argv) != 2:
    raise SystemExit('Usage: check_manga_lsfpost.py /path/to/manga-PLATEIFU-LOGCUBE.fits.gz')
cube_path = Path(sys.argv[1]).expanduser().resolve()
z_initial = 0.0370471  # test galaxy 7958-3702; change for any other cube
halpha_expected = 6564.61 * (1 + z_initial)
spectra = load_manga_annular_spectra(cube_path, z_initial=z_initial, arm='red')
with fits.open(cube_path, memmap=True) as hdul:
    wave = np.asarray(hdul['WAVE'].data)
    index = int(np.argmin(abs(wave - halpha_expected)))
    lsf = hdul['LSFPOST'].data[index]
    flux = hdul['FLUX'].data[index]
    ivar = hdul['IVAR'].data[index]
    mask = hdul['MASK'].data[index]
    original_bin_mask = spectra[1].metadata['bin_mask_original']
    valid = np.isfinite(lsf) & (lsf > 0) & np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0) & (mask == 0)
    for region in (1, 4):
        sigma_from_loader = lsfpost_sigma_at(spectra[region], halpha_expected)
        selected = (original_bin_mask == region) & valid
        expected_median = float(np.median(lsf[selected]))
        assert np.isclose(sigma_from_loader, expected_median, rtol=1e-8), (region, sigma_from_loader, expected_median)
        print(f'Annulus {region}: LSFPOST median = {sigma_from_loader:.5f} A, valid spaxels = {selected.sum()}')
print('PASS: loader agrees with direct LSFPOST values at H-alpha')
