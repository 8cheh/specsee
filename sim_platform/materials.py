"""Material spectra and Fresnel factors for the tabletop simulator.

PMMA index: Sultanova, Kasarova, Nikolov, Acta Phys. Pol. A 116, 585 (2009),
Sellmeier fit on refractiveindex.info, formula 2:
    n^2 - 1 = 1.1819 * λ^2 / (λ^2 - 0.011313), λ in µm.

Aluminium n, k: A. D. Rakić, Appl. Opt. 34, 4755 (1995), visible samples
from the refractiveindex.info tabulation. Reflectance uses the unpolarized
conductor Fresnel average, so it depends on wavelength and incidence angle.

Illuminant: CIE standard illuminant D65, relative spectral power.
Colour: Wyman, Sloan, Shirley 2013 fit to the CIE 1931 2° observer.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
B3_TRANSMISSION = ROOT / "data" / "specdata_bache" / "transmission" / "B3" / "B3.txt"

# Rakić 1995, wavelength nm, n, k. Visible window used by the tracer.
AL_NK = np.array([
    [413.3, 0.52135, 5.0008],
    [442.8, 0.60790, 5.3676],
    [476.9, 0.72780, 5.7781],
    [516.6, 0.87340, 6.2418],
    [563.6, 1.0728, 6.7839],
    [619.9, 1.3660, 7.4052],
    [652.3, 1.5724, 7.7354],
    [688.8, 1.8301, 8.0601],
])

# CIE D65 relative power, 10 nm samples. 560 nm is 100.
D65_WL = np.arange(440.0, 691.0, 10.0)
D65_S = np.array([
    104.865, 117.008, 117.812, 114.861, 115.923, 108.811,
    109.354, 107.802, 104.790, 107.689, 104.405, 104.046,
    100.000, 96.3342, 95.7880, 88.6856, 90.0062, 89.5991,
    87.6987, 83.2886, 83.6992, 80.0268, 80.2146, 82.2778,
    78.2842, 69.7213,
])

XYZ_TO_SRGB = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
])


def pmma_n(wavelength_nm):
    """PMMA refractive index. Sultanova 2009 Sellmeier-2 fit."""
    wavelength_um = np.asarray(wavelength_nm, dtype=float) / 1000.0
    lam2 = wavelength_um * wavelength_um
    n2 = 1.0 + 1.1819 * lam2 / (lam2 - 0.011313)
    return np.sqrt(n2)


def aluminum_nk(wavelength_nm):
    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    n = np.interp(wavelength_nm, AL_NK[:, 0], AL_NK[:, 1])
    k = np.interp(wavelength_nm, AL_NK[:, 0], AL_NK[:, 2])
    return n, k


def fresnel_conductor(cos_i, n, k):
    """Unpolarized reflectance of aluminium in air. PBRT conductor formula."""
    cos_i = np.clip(np.asarray(cos_i, dtype=float), 0.0, 1.0)
    n = np.asarray(n, dtype=float)
    k = np.asarray(k, dtype=float)
    cos2 = cos_i * cos_i
    sin2 = 1.0 - cos2
    n2 = n * n
    k2 = k * k
    t0 = n2 - k2 - sin2
    a2b2 = np.sqrt(t0 * t0 + 4.0 * n2 * k2)
    t1 = a2b2 + cos2
    a = np.sqrt(np.maximum(0.5 * (a2b2 + t0), 0.0))
    t2 = 2.0 * a * cos_i
    rs = (t1 - t2) / np.maximum(t1 + t2, 1e-15)
    t3 = cos2 * a2b2 + sin2 * sin2
    t4 = t2 * sin2
    rp = rs * (t3 - t4) / np.maximum(t3 + t4, 1e-15)
    return 0.5 * (rs + rp)


def aluminum_r(wavelength_nm, cos_i=1.0):
    n, k = aluminum_nk(wavelength_nm)
    return fresnel_conductor(cos_i, n, k)


def d65(wavelength_nm):
    return np.interp(wavelength_nm, D65_WL, D65_S) / 100.0


def cie_xyz_bar(wavelength_nm):
    """Wyman, Sloan, Shirley 2013 multi-lobe fit to the CIE 1931 2 degree observer."""
    wave = np.asarray(wavelength_nm, dtype=float)

    def lobe(center, left, right):
        scale = np.where(wave < center, left, right)
        t = (wave - center) * scale
        return np.exp(-0.5 * t * t)

    x = 0.362 * lobe(442.0, 0.0624, 0.0374) + 1.056 * lobe(599.8, 0.0264, 0.0323) - 0.065 * lobe(501.1, 0.0490, 0.0382)
    y = 0.821 * lobe(568.8, 0.0213, 0.0247) + 0.286 * lobe(530.9, 0.0613, 0.0322)
    z = 1.217 * lobe(437.0, 0.0845, 0.0278) + 0.681 * lobe(459.0, 0.0385, 0.0725)
    return np.stack([x, y, z], axis=-1)


def fresnel_dielectric_normal(n1: float, n2: float) -> float:
    return float(((n1 - n2) / (n1 + n2)) ** 2)


def cube_paint(wavelength_nm: np.ndarray) -> np.ndarray:
    """Red polymer block. Reflectance stays low in the blue and rises past 600 nm."""
    return 0.04 + 0.74 / (1.0 + np.exp(-(wavelength_nm - 612.0) / 12.0))


def load_b3_transmission():
    raw = np.loadtxt(B3_TRANSMISSION, skiprows=1)
    wavelength = raw[:, 0]
    transmission = np.clip(raw[:, 1] / 100.0, 0.0, 1.0)
    order = np.argsort(wavelength)
    wavelength = wavelength[order]
    transmission = transmission[order]
    unique, index = np.unique(wavelength, return_index=True)
    return unique, transmission[index]


def polymer_k(wavelength_nm: np.ndarray) -> np.ndarray:
    """Weak bulk extinction for a millimetre PMMA slab, stronger toward the red."""
    slope = (1.2e-5 - 4.0e-6) / (680.0 - 450.0)
    return 4.0e-6 + slope * (wavelength_nm - 450.0)


def b3_bulk_transmission(wavelength_nm: float, film_n: float) -> float:
    src_w, src_t = load_b3_transmission()
    measured = float(np.interp(wavelength_nm, src_w, src_t))
    face = fresnel_dielectric_normal(1.0, film_n)
    return float(np.clip(measured / max((1.0 - face) ** 2, 1e-6), 1e-4, 1.0))
