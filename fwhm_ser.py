#!/usr/bin/env python3
"""Compute FWHM and estimate r0 from image motion for all frames in a .ser file."""

import sys
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import leastsq
from ser import Ser


PIXEL_SCALE = 0.42  # arcsec/pixel
D = 0.508  # 20 inch aperture in meters
LAMBDA = 500e-9  # wavelength in meters


def find_brightest(image, sigma=3):
    """Return (y, x) of brightest source after Gaussian smoothing."""
    smooth = gaussian_filter(image.astype(float), sigma=sigma)
    return np.unravel_index(np.argmax(smooth), smooth.shape)


def centroid(image, y, x, box=10):
    """Sub-pixel centroid using center-of-mass around (y, x)."""
    h, w = image.shape
    y0, y1 = max(0, y - box), min(h, y + box + 1)
    x0, x1 = max(0, x - box), min(w, x + box + 1)
    sub = image[y0:y1, x0:x1].astype(float)

    # Subtract background from border
    border = np.concatenate([sub[0, :], sub[-1, :], sub[:, 0], sub[:, -1]])
    bg = np.median(border)
    sub = np.maximum(sub - bg, 0)

    total = sub.sum()
    if total == 0:
        return float(y), float(x)

    yy, xx = np.indices(sub.shape, dtype=float)
    cy = np.sum(yy * sub) / total + y0
    cx = np.sum(xx * sub) / total + x0
    return cy, cx


def fit_fwhm(image, y, x, box=32):
    """Measure FWHM around (y, x) using circular Gaussian fit."""
    h, w = image.shape
    y0, y1 = max(0, y - box), min(h, y + box)
    x0, x1 = max(0, x - box), min(w, x + box)
    sub = image[y0:y1, x0:x1].astype(float)
    if sub.shape[0] < 10 or sub.shape[1] < 10:
        return 0.0

    border = np.concatenate([sub[0, :], sub[-1, :], sub[:, 0], sub[:, -1]])
    floor = np.median(border)
    sub_bg = sub - floor
    peak = sub_bg.max()
    if peak < 30:
        return 0.0

    py, px = np.unravel_index(np.argmax(sub_bg), sub_bg.shape)

    # Initial FWHM estimate from half-max area near peak
    r = min(15, box)
    ry0, ry1 = max(0, py - r), min(sub_bg.shape[0], py + r)
    rx0, rx1 = max(0, px - r), min(sub_bg.shape[1], px + r)
    region = sub_bg[ry0:ry1, rx0:rx1]
    n_above = np.sum(region > peak / 2.0)
    fwhm_init = max(2.0, np.sqrt(n_above * 4.0 / np.pi))

    sig_init = fwhm_init / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    width_init = 0.5 / (sig_init ** 2)

    p0 = (0.0, peak, float(py), float(px), width_init)
    yy, xx = np.indices(sub_bg.shape, dtype=float)

    def residuals(p):
        fl, ht, my, mx, wd = p
        model = fl + ht * np.exp(-np.abs(wd) * ((yy - my) ** 2 + (xx - mx) ** 2))
        return (model - sub_bg).ravel()

    result = leastsq(residuals, p0, maxfev=500, full_output=True)
    p = result[0]
    if result[4] not in (1, 2, 3, 4):
        return 0.0

    sig = np.sqrt(0.5 / np.abs(p[4]))
    fwhm = sig * (2.0 * np.sqrt(2.0 * np.log(2.0)))

    if fwhm < 0.5 or fwhm > box:
        return 0.0
    return fwhm


def estimate_r0_from_motion(cy_arr, cx_arr, pixel_scale, D, lam):
    """Estimate r0 from image motion variance (detrended).

    Uses: sigma^2 = 0.17 * (lambda/D)^2 * (D/r0)^(5/3)
    One-axis G-tilt variance.
    """
    # Detrend: remove slow drift (tracking errors) with high-pass filter
    # Subtract running mean with window of ~2 seconds (120 frames at 60fps)
    window = min(120, len(cy_arr) // 4)
    if window < 10:
        window = 10

    from scipy.ndimage import uniform_filter1d
    cy_smooth = uniform_filter1d(cy_arr, window)
    cx_smooth = uniform_filter1d(cx_arr, window)
    dy = cy_arr - cy_smooth
    dx = cx_arr - cx_smooth

    # Variance in radians^2
    arcsec_per_rad = 206265.0
    var_y = np.var(dy) * (pixel_scale / arcsec_per_rad) ** 2
    var_x = np.var(dx) * (pixel_scale / arcsec_per_rad) ** 2
    var_avg = (var_y + var_x) / 2.0  # average one-axis variance

    # r0 from: sigma^2 = 0.17 * (lambda/D)^2 * (D/r0)^(5/3)
    # (D/r0)^(5/3) = sigma^2 / (0.17 * (lambda/D)^2)
    # r0 = D / (sigma^2 / (0.17 * (lambda/D)^2))^(3/5)
    lam_over_D = lam / D
    ratio = var_avg / (0.17 * lam_over_D ** 2)
    if ratio <= 0:
        return 0.0, 0.0, 0.0, 0.0

    r0 = D / (ratio ** 0.6)

    # Also compute seeing FWHM from r0
    seeing = 0.98 * lam / r0  # radians
    seeing_arcsec = seeing * arcsec_per_rad

    # Motion in pixels (for display)
    motion_y = np.std(dy)
    motion_x = np.std(dx)

    return r0, seeing_arcsec, motion_y, motion_x


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <file.ser>")
        sys.exit(1)

    ser = Ser(sys.argv[1])
    print(f"Frames: {ser.count}, Size: {ser.xsize}x{ser.ysize}, Depth: {ser.depth} bytes")
    print(f"Pixel scale: {PIXEL_SCALE}\"/px, Aperture: {D*100:.0f}cm, Lambda: {LAMBDA*1e9:.0f}nm")
    print(f"{'Frame':>6}  {'FWHM':>6}  {'FWHM\"':>6}  {'CY':>8}  {'CX':>8}")
    print("-" * 42)

    fwhm_values = []
    centroids_y = []
    centroids_x = []

    for i in range(ser.count):
        img = ser.load_img(i)
        y, x = find_brightest(img)
        fw = fit_fwhm(img, y, x)
        cy, cx = centroid(img, y, x)
        fwhm_values.append(fw)
        centroids_y.append(cy)
        centroids_x.append(cx)
        fw_arcsec = fw * PIXEL_SCALE
        if i < 20 or i % 500 == 0 or i == ser.count - 1:
            print(f"{i:6d}  {fw:6.2f}  {fw_arcsec:5.2f}\"  {cy:8.2f}  {cx:8.2f}")

    ser.close()

    cy_arr = np.array(centroids_y)
    cx_arr = np.array(centroids_x)
    valid = [f for f in fwhm_values if f > 0]

    print(f"\n{'='*50}")
    print("FWHM Statistics")
    print(f"{'='*50}")
    if valid:
        v = np.array(valid)
        print(f"  Frames: {len(fwhm_values)}, Valid: {len(valid)}")
        print(f"  Mean:   {np.mean(v):.2f} px  ({np.mean(v)*PIXEL_SCALE:.2f}\")")
        print(f"  Median: {np.median(v):.2f} px  ({np.median(v)*PIXEL_SCALE:.2f}\")")
        print(f"  Min:    {np.min(v):.2f} px  ({np.min(v)*PIXEL_SCALE:.2f}\")")
        print(f"  Max:    {np.max(v):.2f} px  ({np.max(v)*PIXEL_SCALE:.2f}\")")
        print(f"  Std:    {np.std(v):.2f} px  ({np.std(v)*PIXEL_SCALE:.2f}\")")

    print(f"\n{'='*50}")
    print("r0 Estimate from Image Motion")
    print(f"{'='*50}")
    r0, seeing, motion_y, motion_x = estimate_r0_from_motion(
        cy_arr, cx_arr, PIXEL_SCALE, D, LAMBDA)
    if r0 > 0:
        print(f"  Centroid motion (detrended): Y={motion_y:.3f} px  X={motion_x:.3f} px")
        print(f"  r0 = {r0*100:.1f} cm  ({r0*1000:.0f} mm)")
        print(f"  Equivalent seeing = {seeing:.2f}\"")
    else:
        print("  Could not estimate r0 (insufficient motion)")

    # r0 from FWHM for comparison
    if valid:
        median_fwhm_rad = np.median(v) * PIXEL_SCALE / 206265.0
        r0_fwhm = 0.98 * LAMBDA / median_fwhm_rad
        # Correct for diffraction: FWHM^2 = FWHM_atm^2 + FWHM_diff^2
        fwhm_diff = 1.22 * LAMBDA / D * 206265.0  # diffraction FWHM in arcsec
        median_arcsec = np.median(v) * PIXEL_SCALE
        if median_arcsec > fwhm_diff:
            fwhm_atm = np.sqrt(median_arcsec**2 - fwhm_diff**2)
            r0_fwhm_corr = 0.98 * LAMBDA / (fwhm_atm / 206265.0)
        else:
            r0_fwhm_corr = 0.0
        print(f"\n{'='*50}")
        print("r0 Estimate from FWHM (for comparison)")
        print(f"{'='*50}")
        print(f"  Diffraction FWHM: {fwhm_diff:.2f}\"")
        print(f"  r0 (raw median FWHM):       {r0_fwhm*100:.1f} cm")
        if r0_fwhm_corr > 0:
            print(f"  r0 (diffraction corrected):  {r0_fwhm_corr*100:.1f} cm")


if __name__ == "__main__":
    main()
