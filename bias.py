#!/usr/bin/env python3
"""
Average all frames from a SER file and save as FITS.

Usage:
    python mean.py input.ser output.fits
"""

import sys
import numpy as np
from ser import Ser
from astropy.io import fits


def main():
    if len(sys.argv) != 3:
        print("Usage: python mean.py input.ser output.fits")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2]

    # Open SER file
    ser = Ser(input_file)
    print(f"Loaded {input_file}: {ser.count} frames, {ser.xsize}x{ser.ysize}, {ser.depth*8}-bit")

    # Accumulate median-of-5 groups to reject cosmic rays
    GROUP = 5
    n_groups = ser.count // GROUP
    accumulator = np.zeros((ser.ysize, ser.xsize), dtype=np.float64)

    for g in range(n_groups):
        stack = np.stack([ser.load_img(g * GROUP + j) for j in range(GROUP)])
        accumulator += np.median(stack, axis=0)
        if (g + 1) % 20 == 0 or g == n_groups - 1:
            print(f"\rProcessing: group {g + 1}/{n_groups} ({(g + 1) * GROUP} frames)", end="", flush=True)

    print()
    ser.close()

    # Compute mean of the median groups
    mean_frame = (accumulator / n_groups).astype(np.float32)

    # Save as FITS
    hdu = fits.PrimaryHDU(mean_frame)
    hdu.header['NFRAMES'] = ser.count
    hdu.header['NGROUPS'] = n_groups
    hdu.header['GRPSIZE'] = GROUP
    hdu.header['COMMENT'] = f'Mean of {n_groups} median-of-{GROUP} groups ({ser.count} frames) from {input_file}'
    hdu.writeto(output_file, overwrite=True)

    print(f"Saved {output_file} (mean of {ser.count} frames)")
    print(f"  Min: {mean_frame.min():.1f}, Max: {mean_frame.max():.1f}, Mean: {mean_frame.mean():.1f}")


if __name__ == "__main__":
    main()
