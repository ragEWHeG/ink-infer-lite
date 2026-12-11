"""Compare two uint8 prediction TIFFs. Usage: python compare_tifs.py <reference.tif> <other.tif> [max_allowed_diff]"""
import sys

import numpy as np
import tifffile


def main() -> int:
    reference = tifffile.imread(sys.argv[1]).astype(np.int16)
    other = tifffile.imread(sys.argv[2]).astype(np.int16)
    allowed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    if reference.shape != other.shape:
        print(f"shape mismatch: {reference.shape} vs {other.shape}")
        return 1
    difference = np.abs(reference - other)
    print(f"shape={reference.shape} identical_pixels={float((difference == 0).mean()) * 100:.4f}% "
          f"max_diff={int(difference.max())}/255 pixels_diff_gt1={int((difference > 1).sum())} "
          f"zero_in_reference={int((reference == 0).sum())} zero_in_other={int((other == 0).sum())}")
    return 0 if int(difference.max()) <= allowed else 1


if __name__ == "__main__":
    sys.exit(main())
