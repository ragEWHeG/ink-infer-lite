"""Robust normalization: histogram path vs general path, and both vs vc_reader's C++.

Run: python tests/test_normalize.py [villa]   (the vc_reader part runs only if it is installed)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ink_infer_lite as lite  # noqa: E402


def cases(rng):
    for index in range(60):
        patch = rng.integers(0, 256, size=(17, 128, 128)).astype(np.float32)
        kind = index % 6
        if kind == 1:
            patch[:, :, 64:] = 0                       # zero-padded edge patch
        elif kind == 2:
            patch = np.round(rng.normal(120, 6, patch.shape)).clip(0, 255).astype(np.float32)  # low contrast
        elif kind == 3:
            patch[:] = 0
            patch[0, 0, 0] = 7                         # degenerate MAD, std fallback
        elif kind == 4:
            patch[:] = 77                              # constant
            patch[:, :3, :] = 0
        elif kind == 5:
            patch = np.round(rng.gamma(2.0, 30.0, patch.shape)).clip(0, 255).astype(np.float32)  # skewed
            patch[:2] = 0                              # empty depth planes
        yield patch


def main() -> int:
    rng = np.random.default_rng(1)
    worst_paths = 0.0
    patches = list(cases(rng))
    for patch in patches:
        worst_paths = max(worst_paths, float(np.abs(lite.robust_normalize(patch) - lite.robust_normalize_u8(patch)).max()))
    print(f"histogram vs general path: {len(patches)} patches, max |diff| = {worst_paths:.3e}")
    status = 0 if worst_paths == 0.0 else 1

    try:
        import vc_reader.transforms as A
    except ImportError:
        print("vc_reader not installed: skipping the comparison with the C++ implementation")
        return status
    normalize = A.Normalize("robust", lower=1.0, upper=99.0)
    worst_cpp, different = 0.0, 0
    for patch in patches:
        reference = normalize(patch.reshape(1, 1, -1).copy()).reshape(patch.shape)
        mine = lite.robust_normalize_u8(patch)
        worst_cpp = max(worst_cpp, float(np.abs(reference - mine).max()))
        different += int((reference != mine).sum())
    # Non-integer data exercises the general path against C++.
    worst_float = 0.0
    for _ in range(10):
        patch = rng.normal(0.4, 0.2, size=(17, 64, 64)).astype(np.float32)
        reference = normalize(patch.reshape(1, 1, -1).copy()).reshape(patch.shape)
        worst_float = max(worst_float, float(np.abs(reference - lite.robust_normalize(patch)).max()))
    print(f"vs vc_reader C++ (uint8-valued): max |diff| = {worst_cpp:.3e}, differing values = {different}")
    print(f"vs vc_reader C++ (float-valued): max |diff| = {worst_float:.3e}")
    return status if (worst_cpp == 0.0 and worst_float < 1e-5) else 1


if __name__ == "__main__":
    sys.exit(main())
