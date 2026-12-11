"""Run villa's official flat inference (needs vc_reader) for comparison.

``vesuvius/__init__.py`` pulls in the whole ML stack; the stub package from
``ink_infer_lite.use_villa`` lets ``vesuvius.ink_detection.inference.infer`` be
imported with only the packages that module itself needs. infer.py runs unmodified.

Usage: python run_official.py <villa> <infer.py arguments...>
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ink_infer_lite as lite  # noqa: E402

if __name__ == "__main__":
    lite.use_villa(sys.argv[1])
    sys.argv = ["vesuvius.ink_detection.inference.infer", *sys.argv[2:]]
    runpy.run_module("vesuvius.ink_detection.inference.infer", run_name="__main__")
