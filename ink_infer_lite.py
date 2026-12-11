"""ink_infer_lite: run Vesuvius Challenge flat ink checkpoints with no native build.

The official command, ``python -m vesuvius.ink_detection.inference.infer`` in
ScrollPrize/villa, imports ``vc_reader``, a C++ package that has to be compiled
against about fifteen system libraries. This script runs the same flat (2.5D)
ink models with only pip-installable packages:

  * the model is rebuilt by villa's own Python code (``vesuvius.ink_detection``),
    loaded from a villa checkout, so the architecture and weights are official;
  * reading (zarr-python), robust normalization (NumPy port of vc_reader's
    ``Normalize("robust")``), patch scheduling, Hann blending and uint8 encoding
    follow ``infer.py``'s flat contract step by step;
  * the forward pass runs on the CPU (PyTorch) or on any DirectX 12 GPU through
    ONNX Runtime DirectML (AMD, Intel, NVIDIA on Windows).

Crash safety: the accumulators are saved to ``<output>.partial.npz`` every
``--save-every-sec`` seconds; running the same command again resumes.
Debug log: ``<output>.log``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

LOG = logging.getLogger("ink_infer_lite")
OCCUPANCY_SCAN_LEVEL = "3"  # infer.py: DEFAULT_OCCUPANCY_SCAN_LEVEL


# --------------------------------------------------------------------------- villa import

def use_villa(villa: str | os.PathLike | None) -> Path:
    """Make villa's ``vesuvius`` subpackages importable without its ``__init__``.

    ``vesuvius/__init__.py`` imports the data layer, which needs vc_reader. The
    model code does not, so a namespace-style stub package is enough.
    """
    root = villa or os.environ.get("VILLA")
    if not root:
        raise SystemExit("Pass --villa <path to a ScrollPrize/villa checkout> or set VILLA.")
    src = Path(root) / "vesuvius" / "src"
    if not (src / "vesuvius" / "ink_detection" / "config.py").is_file():
        raise SystemExit(f"{src} does not look like villa's vesuvius/src folder")
    if "vesuvius" not in sys.modules:
        package = types.ModuleType("vesuvius")
        package.__path__ = [str(src / "vesuvius")]
        sys.modules["vesuvius"] = package
    return src


# --------------------------------------------------------------------------- normalization
# Port of vc_reader/src/cpp/transforms/cpu/normalization.hpp (mode "robust",
# lower=1, upper=99, clip=True) and shared/percentile.hpp.

def _percentile_sorted(get, n: int, percent: float) -> float:
    """NumPy-'linear' percentile over ranks, with vc_reader's index and lerp."""
    q = percent / 100.0
    v = float(n) * q + (1.0 + q * -1.0) - 1.0
    if v >= float(n - 1):
        return float(get(n - 1))
    if v < 0:
        return float(get(0))
    below = math.floor(v)
    low, high = float(get(int(below))), float(get(int(below) + 1))
    t = v - below
    d = high - low
    return high - d * (1.0 - t) if t >= 0.5 else low + d * t


def _robust_scale(mad: float, deviation: float, span: float) -> float:
    scale = 1.4826 * mad
    if math.isfinite(scale) and scale >= 1e-6:
        return scale
    if math.isfinite(deviation) and abs(deviation) >= 1e-6:
        return abs(deviation)
    if math.isfinite(span) and abs(span) / 2 >= 1e-6:
        return abs(span) / 2
    return 1.0


def robust_normalize(patch: np.ndarray, lower: float = 1.0, upper: float = 99.0) -> np.ndarray:
    """General path: any float patch."""
    shape = np.shape(patch)
    values = np.asarray(patch, dtype=np.float32).ravel()
    n = values.size
    if n == 0:
        return values.reshape(shape)
    if not np.isfinite(values).all():
        raise ValueError("normalization requires finite crop values")
    as_double = values.astype(np.float64)
    deviation = float(np.sqrt(np.mean((as_double - as_double.mean()) ** 2)))
    ordered = np.sort(as_double)
    low = _percentile_sorted(ordered.__getitem__, n, lower)
    high = _percentile_sorted(ordered.__getitem__, n, upper)
    # vc_reader clamps in float32, with the bounds cast to float32.
    clamped = np.clip(values, np.float32(low), np.float32(high)).astype(np.float64)
    ordered = np.sort(clamped)
    center = _percentile_sorted(ordered.__getitem__, n, 50.0)
    deviations = np.sort(np.abs(clamped - center))
    mad = _percentile_sorted(deviations.__getitem__, n, 50.0)
    scale = _robust_scale(mad, deviation, high - low)
    out = ((clamped - center) / scale).astype(np.float32)
    out[~np.isfinite(out)] = 0.0
    return out.reshape(shape)


def robust_normalize_u8(patch: np.ndarray, lower: float = 1.0, upper: float = 99.0) -> np.ndarray:
    """Histogram path for integer 0..255 patches (vc_reader's uint8 order table)."""
    a = np.asarray(patch)
    if a.dtype != np.uint8:
        as_u8 = a.astype(np.uint8)
        if not np.array_equal(as_u8, a) or np.signbit(a).any():
            return robust_normalize(patch, lower, upper)
        a = as_u8
    counts = np.bincount(a.ravel(), minlength=256)
    n = int(counts.sum())
    if n == 0:
        return np.asarray(patch, dtype=np.float32)
    bins = np.nonzero(counts)[0]
    cumulative = np.cumsum(counts[bins])
    raw = bins.astype(np.float64)

    def at(values, cum):
        return lambda k: values[np.searchsorted(cum, k, side="right")]

    low = _percentile_sorted(at(raw, cumulative), n, lower)
    high = _percentile_sorted(at(raw, cumulative), n, upper)
    clipped = np.clip(bins.astype(np.float32), np.float32(low), np.float32(high)).astype(np.float64)
    center = _percentile_sorted(at(clipped, cumulative), n, 50.0)
    deviation = np.abs(clipped - center)
    order = np.argsort(deviation, kind="stable")
    mad = _percentile_sorted(at(deviation[order], np.cumsum(counts[bins][order])), n, 50.0)
    scale = 1.4826 * mad
    if not (math.isfinite(scale) and scale >= 1e-6):
        return robust_normalize(patch, lower, upper)  # std / span fallbacks live there
    table = np.zeros(256, np.float32)
    column = ((clipped - center) / scale).astype(np.float32)
    column[~np.isfinite(column)] = 0.0
    table[bins] = column
    return table[a]


# --------------------------------------------------------------------------- scheduling

def hann_weight(patch: int) -> np.ndarray:
    import torch
    window = torch.outer(torch.hann_window(patch, periodic=False, dtype=torch.float32),
                         torch.hann_window(patch, periodic=False, dtype=torch.float32))
    window /= torch.clamp(window.max(), min=torch.finfo(window.dtype).eps)
    return torch.clamp(window, min=0.001).numpy()


def sliding_positions(length: int, patch: int, stride: int) -> list[int]:
    if length <= patch:
        return [0]
    positions = list(range(0, length - patch + 1, max(1, stride)))
    if positions[-1] != length - patch:
        positions.append(length - patch)
    return positions


def select_layers(depth: int, out_depth: int, start=None, stop=None, direction="forward") -> np.ndarray:
    first = 0 if start is None else int(start)
    last = depth if stop is None else int(stop)
    first, last = (first + depth if first < 0 else first), (last + depth if last < 0 else last)
    first, last = max(0, first), min(depth, last)
    if last <= first:
        if start is not None or stop is not None:
            LOG.warning("layer window [%s, %s) is empty at depth %d: using the full depth", start, stop, depth)
        first, last = 0, depth
    indices = np.arange(first, last, dtype=np.int64)
    if indices.size > out_depth:
        begin = indices.size // 2 - out_depth // 2
        indices = indices[begin:begin + out_depth]
    return indices[::-1] if direction == "reverse" else indices


def open_volume(zarr_path: Path, level: str):
    """Return (root, level array, depth_first, depth, height, width)."""
    import zarr
    root = zarr.open(str(zarr_path), mode="r")
    array = root if hasattr(root, "shape") else root[str(level)]
    shape = tuple(int(v) for v in array.shape)
    if len(shape) != 3:
        raise ValueError(f"surface volume must be rank 3, got {shape}")
    depth_first = int(np.argmin(shape)) == 0
    depth, height, width = shape if depth_first else (shape[2], shape[0], shape[1])
    return root, array, depth_first, depth, height, width


def occupancy_mask(root, height: int, width: int):
    """infer.py build_lowres_block_mask: any-nonzero over depth at pyramid level 3."""
    if hasattr(root, "shape"):
        return None, (1, 1), None
    available = [str(key) for key in root.array_keys()]
    if not available:
        raise ValueError("no arrays in the Zarr group for the occupancy scan")
    if OCCUPANCY_SCAN_LEVEL in available:
        level = OCCUPANCY_SCAN_LEVEL
    else:
        numeric = [key for key in available if key.isdigit()]
        target = int(OCCUPANCY_SCAN_LEVEL)
        level = (min(numeric, key=lambda key: (abs(int(key) - target), int(key)))
                 if numeric else sorted(available)[0])
        LOG.warning("occupancy level %s not found: using level %s", OCCUPANCY_SCAN_LEVEL, level)
    low = root[level]
    shape = tuple(int(v) for v in low.shape)
    values = np.asarray(low[:])
    if len(shape) == 2:
        mask = values != 0
    else:
        mask = np.any(values != 0, axis=0 if int(np.argmin(shape)) == 0 else 2)
    scale = (max(1, int(round(height / max(1, mask.shape[0])))),
             max(1, int(round(width / max(1, mask.shape[1])))))
    return mask, scale, level


def read_band(array, depth_first: bool, layers: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """Raw data as (selected layers, y1-y0, x1-x0), layers in the requested order."""
    z0, z1 = int(layers.min()), int(layers.max()) + 1
    if depth_first:
        block = np.asarray(array[z0:z1, y0:y1, x0:x1])
    else:
        block = np.moveaxis(np.asarray(array[y0:y1, x0:x1, z0:z1]), -1, 0)
    return block[::-1] if layers[0] > layers[-1] else block


# --------------------------------------------------------------------------- model

def load_model(checkpoint: Path):
    """Rebuild the checkpoint's flat model with villa's code, on the CPU."""
    import torch
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.checkpoint import select_inference_weights
    from vesuvius.ink_detection.models.input_padding import center_pad_input_depth
    from vesuvius.ink_detection.models.model import make_model

    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    config = InkConfig.from_mapping(payload["config"])
    if config.data.mode != "flat":
        raise ValueError(f"a flat checkpoint is required, got mode={config.data.mode!r}")
    norm = config.data.normalization
    if norm.mode == "robust_mad":
        if (norm.percentile_lower, norm.percentile_upper) != (1.0, 99.0):
            raise ValueError("robust_mad is supported only with percentiles 1 and 99, as in infer.py")
        preprocessing = "robust"
    elif norm.mode == "divide" and float(norm.divisor) == 255.0:
        preprocessing = "divide_255"
    else:
        raise ValueError(f"unsupported image_normalization mode {norm.mode!r}")
    name, state = select_inference_weights(payload, source=checkpoint)
    base = make_model(config)
    if state and all(str(key).startswith("module.") for key in state):
        state = {str(key)[len("module."):]: value for key, value in state.items()}
    result = base.load_state_dict(state, strict=False)
    LOG.info("weights=%s missing_keys=%d unexpected_keys=%d", name,
             len(result.missing_keys), len(result.unexpected_keys))
    pad_to = config.model.input_pad_depth_to

    class InkTarget(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, image):
            logits = self.model(center_pad_input_depth(image, pad_to))["ink"]
            return logits[0] if isinstance(logits, (list, tuple)) else logits

    crop_z, crop_y, crop_x = (int(v) for v in config.model.crop_size)
    if crop_y != crop_x:
        raise ValueError(f"square patches are required, got {config.model.crop_size!r}")
    LOG.info("model_type=%s crop=%s preprocessing=%s", config.model.model_type,
             (crop_z, crop_y, crop_x), preprocessing)
    return InkTarget(base).eval(), crop_y, crop_z, preprocessing


def make_predictor(model, args, patch: int, depth_in: int):
    """Return predict(x[B,1,Z,P,P] float32) -> probabilities[B,P,P] float32."""
    import torch

    def resize(probabilities: np.ndarray) -> np.ndarray:
        if probabilities.shape[-2:] == (patch, patch):
            return probabilities
        return torch.nn.functional.interpolate(torch.from_numpy(probabilities), size=(patch, patch),
                                               mode="bilinear", align_corners=False).numpy()

    def predict_torch(x: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return resize(model(torch.from_numpy(x)).float().sigmoid().numpy())[:, 0]

    if args.backend == "torch":
        return predict_torch

    import onnxruntime as ort
    wanted = "DmlExecutionProvider" if args.backend == "dml" else "CPUExecutionProvider"
    if wanted not in ort.get_available_providers():
        raise SystemExit(f"{wanted} is not available: install onnxruntime-directml (Windows) "
                         f"or use --backend torch. Available: {ort.get_available_providers()}")
    onnx_path = args.onnx or args.checkpoint.with_suffix(".onnx")
    if not onnx_path.exists():
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        dummy = torch.zeros((1, 1, depth_in, patch, patch), dtype=torch.float32)
        torch.onnx.export(model, (dummy,), str(onnx_path), input_names=["image"], output_names=["logits"],
                          dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                          opset_version=17, dynamo=False)
        LOG.info("exported %s", onnx_path)

    def new_session():
        options = ort.SessionOptions()
        options.log_severity_level = 3
        session = ort.InferenceSession(str(onnx_path), options, providers=[wanted, "CPUExecutionProvider"])
        LOG.info("onnxruntime %s providers=%s onnx=%s", ort.__version__, session.get_providers(), onnx_path)
        return session

    state = {"session": new_session(), "failures": 0, "cpu": False}

    def predict_onnx(x: np.ndarray) -> np.ndarray:
        # A GPU driver reset surfaces as DXGI_ERROR_DEVICE_REMOVED (887A0005) in the
        # middle of a run. Wait, rebuild the session, and after two failures finish
        # the run on the CPU instead of losing it.
        while not state["cpu"]:
            try:
                logits = state["session"].run(None, {"image": np.ascontiguousarray(x, dtype=np.float32)})[0]
                with np.errstate(over="ignore"):
                    return resize(1.0 / (1.0 + np.exp(-logits.astype(np.float32))))[:, 0]
            except Exception as error:  # onnxruntime raises its own exception types
                state["failures"] += 1
                LOG.error("GPU failure #%d: %s", state["failures"], str(error).splitlines()[0][:300])
                if state["failures"] > 2:
                    LOG.warning("too many GPU failures: finishing this run on the CPU")
                    state["cpu"] = True
                    break
                time.sleep(15)
                try:
                    state["session"] = new_session()
                except Exception as rebuild_error:
                    LOG.error("session rebuild failed: %s", str(rebuild_error).splitlines()[0][:300])
        return predict_torch(x)

    return predict_onnx


# --------------------------------------------------------------------------- output

def encode_uint8(prob_sum: np.ndarray, weight_sum: np.ndarray) -> np.ndarray:
    """infer.py iter_probability_tiles: divide, clip, scale, truncate."""
    probability = np.array(prob_sum, dtype=np.float32)
    np.divide(probability, weight_sum, out=probability, where=weight_sum > 1e-6)
    np.clip(probability, 0, 1, out=probability)
    probability *= 255
    return probability.astype(np.uint8)


def write_outputs(output: Path, prob_sum, weight_sum, input_max, previews: bool) -> None:
    import tifffile
    encoded = encode_uint8(prob_sum, weight_sum)
    tifffile.imwrite(str(output), encoded, compression="lzw")
    LOG.info("wrote %s mean=%.2f/255", output, float(encoded.mean()))
    if not previews:
        return
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    Image.fromarray(encoded).save(output.with_suffix(".png"))
    # Checkpoints trained with BCE label smoothing 0.5 put background near 0.25 and
    # ink near 0.75; stretch that range for viewing.
    probability = encoded.astype(np.float32) / 255.0
    Image.fromarray((np.clip((probability - 0.25) / 0.5, 0, 1) * 255).astype(np.uint8)).save(
        output.with_name(output.stem + "_stretch.png"))
    nonzero = input_max[input_max > 0]
    if nonzero.size:
        lo, hi = np.percentile(nonzero, [1.0, 99.0])
        shown = (np.clip((input_max - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
        Image.fromarray(shown).save(output.with_name(output.stem + "_input_max.png"))


# --------------------------------------------------------------------------- main

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Flat ink inference for villa checkpoints without native builds (CPU or DirectML).")
    parser.add_argument("zarr", type=Path, help="surface-volume Zarr (array or OME pyramid group)")
    parser.add_argument("checkpoint", type=Path, help="flat ink checkpoint (.pth with embedded config)")
    parser.add_argument("output", type=Path, help="output .tif (uint8 ink probability)")
    parser.add_argument("--villa", help="path to a ScrollPrize/villa checkout (or set VILLA)")
    parser.add_argument("--backend", choices=("torch", "dml", "onnx"), default="torch",
                        help="torch: PyTorch CPU. dml: ONNX Runtime DirectML (any DX12 GPU on Windows). "
                             "onnx: ONNX Runtime CPU.")
    parser.add_argument("--onnx", type=Path, help="ONNX file (default: next to the checkpoint; exported if missing)")
    parser.add_argument("--resolution", default="0", help="pyramid level of a Zarr group")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("ROW_START", "ROW_STOP", "COL_START", "COL_STOP"))
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=0, help="PyTorch CPU threads (0: default)")
    parser.add_argument("--direction", choices=("forward", "reverse"), default="forward")
    parser.add_argument("--layer-start", type=int)
    parser.add_argument("--layer-end", type=int)
    parser.add_argument("--save-every-sec", type=float, default=30.0)
    parser.add_argument("--row-sleep", type=float, default=0.0,
                        help="pause after each patch row, in seconds: lowers sustained GPU load")
    parser.add_argument("--max-rows", type=int, default=0, help="stop after N patch rows (for timing)")
    parser.add_argument("--no-previews", action="store_true", help="write only the .tif")
    args = parser.parse_args(argv)
    if not 0.0 <= args.overlap < 1.0:
        parser.error("--overlap must be in [0, 1)")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(args.output.with_suffix(".log"), encoding="utf-8")])
    use_villa(args.villa)
    import torch
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    LOG.info("argv=%s", sys.argv)
    LOG.info("python=%s torch=%s threads=%d", sys.version.split()[0], torch.__version__, torch.get_num_threads())

    model, patch, depth_in, preprocessing = load_model(args.checkpoint)
    predict = make_predictor(model, args, patch, depth_in)
    root, array, depth_first, depth, height, width = open_volume(args.zarr, args.resolution)
    is_u8 = np.dtype(array.dtype) == np.uint8
    if preprocessing == "divide_255" and not is_u8:
        raise TypeError(f"divide preprocessing requires uint8 input, got {array.dtype}")
    layers = select_layers(depth, depth_in, args.layer_start, args.layer_end, args.direction)
    depth_offset = (depth_in - layers.size) // 2
    if args.stride is not None:
        if not 1 <= args.stride <= patch:
            raise SystemExit(f"--stride must be in [1, {patch}]")
        stride = args.stride
    else:
        stride = max(1, int(round(patch * (1.0 - args.overlap))))
    if args.roi:
        r0, r1, c0, c1 = args.roi
        if not (0 <= r0 < r1 <= height and 0 <= c0 < c1 <= width):
            raise SystemExit(f"--roi must be nonempty and inside shape {(height, width)}")
    else:
        r0, r1, c0, c1 = 0, height, 0, width
    LOG.info("volume depth=%d height=%d width=%d dtype=%s chunks=%s", depth, height, width,
             array.dtype, getattr(array, "chunks", None))
    LOG.info("layers=%s patch=%d stride=%d roi=%s", layers.tolist(), patch, stride, (r0, r1, c0, c1))

    occupancy, (scale_y, scale_x), level = occupancy_mask(root, height, width)
    if occupancy is not None:
        LOG.info("occupancy level=%s shape=%s scale=(%d, %d) nonempty=%.3f%%", level,
                 occupancy.shape, scale_y, scale_x, 100.0 * float(occupancy.mean()))
    rows = [y for y in sliding_positions(height, patch, stride) if y < r1 and y + min(patch, height - y) > r0]
    cols = [x for x in sliding_positions(width, patch, stride) if x < c1 and x + min(patch, width - x) > c0]
    LOG.info("grid rows=%d cols=%d", len(rows), len(cols))

    out_h, out_w = r1 - r0, c1 - c0
    signature = hashlib.sha1(json.dumps(
        [str(args.zarr), args.resolution, str(args.checkpoint), [r0, r1, c0, c1], stride,
         args.direction, layers.tolist(), patch]).encode()).hexdigest()
    partial = args.output.with_suffix(".partial.npz")
    prob_sum = np.zeros((out_h, out_w), np.float32)
    weight_sum = np.zeros((out_h, out_w), np.float32)
    input_max = np.zeros((out_h, out_w), np.float32)
    start_row = 0
    if partial.exists():
        saved = np.load(partial)
        if str(saved["signature"]) == signature:
            prob_sum, weight_sum, input_max = saved["prob_sum"], saved["weight_sum"], saved["input_max"]
            start_row = int(saved["next_row"])
            LOG.info("RESUME from row %d/%d (%s)", start_row, len(rows), partial)
        else:
            LOG.warning("%s belongs to another run: starting fresh", partial)

    weights = hann_weight(patch) if stride < patch else np.ones((patch, patch), np.float32)
    started = last_save = time.time()
    band_x0, band_x1 = cols[0], min(width, cols[-1] + patch)
    scheduled = predicted = 0
    for row_index in range(start_row, len(rows)):
        if args.max_rows and row_index - start_row >= args.max_rows:
            LOG.info("--max-rows reached: writing the partial result")
            break
        row_started = time.time()
        y0 = rows[row_index]
        valid_h = min(patch, height - y0)
        band = read_band(array, depth_first, layers, y0, y0 + valid_h, band_x0, band_x1)
        iy0, iy1, ix0, ix1 = max(y0, r0), min(y0 + valid_h, r1), max(band_x0, c0), min(band_x1, c1)
        if not args.no_previews and iy1 > iy0 and ix1 > ix0:
            input_max[iy0 - r0:iy1 - r0, ix0 - c0:ix1 - c0] = band[
                :, iy0 - y0:iy1 - y0, ix0 - band_x0:ix1 - band_x0].max(axis=0)
        patches, placements = [], []
        for x0 in cols:
            valid_w = min(patch, width - x0)
            if occupancy is not None:
                low_y0, low_x0 = y0 // scale_y, x0 // scale_x
                low_y1 = max(low_y0 + 1, math.ceil((y0 + valid_h) / scale_y))
                low_x1 = max(low_x0 + 1, math.ceil((x0 + valid_w) / scale_x))
                if not occupancy[low_y0:low_y1, low_x0:low_x1].any():
                    continue
            scheduled += 1
            raw = band[:, :, x0 - band_x0:x0 - band_x0 + valid_w]
            if not raw.any():
                continue  # infer.py: raw-empty patches add neither probability nor weight
            if preprocessing == "robust":
                tile = np.zeros((depth_in, patch, patch), np.uint8 if is_u8 else np.float32)
                tile[depth_offset:depth_offset + raw.shape[0], :valid_h, :valid_w] = raw
                tile = robust_normalize_u8(tile) if is_u8 else robust_normalize(tile)
            else:
                tile = np.zeros((depth_in, patch, patch), np.float32)
                tile[depth_offset:depth_offset + raw.shape[0], :valid_h, :valid_w] = raw
                tile *= np.float32(1.0 / 255.0)
            patches.append(tile)
            placements.append((x0, valid_w))
        for begin in range(0, len(patches), args.batch_size):
            probabilities = predict(np.stack(patches[begin:begin + args.batch_size])[:, None])
            predicted += len(probabilities)
            for probability, (x0, valid_w) in zip(probabilities, placements[begin:begin + args.batch_size]):
                ty0, ty1 = max(y0, r0), min(y0 + valid_h, r1)
                tx0, tx1 = max(x0, c0), min(x0 + valid_w, c1)
                if ty1 <= ty0 or tx1 <= tx0:
                    continue
                source = (slice(ty0 - y0, ty1 - y0), slice(tx0 - x0, tx1 - x0))
                weight = weights[source]
                prob_sum[ty0 - r0:ty1 - r0, tx0 - c0:tx1 - c0] += probability[source] * weight
                weight_sum[ty0 - r0:ty1 - r0, tx0 - c0:tx1 - c0] += weight
        elapsed = time.time() - started
        done = row_index + 1 - start_row
        LOG.info("row %d/%d y0=%d patches=%d row_time=%.1fs elapsed=%.0fs eta=%.0fs", row_index + 1, len(rows),
                 y0, len(patches), time.time() - row_started, elapsed, elapsed / done * (len(rows) - row_index - 1))
        if args.row_sleep > 0:
            time.sleep(args.row_sleep)
        if time.time() - last_save > args.save_every_sec and row_index + 1 < len(rows):
            temporary = partial.with_name(partial.stem + ".tmp.npz")
            np.savez(temporary, prob_sum=prob_sum, weight_sum=weight_sum, input_max=input_max,
                     next_row=row_index + 1, signature=signature)
            os.replace(temporary, partial)
            last_save = time.time()
            LOG.info("checkpoint saved: next_row=%d", row_index + 1)
    LOG.info("scheduled=%d predicted=%d (this run)", scheduled, predicted)
    write_outputs(args.output, prob_sum, weight_sum, input_max, not args.no_previews)
    if partial.exists() and not args.max_rows:
        partial.unlink()
    LOG.info("DONE in %.0fs", time.time() - started)
    return 0


if __name__ == "__main__":
    sys.exit(main())
