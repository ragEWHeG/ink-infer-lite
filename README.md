# ink-infer-lite

Run [Vesuvius Challenge](https://scrollprize.org) flat ink-detection checkpoints on a
plain Windows PC: no C++ build, no NVIDIA card required.

The official command (`python -m vesuvius.ink_detection.inference.infer` in
[ScrollPrize/villa](https://github.com/ScrollPrize/villa)) reads data through `vc_reader`,
a C++ package that is built from source against about fifteen system libraries, and it
runs the model on CUDA, MPS or the CPU. `ink_infer_lite.py` is one Python file that:

- rebuilds the model with villa's own code, so the architecture and weights are official;
- re-implements reading, robust normalization, patch scheduling, blending and encoding in
  NumPy and zarr-python, following `infer.py` step by step;
- runs the forward pass on the CPU (PyTorch) or on any DirectX 12 GPU, including AMD and
  Intel, through ONNX Runtime DirectML;
- saves its state every 30 seconds and resumes after a crash or a reboot.

## Verified

| Check | Result |
|---|---|
| Robust normalization vs `vc_reader`'s C++ (`Normalize("robust")`), 70 patches including zero-padded, constant and skewed ones | identical, bit for bit |
| Full output vs official `infer.py` on CPU, six settings (full frame, `--roi`, `--direction reverse`, short layer window, `--stride 96`, `--overlap 0`) | identical uint8 maps, 0 differing pixels |
| Stop after 4 rows, resume | identical to an uninterrupted run |
| ONNX Runtime (CPU provider) vs PyTorch | at most 1/255 on 0.07% of pixels |
| DirectML on a Radeon RX 580 vs PyTorch CPU, PHerc. 0139 segment w035 (real data) | at most 1/255 |
| This version vs the first version, both on DirectML, whole w035 segment (real data) | 100.0000% identical pixels, at most 1/255; identical zero areas |

The first four rows were measured on Linux against villa commit `f182f60`, on a synthetic
surface volume with a random-weight model (`tests/make_synthetic.py`), because they test
the code path, not the science. Reproduce with `tests/run_parity.sh`.
**Not yet verified:** bit-level parity with the official command on real scroll data.

## Speed

Radeon RX 580 8 GB, Ryzen 5 2600, checkpoint `scrollprize/ink_9um`
`hybrid_3d2d-seed42/step-075000.pth`, PHerc. 0139 w035 at 9.362 µm (5820 × 5240 px):

| Backend | Per 17 × 128 × 128 patch | Whole segment |
|---|---|---|
| PyTorch, 6 CPU threads (machine busy with other jobs) | 0.18–0.26 s | about 25 min |
| ONNX Runtime DirectML | 0.015 s | 3 min |

Measured on 2026-12-09 with the first version of this script. On 2026-12-11 this version ran the
whole segment on DirectML in 183 s including `--row-sleep 0.5` (90 rows, 6458 patches: blocks
that are empty at pyramid level 3 are skipped, as in `infer.py`).

## Install (Windows, Python 3.14)

```powershell
git clone --depth 1 https://github.com/ScrollPrize/villa.git
python -m venv venv
venv\Scripts\pip install torch numpy "zarr>=3" numcodecs tifffile imagecodecs pillow einops timm huggingface_hub onnx onnxruntime-directml
```

`pip install torch` from PyPI gives the CPU build on Windows, which is what this tool uses.

## Use

```powershell
venv\Scripts\python ink_infer_lite.py <surface-volume.zarr> <checkpoint.pth> <out.tif> --villa villa --backend dml --batch-size 16
```

- `--backend torch` (CPU), `dml` (DirectML GPU), `onnx` (ONNX Runtime on the CPU).
- `--roi ROW_START ROW_STOP COL_START COL_STOP`, `--overlap`, `--stride`, `--layer-start`,
  `--layer-end`, `--direction forward|reverse` mean what they mean in `infer.py`.
- `--row-sleep 0.5` lowers sustained GPU load. If the GPU driver resets mid-run
  (`887A0005`), the tool rebuilds the session and, after two failures, finishes on the CPU.
- Next to `<out.tif>` it writes a log, a PNG, a contrast-stretched PNG and a max projection
  of the input (`--no-previews` turns the pictures off).

## Limits

- Flat (2.5D) checkpoints with `robust_mad` (1/99) or `divide` 255 normalization only: the
  `ink_9um` family, Reader v2/v3-style hybrids. No native-3D checkpoints.
- Local Zarr only; no `s3://` or `https://` volumes.
- No `--mask-path`, `--tta-mirror`, ensembles or `--folder` mode.
- It imports model code from a villa checkout, so a villa refactor can break it.

## Data and licence

Code: MIT. The scroll data and anything derived from it follow the Vesuvius Challenge data
terms (CC BY-NC 4.0 for the scans used here); see <https://scrollprize.org/data>.
This repository contains no scroll data and no model weights.
