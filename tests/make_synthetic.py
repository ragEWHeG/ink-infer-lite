"""Build a synthetic surface volume and a random-weight checkpoint for code-path tests.

Not a scientific test: the weights are random. It exists so that the official
``infer.py`` and ``ink_infer_lite.py`` can be compared end to end (same patches,
same normalization, same blending) on a machine without scroll data.

Usage: python make_synthetic.py <villa> <out_dir> [--height 700 --width 900]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ink_infer_lite as lite  # noqa: E402


def write_pyramid(path: Path, volume: np.ndarray, levels: int = 4) -> None:
    """Zarr v2 group shaped like the published surface volumes (uint8, no compressor)."""
    import zarr
    group = zarr.open_group(str(path), mode="w", zarr_format=2)
    current = volume
    for level in range(levels):
        chunks = (current.shape[0], min(128, current.shape[1]), min(128, current.shape[2]))
        array = group.create_array(str(level), shape=current.shape, chunks=chunks, dtype="uint8",
                                   compressors=None, fill_value=0, chunk_key_encoding={"name": "v2", "separator": "/"})
        array[:] = current
        z, y, x = current.shape
        y2, x2 = y // 2 * 2, x // 2 * 2
        # Truncating mean pooling: faint borders vanish at low resolution, which is
        # exactly the case the occupancy scan has to treat the same way in both tools.
        current = current[:, :y2, :x2].reshape(z, y2 // 2, 2, x2 // 2, 2).mean(axis=(2, 4)).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("villa", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--height", type=int, default=700)
    parser.add_argument("--width", type=int, default=900)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    depth, height, width = 28, args.height, args.width
    yy, xx = np.mgrid[0:height, 0:width]
    fibres = 110 + 40 * np.sin(xx / 7.0) * np.cos(yy / 11.0) + 25 * np.sin(yy / 3.0)
    volume = np.clip(fibres[None] + rng.normal(0, 18, (depth, height, width))
                     + np.linspace(-20, 20, depth)[:, None, None], 1, 255).astype(np.uint8)
    # Ragged empty border, an interior hole, a flat (degenerate MAD) region and a faint speck.
    edge = (230 + 25 * np.sin(yy / 40.0)).astype(int)
    volume[:, xx < edge] = 0
    volume[:, (yy > height - 200) & (xx > width - 300)] = 0
    volume[:, 300:420, 500:640] = 0
    volume[:, 150:330, 350:530] = 77
    # Faint speck: nonzero at full resolution, gone at pyramid level 3 (occupancy skip).
    volume[10, 10, 5] = 3
    # Data only in a depth layer outside the model's 17-layer window: occupied at
    # low resolution, but the selected layers are empty (raw-empty skip).
    volume[0, height - 130:height - 20, 20:140] = 50
    write_pyramid(args.out_dir / "surface.zarr", volume)

    lite.use_villa(args.villa)
    import torch
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model
    config_path = (args.villa / "vesuvius" / "src" / "vesuvius" / "ink_detection" / "configs"
                   / "aligned21_hybrid_3d2d.json")
    mapping = json.loads(config_path.read_text())
    torch.manual_seed(args.seed)
    model = make_model(InkConfig.from_mapping(mapping))
    # The attention logits start at zero; perturb everything so the output has structure.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.02)
    torch.save({"model": model.state_dict(), "config": mapping, "step": 0}, args.out_dir / "random.pth")
    print("wrote", args.out_dir / "surface.zarr", "and", args.out_dir / "random.pth")


if __name__ == "__main__":
    main()
