"""Export a trained Tagger checkpoint (.npz) to ONNX opset-17 + model.json.

Produces exports directly loadable by ``privacy_engine.PrivacyEngine(model=dir)``
or ``privacy_engine.detectors.NativeOnnxDetector.from_path(dir)``.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from privacy_engine.detectors.features import VERSION, WIDTH
from privacy_engine.taxonomy import CATEGORIES

from .model import LARGE, LARGE_V2, REGULAR, SMALL, Shape, load_npz_state, nparams

PRESETS = {
    "small": SMALL,
    "regular": REGULAR,
    "large": LARGE,
    "large_v2": LARGE_V2,
}


def export_onnx(
    npz_path: Path,
    out_dir: Path,
    cfg: Shape,
    *,
    name: str = "native",
    source: str = "custom",
    depth: int | None = None,
    floor: float = 0.36,
    risk_cut: float = 0.72,
    temperature: float = 1.0,
    quantize_int8: bool = False,
) -> dict:
    import torch
    from torch import nn

    net = load_npz_state(npz_path, cfg)
    passes = cfg.steps if depth is None else depth

    class Graph(nn.Module):
        def __init__(self, model, steps):
            super().__init__()
            self.engine = model
            self.passes = steps

        def forward(self, tokens):
            mask = torch.ones_like(tokens[:, :, 0], dtype=torch.bool)
            return self.engine(tokens, mask, steps=self.passes)[-1]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "detector.onnx"
    graph = Graph(net, passes).eval()
    sample = torch.ones((1, 13, WIDTH), dtype=torch.long)

    with torch.no_grad():
        torch.onnx.export(
            graph,
            (sample,),
            str(fp32_path),
            dynamo=False,
            input_names=["tokens"],
            output_names=["scores"],
            opset_version=17,
            dynamic_axes={
                "tokens": {0: "batch", 1: "positions"},
                "scores": {0: "batch", 1: "positions"},
            },
            do_constant_folding=True,
        )

    final_path = fp32_path
    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        tmp_fp32 = out_dir / "detector-fp32.tmp.onnx"
        fp32_path.replace(tmp_fp32)
        quantize_dynamic(
            str(tmp_fp32),
            str(final_path),
            per_channel=True,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gather"],
        )
        tmp_fp32.unlink()

    digest = sha256(final_path.read_bytes()).hexdigest()
    manifest = {
        "name": name,
        "parameters": nparams(net),
        "features": VERSION,
        "format": "onnx-17",
        "input_width": WIDTH,
        "depth": passes,
        "source": source,
        "categories": list(CATEGORIES),
        "decoder": {
            "floor": float(floor),
            "risk_cut": float(risk_cut),
            "temperature": float(temperature),
        },
        "sha256": digest,
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    (out_dir / "model.json").write_bytes(manifest_bytes)
    manifest_pin = sha256(manifest_bytes).hexdigest()
    return {"manifest": manifest, "manifest_sha256": manifest_pin, "onnx": str(final_path)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path, help="Path to .npz state dictionary")
    p.add_argument("out_dir", type=Path, help="Destination directory for detector.onnx and model.json")
    p.add_argument("--preset", choices=tuple(PRESETS), default="large")
    p.add_argument("--name", default="native")
    p.add_argument("--source", default="custom")
    p.add_argument("--depth", type=int)
    p.add_argument("--floor", type=float, default=0.36)
    p.add_argument("--risk-cut", type=float, default=0.72)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--int8", action="store_true", help="Apply dynamic INT8 quantization")
    args = p.parse_args(argv)
    info = export_onnx(
        args.checkpoint,
        args.out_dir,
        PRESETS[args.preset],
        name=args.name,
        source=args.source,
        depth=args.depth,
        floor=args.floor,
        risk_cut=args.risk_cut,
        temperature=args.temperature,
        quantize_int8=args.int8,
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
