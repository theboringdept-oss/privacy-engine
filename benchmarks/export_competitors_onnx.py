"""Export Apache-2.0 Hugging Face token-classification competitors to ONNX INT8.

Used solely for fair apples-to-apples CPU benchmarking (zero PyTorch at
inference time) under ``local/models/competitors/`` (gitignored). Does NOT
redistribute any third-party weights.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import urllib.request

import numpy as np


def _download(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "privacy-engine-bench"})
    with urllib.request.urlopen(req, timeout=180) as r:
        dst.write_bytes(r.read())


def export_hf_to_onnx_i8(
    model_id: str,
    out_dir: Path,
    *,
    revision: str | None = None,
    max_verify_len: int = 64,
    threads: int = 4,
):
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    final_i8 = out_dir / "model.i8.onnx"
    if final_i8.exists() and (out_dir / "config.json").exists() and (out_dir / "tokenizer.json").exists():
        print(f"SKIP {model_id} -> {final_i8} ({final_i8.stat().st_size/1e6:.1f} MB)", flush=True)
        return

    torch.set_num_threads(threads)
    hf_kw = {"revision": revision} if revision else {}
    print(f"Loading {model_id} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, **hf_kw)
    mdl = AutoModelForTokenClassification.from_pretrained(model_id, use_safetensors=True, **hf_kw).eval()

    # Save tokenizer.json + config.json for eval_suite.py kind=onnx_hf_ner
    tok.backend_tokenizer.save(str(out_dir / "tokenizer.json"))
    cfg_dict = mdl.config.to_dict()
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    # Determine whether model accepts token_type_ids
    has_tti = "token_type_ids" in tok("hello world", return_tensors=None)
    sample_ids = torch.ones((1, 16), dtype=torch.long)
    sample_mask = torch.ones((1, 16), dtype=torch.long)

    class _Wrap(torch.nn.Module):
        def __init__(self, m, tti_flag):
            super().__init__()
            self.m = m
            self.tti_flag = tti_flag

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            if self.tti_flag:
                return self.m(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    wrap = _Wrap(mdl, has_tti).eval()
    tmp_dir = out_dir / ".tmp_fp32"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = tmp_dir / "model.fp32.onnx"
    if has_tti:
        inputs = (sample_ids, sample_mask, torch.zeros((1, 16), dtype=torch.long))
        input_names = ["input_ids", "attention_mask", "token_type_ids"]
        dyn = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "token_type_ids": {0: "batch", 1: "seq"},
            "logits": {0: "batch", 1: "seq"},
        }
    else:
        inputs = (sample_ids, sample_mask)
        input_names = ["input_ids", "attention_mask"]
        dyn = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch", 1: "seq"},
        }

    print(f"Exporting FP32 ONNX -> {fp32_path} ...", flush=True)
    with torch.no_grad():
        torch.onnx.export(
            wrap,
            inputs,
            str(fp32_path),
            dynamo=False,
            input_names=input_names,
            output_names=["logits"],
            opset_version=17,
            dynamic_axes=dyn,
            do_constant_folding=True,
        )

    # Verify FP32 parity against PyTorch
    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_inputs = {i.name for i in sess.get_inputs()}
    rng = np.random.default_rng(7)
    ids_np = rng.integers(5, min(mdl.config.vocab_size, 25000), size=(1, max_verify_len), dtype=np.int64)
    mask_np = np.ones((1, max_verify_len), dtype=np.int64)
    feed = {"input_ids": ids_np, "attention_mask": mask_np}
    with torch.no_grad():
        if has_tti:
            tti_np = np.zeros((1, max_verify_len), dtype=np.int64)
            if "token_type_ids" in ort_inputs:
                feed["token_type_ids"] = tti_np
            pt = wrap(torch.from_numpy(ids_np), torch.from_numpy(mask_np), torch.from_numpy(tti_np)).numpy()
        else:
            pt = wrap(torch.from_numpy(ids_np), torch.from_numpy(mask_np)).numpy()
    (ox,) = sess.run(["logits"], feed)
    diff = float(np.max(np.abs(pt - ox)))
    del sess
    print(f"  FP32 size={fp32_path.stat().st_size/1e6:.1f} MB parity_max_diff={diff:.6f}", flush=True)

    print(f"Quantizing dynamic INT8 (MatMul) -> {final_i8} ...", flush=True)
    quantize_dynamic(
        str(fp32_path),
        str(final_i8),
        per_channel=True,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul"],
    )
    print(f"  INT8 size={final_i8.stat().st_size/1e6:.1f} MB", flush=True)
    # Remove intermediate FP32 graph and any external .onnx_data shards
    shutil.rmtree(tmp_dir, ignore_errors=True)
    del mdl, wrap


def download_gravitee_official_onnx(out_dir: Path):
    base = "https://huggingface.co/gravitee-io/bert-small-pii-detection/resolve/main"
    for fn in ("config.json", "tokenizer.json", "model.quant.onnx"):
        dst = out_dir / fn
        if dst.exists() and dst.stat().st_size > 0:
            print(f"SKIP {dst} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
            continue
        print(f"DL   {base}/{fn} -> {dst}", flush=True)
        _download(f"{base}/{fn}", dst)
        print(f"  OK {dst.stat().st_size/1e6:.1f} MB", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-root", type=Path, default=Path("local/models/competitors"))
    p.add_argument("--only", help="Comma-separated keys: gravitee,small,base,large")
    args = p.parse_args(argv)
    want = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else {"gravitee", "small", "base", "large"}

    if "gravitee" in want:
        download_gravitee_official_onnx(args.out_root / "gravitee-bert-small-i8")
    if "small" in want:
        export_hf_to_onnx_i8("OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1", args.out_root / "openmed-small-44m-onnx-i8")
    if "base" in want:
        export_hf_to_onnx_i8("OpenMed/OpenMed-PII-SuperClinical-Base-184M-v1", args.out_root / "openmed-base-184m-onnx-i8")
    if "large" in want:
        export_hf_to_onnx_i8("OpenMed/OpenMed-PII-SuperClinical-Large-434M-v1", args.out_root / "openmed-large-434m-onnx-i8")


if __name__ == "__main__":
    main()
