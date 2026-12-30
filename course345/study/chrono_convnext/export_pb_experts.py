"""Export 103.5k val & test top-15 predictions for our existing paper_bench N=1400 Pure-Ours experts.

Uses the exact paper_bench data pipeline & checkpoints (zero QuickDraw external weights):
  - ours_coord    (0.80M pure coordinate Transformer, 80.73% — highest cross-modal diversity!)
  - ours_convnext (128px ConvNeXt-Tiny, 83.06% — multi-scale reference)
  - ours_r50      (128px ResNet-50, 82.34% — multi-scale reference)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

PB_DIR = Path("/root/gpufree-data/cs182_fast345_dec28/runs/paper_bench")
REPO_ROOT = Path("/root/gpufree-data/cs182_fast345_dec28")
sys.path.insert(0, str(PB_DIR))
sys.path.insert(0, str(REPO_ROOT))

from data import FullSketchData, render_image_batch  # type: ignore
from models import build_model  # type: ignore
from run_bench import MODEL_SPECS  # type: ignore


@torch.inference_mode()
def export_one(model, spec: dict, data: FullSketchData, save_path: Path, topk: int = 15, batch: int = 512) -> dict:
    model.eval()
    rows = np.arange(len(data.n))
    batches = data.length_batches(rows, batch)
    pred_k = np.empty((len(data.n), topk), dtype=np.int16)
    prob_k = np.empty((len(data.n), topk), dtype=np.float16)
    top1 = top5 = total = 0
    for br in batches:
        x, length, y = data.make_point_batch(br, aug_mode="none", rng_gpu=None)
        if spec["kind"] == "image":
            img = render_image_batch(x, length, mode=spec["render"], side=128, training=False, rng_gpu=None)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(img)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, length)
        probs = logits.float().softmax(dim=1)
        vals, idx = probs.topk(topk, dim=1)
        top1 += int((idx[:, 0] == y).sum().item())
        top5 += int((idx[:, :5] == y[:, None]).any(dim=1).sum().item())
        total += len(br)
        pred_k[br] = idx.cpu().numpy().astype(np.int16)
        prob_k[br] = vals.cpu().numpy().astype(np.float16)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(save_path, ids=data.ids, y=data.y, pred=pred_k, prob=prob_k)
    return dict(n=total, top1_correct=top1, top5_correct=top5, top1=top1 / total, top5=top5 / total)


def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.10)
    t0 = time.monotonic()
    os.chdir(REPO_ROOT)
    out_root = Path("/root/cs182_chrono/out_pb_cache")
    va = FullSketchData("val", "cuda")
    te = FullSketchData("test", "cuda")

    summary = {}
    for name in ("ours_coord", "ours_convnext", "ours_r50"):
        ckpt = PB_DIR / "results" / name / "n1400" / "best.pt"
        spec = MODEL_SPECS[name]
        m = build_model(name)
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        m.load_state_dict(sd, strict=True)
        m = m.cuda()
        if spec["kind"] == "image":
            m = m.to(memory_format=torch.channels_last)
        ts = time.monotonic()
        vm = export_one(m, spec, va, out_root / name / "val_top15_1view.npz", topk=15, batch=512)
        tm = export_one(m, spec, te, out_root / name / "test_top15_1view.npz", topk=15, batch=512)
        dt = time.monotonic() - ts
        summary[name] = dict(val=vm, test=tm, sec=round(dt, 1))
        print(f"[EXPORTED] {name:15s} | val={vm['top1']*100:.3f}% | test={tm['top1']*100:.3f}% (Top5={tm['top5']*100:.3f}%) | {dt:.1f}s", flush=True)
        del m
        torch.cuda.empty_cache()

    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Exported 3 paper_bench Pure-Ours experts in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
