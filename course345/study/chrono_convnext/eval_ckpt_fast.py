"""Standalone fast evaluator for any saved finetune_224 best_bf16.pt -> 103.5k val/test top-15 (1v & 2v Flip-TTA)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from finetune_224 import build_backbone, evaluate_vision
from train import CompactVectorData, sha256_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["convnext_tiny", "resnet50"], required=True)
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--best-ckpt", type=Path, required=True)
    ap.add_argument("--vec-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--side", type=int, default=224)
    ap.add_argument("--eval-batch", type=int, default=384)
    ap.add_argument("--mem-frac", type=float, default=0.18)
    args = ap.parse_args()

    t0 = time.monotonic()
    if args.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    m = build_backbone(args.arch, args.init_ckpt)
    sd = torch.load(args.best_ckpt, map_location="cpu", weights_only=True)
    m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
    m = m.cuda().to(memory_format=torch.channels_last).eval()
    n_params = sum(p.numel() for p in m.parameters())

    val = CompactVectorData(args.vec_dir / "val.npz", "val", "cuda")
    all_val = np.arange(len(val.ids))
    v1 = evaluate_vision(m, val, all_val, args.side, args.eval_batch, tta_flip=False, save_logits_top=15)
    v2 = evaluate_vision(m, val, all_val, args.side, args.eval_batch, tta_flip=True, save_logits_top=15)
    np.savez_compressed(args.out_dir / "val_top15_1view.npz", ids=val.ids, y=val.y, pred=v1.pop("pred_topk"), prob=v1.pop("prob_topk"))
    np.savez_compressed(args.out_dir / "val_top15_2view.npz", ids=val.ids, y=val.y, pred=v2.pop("pred_topk"), prob=v2.pop("prob_topk"))
    del val
    torch.cuda.empty_cache()

    test = CompactVectorData(args.vec_dir / "test.npz", "test", "cuda")
    all_test = np.arange(len(test.ids))
    t1 = evaluate_vision(m, test, all_test, args.side, args.eval_batch, tta_flip=False, save_logits_top=15)
    t2 = evaluate_vision(m, test, all_test, args.side, args.eval_batch, tta_flip=True, save_logits_top=15)
    np.savez_compressed(args.out_dir / "test_top15_1view.npz", ids=test.ids, y=test.y, pred=t1.pop("pred_topk"), prob=t1.pop("prob_topk"))
    np.savez_compressed(args.out_dir / "test_top15_2view.npz", ids=test.ids, y=test.y, pred=t2.pop("pred_topk"), prob=t2.pop("prob_topk"))

    hist_p = args.out_dir / "history.json"
    hist = json.loads(hist_p.read_text()) if hist_p.exists() else []
    res = dict(
        model=f"Ours-{args.arch}-{args.side}px",
        params=n_params, side=args.side,
        epochs=len(hist) if hist else 1,
        best_sha256=sha256_file(args.best_ckpt),
        eval_sec=round(time.monotonic() - t0, 1),
        val_1view=v1, val_2view=v2, test_1view=t1, test_2view=t2, history=hist,
    )
    (args.out_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[DONE {res['model']}] TEST 1v={t1['top1']*100:.3f}% (Top5={t1['top5']*100:.3f}%) | 2v-Flip={t2['top1']*100:.3f}% (Top5={t2['top5']*100:.3f}%) | {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
