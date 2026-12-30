"""Print compact status table of all completed and running paper_bench jobs."""
import glob
import json
from pathlib import Path

rows = []
for p in sorted(glob.glob("runs/paper_bench/results/*/*/result.json")):
    r = json.loads(Path(p).read_text())
    h = r["history"]
    last_val = h[-1]["val_top1"]
    rows.append((r["n_per_class"], r["model"], r))

rows.sort(key=lambda x: (x[0], -x[2]["test"]["top1"]))
print(f"{'N/cls':>5} | {'Model':15s} | {'BestEp':>6} | {'Val1':>7} | {'LastV':>7} | {'Test1':>7} | {'Test5':>7} | {'Sec':>5}")
print("-" * 78)
for n, m, r in rows:
    last_v = r["history"][-1]["val_top1"]
    print(f"{n:5d} | {m:15s} | {r['best_epoch']:2d}/{r['epochs']:<3d} | {r['best_val_top1']*100:6.2f}% | "
          f"{last_v*100:6.2f}% | {r['test']['top1']*100:6.2f}% | {r['test']['top5']*100:6.2f}% | {r['total_sec']:5.0f}")
