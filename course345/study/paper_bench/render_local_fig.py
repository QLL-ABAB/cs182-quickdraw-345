"""Render publication-grade 300-DPI sample-efficiency figures on Windows from summary_full.json."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def adjust_y_labels(items: list[tuple[float, str, str, bool]], min_gap: float = 1.05) -> list[tuple[float, float, str, str, bool]]:
    """Prevent right-side end-of-curve label collisions via greedy vertical relaxation."""
    # items: (y_true, text, color, bold)
    sorted_items = sorted(items, key=lambda x: x[0])
    ys = [x[0] for x in sorted_items]
    # Upward pass
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < min_gap:
            ys[i] = ys[i - 1] + min_gap
    # Downward pass to stay centered around original positions
    for i in range(len(ys) - 2, -1, -1):
        if ys[i + 1] - ys[i] < min_gap:
            ys[i] = ys[i + 1] - min_gap
    return [(orig[0], y_adj, orig[1], orig[2], orig[3]) for orig, y_adj in zip(sorted_items, ys)]


def render_figures(summary_path: Path, out_dir: Path) -> tuple[Path, Path]:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    s = json.loads(summary_path.read_text(encoding="utf-8"))
    budgets = s["budgets"]  # [100, 350, 700, 1400]
    models = s["models"]
    dual = s["dual"]
    paired = s["paired_same_budget"]

    styles = {
        "ours_dual_cnx":  dict(label="Ours-Dual (ConvNeXt + 0.8M Coord, 0.65:0.35)", color="#6A1B9A", ls=":",  lw=2.3, mk="D", ms=6.2, z=7, bold=True),
        "ours_convnext":  dict(label="Ours-Vision (ConvNeXt-T + 3ch时空笔序 + drift32, 28.1M)", color="#C62828", ls="-",  lw=3.0, mk="o", ms=7.8, z=6, bold=True),
        "ours_r50":       dict(label="Ours-Vision (ResNet-50 + 3ch时空笔序 + drift32, 24.2M)",  color="#EF6C00", ls="-",  lw=2.6, mk="s", ms=7.2, z=5, bold=True),
        "sketch_r2cnn":   dict(label="Sketch-R2CNN (TVCG'20, BiLSTM+8chNLR+R50 IN-V2, 32.7M)",  color="#1565C0", ls="--", lw=2.2, mk="v", ms=7.0, z=4, bold=False),
        "vanilla_r50":    dict(label="Vanilla ResNet-50 (IN-V2 灰度单变量对照, 24.2M)",          color="#546E7A", ls="--", lw=2.0, mk="P", ms=6.8, z=3, bold=False),
        "ours_coord":     dict(label="Ours-Coord (纯课程从零 + drift32, 仅 0.80M)",              color="#B8860B", ls="-",  lw=2.2, mk="*", ms=8.5, z=4, bold=True),
        "sketchxai_base": dict(label="SketchXAI-Base (CVPR'23, ViT-B IN-21k, 90.2M)",           color="#2E7D32", ls="-.", lw=2.1, mk="X", ms=7.0, z=3, bold=False),
        "sketchxai_tiny": dict(label="SketchXAI-Tiny (CVPR'23, ViT-T IN-21k, 5.7M)",            color="#66BB6A", ls="-.", lw=2.0, mk="x", ms=7.0, z=3, bold=False),
        "sketchanet":     dict(label="Sketch-a-Net (IJCV'17, 从零经典草图 CNN, 3.3M)",           color="#6D4C41", ls=":",  lw=2.0, mk="^", ms=6.5, z=2, bold=False),
    }

    # =========================================================================
    # Figure 1: Dual-panel main figure (Sample Efficiency Curve + Paired Net Gain)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.0, 6.8), dpi=300, gridspec_kw={"width_ratios": [1.38, 1.0]}
    )
    fig.patch.set_facecolor("#FAF8F4")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#444444")
        ax.spines["bottom"].set_color("#444444")
        ax.grid(True, linestyle="--", alpha=0.35, color="#BDBDBD")

    # --- Panel A: Learning Curves ---
    order = [
        "ours_dual_cnx", "ours_convnext", "ours_r50",
        "sketch_r2cnn", "vanilla_r50", "ours_coord",
        "sketchxai_base", "sketchxai_tiny", "sketchanet",
    ]
    end_labels = []
    for key in order:
        st = styles[key]
        src = dual[key] if key in dual else models.get(key, {})
        xs = [b for b in budgets if str(b) in src]
        ys = [src[str(b)]["test_top1"] for b in xs]
        if not xs:
            continue
        ax1.plot(
            xs, ys, label=st["label"], color=st["color"], linestyle=st["ls"],
            linewidth=st["lw"], marker=st["mk"], markersize=st["ms"], zorder=st["z"],
            markeredgecolor="#FFFFFF" if st["mk"] not in ("x", "+") else st["color"],
            markeredgewidth=0.7,
        )
        short = {
            "ours_dual_cnx": "Dual",
            "ours_convnext": "Ours-ConvNeXt",
            "ours_r50": "Ours-R50",
            "sketch_r2cnn": "Sketch-R2CNN",
            "vanilla_r50": "Vanilla-R50",
            "ours_coord": "Ours-Coord",
            "sketchxai_base": "SketchXAI-B",
            "sketchxai_tiny": "SketchXAI-T",
            "sketchanet": "Sketch-a-Net",
        }[key]
        end_labels.append((ys[-1], f"{ys[-1]:.2f}% ({short})", st["color"], st["bold"]))

    # Annotate right-side values without overlap
    for y_orig, y_adj, txt, col, is_bold in adjust_y_labels(end_labels, min_gap=1.60):
        ax1.plot([1400 * 1.03, 1400 * 1.11], [y_orig, y_adj], color=col, lw=0.7, alpha=0.65)
        ax1.text(
            1400 * 1.13, y_adj, txt, color=col, fontsize=8.2,
            fontweight="bold" if is_bold else "normal", va="center", ha="left",
        )

    # Highlight 4x data efficiency vs SketchXAI (Ours-ConvNeXt @ 350 > SketchXAI @ 1400)
    y_cnx_350 = models["ours_convnext"]["350"]["test_top1"]
    y_sxb_1400 = models["sketchxai_base"]["1400"]["test_top1"]
    y_sxt_1400 = models["sketchxai_tiny"]["1400"]["test_top1"]
    y_sx_max = max(y_sxb_1400, y_sxt_1400)
    if y_cnx_350 >= y_sx_max:
        ax1.hlines(y_sx_max, 350, 1400, colors="#C62828", linestyles=":", linewidth=1.3, alpha=0.80)
        ax1.annotate(
            "", xy=(350, y_sx_max), xytext=(1400, y_sx_max),
            arrowprops=dict(arrowstyle="<->", color="#C62828", lw=1.3),
        )
        ax1.annotate(
            f"节省 4× 数据量\nOurs-ConvNeXt @350 ({y_cnx_350:.2f}%)\n> SketchXAI @1400 ({y_sx_max:.2f}%)",
            xy=(660, y_sx_max), xytext=(220, 56.0),
            fontsize=7.9, fontweight="bold", color="#B71C1C", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF3F0", edgecolor="#EF9A9A", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#C62828", lw=1.1, connectionstyle="arc3,rad=-0.15"),
        )

    # Highlight 2x data efficiency vs Vanilla-R50 (Ours-ConvNeXt @ 700 > Vanilla-R50 @ 1400)
    y_cnx_700 = models["ours_convnext"]["700"]["test_top1"]
    y_vr50_1400 = models["vanilla_r50"]["1400"]["test_top1"]
    if y_cnx_700 >= y_vr50_1400:
        ax1.annotate(
            f"节省 2× 数据量：Ours-ConvNeXt @50% ({y_cnx_700:.2f}%)\n> Vanilla-R50 @100% ({y_vr50_1400:.2f}%)",
            xy=(700, y_cnx_700), xytext=(220, 86.2),
            fontsize=7.8, fontweight="bold", color="#7F0000", ha="center",
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF8E1", edgecolor="#FFCC80", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#C62828", lw=1.1, connectionstyle="arc3,rad=-0.10"),
        )

    ax1.set_xscale("log")
    ax1.set_xticks(budgets)
    ax1.set_xticklabels(
        [f"{b}/类\n({b*345/1000:.0f}k, {b/1400*100:.0f}%)" for b in budgets], fontsize=9.2
    )
    ax1.set_xlim(85, 3250)
    ax1.set_ylim(38, 91.0)
    ax1.set_xlabel("每类训练草图数（括号内为 345 类总训练量与课程占比，严格嵌套子集）", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("完整图测试集 Top-1 准确率（%，n = 103,500）", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. 完整图拟合学习曲线：原论文官方起点 vs 我们的视觉基座", fontsize=11.8, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=7.5, framealpha=0.95, edgecolor="#DDDDDD", ncol=1)

    # --- Panel B: Zoomed Paired Net Gain vs Strong Visual Baselines ---
    bar_specs = [
        ("ours_r50_vs_vanilla_r50",    "Ours-R50 vs Vanilla-R50\n(同主干/同起点/零增参净增)", "#EF6C00"),
        ("ours_r50_vs_sketch_r2cnn",   "Ours-R50 vs Sketch-R2CNN\n(少 8.5M 参数、快 4×)",     "#1565C0"),
        ("ours_convnext_vs_sketch_r2cnn", "Ours-ConvNeXt vs Sketch-R2CNN\n(28.1M vs 32.7M)", "#C62828"),
        ("ours_convnext_vs_vanilla_r50",  "Ours-ConvNeXt vs Vanilla-R50\n(现代视觉基座总净增)", "#8E24AA"),
    ]
    x_pos = np.arange(len(budgets))
    bw = 0.195
    for idx_b, (pk, lab, col) in enumerate(bar_specs):
        vals, errs = [], []
        for b in budgets:
            rec = paired[pk][str(b)]
            vals.append(rec["delta_pp"])
            errs.append((rec["ci95_pp"][1] - rec["ci95_pp"][0]) / 2.0)
        off = (idx_b - (len(bar_specs) - 1) / 2.0) * bw
        bars = ax2.bar(
            x_pos + off, vals, width=bw * 0.90, yerr=errs, capsize=2.8,
            label=lab, color=col, alpha=0.90, edgecolor="#222222", linewidth=0.55,
            error_kw=dict(ecolor="#222222", lw=0.9),
        )
        for bar, val, err in zip(bars, vals, errs):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0, val + err + 0.06,
                f"+{val:.2f}" if val >= 0 else f"{val:.2f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col,
            )

    ax2.axhline(0.0, color="#333333", linewidth=1.0)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{b}/类\n({b*345/1000:.0f}k)" for b in budgets], fontsize=9.2)
    ax2.set_ylim(-0.22, 3.68)
    ax2.set_xlabel("每类训练草图数（同测试集 n = 103,500 逐图配对）", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("完整图 Top-1 配对净增 Δ（百分点，误差棒 = ±95% CI）", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. 强视觉基线精细配对净增（15/16 项显著 > 0；1400 档 R50/R2CNN 持平）", fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=7.5, framealpha=0.95, edgecolor="#DDDDDD", ncol=2)

    fig.suptitle(
        "Quick, Draw! 345 类完整图识别：数据量截取拟合消融（严格对齐各论文官方初始权重，零 QuickDraw 外部权重）",
        fontsize=13.2, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    p_main = out_dir / "fig_paper_bench_data_efficiency.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(p_main, dpi=300)
    plt.close(fig)

    # =========================================================================
    # Figure 2: Zoomed high-accuracy region (60% - 86%) for clean report insertion
    # =========================================================================
    fig2, ax = plt.subplots(figsize=(9.6, 5.8), dpi=300)
    fig2.patch.set_facecolor("#FAF8F4")
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, color="#BDBDBD")

    zoom_keys = ["ours_dual_cnx", "ours_convnext", "ours_r50", "sketch_r2cnn", "vanilla_r50", "ours_coord", "sketchxai_base", "sketchxai_tiny"]
    z_labels = []
    for key in zoom_keys:
        st = styles[key]
        src = dual[key] if key in dual else models.get(key, {})
        xs = [b for b in budgets if str(b) in src]
        ys = [src[str(b)]["test_top1"] for b in xs]
        ax.plot(
            xs, ys, label=st["label"], color=st["color"], linestyle=st["ls"],
            linewidth=st["lw"], marker=st["mk"], markersize=st["ms"], zorder=st["z"],
            markeredgecolor="#FFFFFF" if st["mk"] not in ("x", "+") else st["color"],
            markeredgewidth=0.7,
        )
        for xi, yi in zip(xs[:-1], ys[:-1]):
            if key == "ours_dual_cnx" and xi in (100, 350, 700):
                ax.text(xi, yi + 0.55, f"{yi:.1f}", fontsize=7.6, color=st["color"], ha="center", fontweight="bold")
            elif key == "ours_convnext" and xi in (100, 350, 700):
                ax.text(xi * 0.94, yi - 0.85, f"{yi:.1f}", fontsize=7.6, color=st["color"], ha="center", fontweight="bold")
            elif key == "vanilla_r50" and xi in (100, 350, 700):
                ax.text(xi * 1.05, yi - 0.90, f"{yi:.1f}", fontsize=7.5, color=st["color"], ha="center")
        short = {
            "ours_dual_cnx": "Ours-Dual",
            "ours_convnext": "Ours-ConvNeXt",
            "ours_r50": "Ours-R50",
            "sketch_r2cnn": "Sketch-R2CNN",
            "vanilla_r50": "Vanilla-R50",
            "ours_coord": "Ours-Coord(0.8M)",
            "sketchxai_base": "SketchXAI-Base",
            "sketchxai_tiny": "SketchXAI-Tiny",
        }[key]
        z_labels.append((ys[-1], f"{ys[-1]:.2f}% {short}", st["color"], st["bold"]))

    for y_orig, y_adj, txt, col, is_bold in adjust_y_labels(z_labels, min_gap=0.85):
        ax.plot([1400 * 1.03, 1400 * 1.10], [y_orig, y_adj], color=col, lw=0.7, alpha=0.65)
        ax.text(1400 * 1.12, y_adj, txt, color=col, fontsize=8.3,
                fontweight="bold" if is_bold else "normal", va="center", ha="left")

    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([f"{b}/类 ({b*345/1000:.0f}k)" for b in budgets], fontsize=9.5)
    ax.set_xlim(88, 3000)
    ax.set_ylim(60, 86.2)
    ax.set_xlabel("每类训练草图数（345 类嵌套分层采样，完整图测试集 n = 103,500）", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("完整图测试集 Top-1 准确率（%）", fontsize=10.5, fontweight="bold")
    ax.set_title("Quick, Draw! 345 类高分段放大视图（60%–86%）：同数据量下各架构拟合效率", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.95, edgecolor="#DDDDDD")
    fig2.tight_layout()
    p_zoom = out_dir / "fig_paper_bench_zoomed.png"
    fig2.savefig(p_zoom, dpi=300)
    plt.close(fig2)
    print("Rendered:", p_main, p_zoom)
    return p_main, p_zoom


if __name__ == "__main__":
    import sys
    sp = Path(sys.argv[1])
    od = Path(sys.argv[2])
    render_figures(sp, od)
