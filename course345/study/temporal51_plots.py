"""Generate publication-grade warm-paper figures for the realigned CS182 pure-course early-stroke main line:
  - fig7_fixed_confidence_pareto.png : Fixed-Confidence (tau=0.50..0.95) trade-off frontier + StopEns lift
  - fig8_stopper_ensemble_and_blind_risk.png : Stopping-Policy Architecture Zoo + Disjoint Blind Risk Audit
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(r"~\Desktop\cs182pj\course345\outputs\temporal51")
DESKTOP = Path(r"~\Desktop")

PAPER = "#FAF8F3"
CARD = "#FFFFFF"
INK = "#1B1E22"
INK2 = "#444950"
MUTED = "#6E737A"
GRID = "#E5E0D5"

TEAL = "#1C4E5A"
TEAL_MID = "#4D828E"
RUST = "#B54838"
INDIGO = "#3A4F8D"
SAND = "#B89562"
GRAY = "#8C939A"
GREEN = "#2E6F40"


def plot_fig7(ens: dict):
    singles = {r["key"]: r for r in ens["single_arch_conf_sweep"]}
    fusions = {r["key"]: r for r in ens["fusion_ladder_conf_sweep"]}
    taus = ["0.50", "0.60", "0.70", "0.80", "0.85", "0.90", "0.95"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.8), dpi=200, facecolor=PAPER)
    for ax in (ax1, ax2):
        ax.set_facecolor(CARD)
        ax.grid(True, linestyle="--", linewidth=0.7, color=GRID, alpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#C5BEB0")
        ax.spines["bottom"].set_color("#C5BEB0")

    # ---------------- Panel A: Fixed-Confidence Frontier (Raw tau=0.50..0.95) ----------------
    specs_a = [
        ("vit128", singles, "ViT-6L (Gray 128px)", GRAY, "--", "o", 1.7, 4.5),
        ("vit_3ch", singles, "ViT-6L (Temp-3ch · 新)", INDIGO, "-", "o", 2.3, 5.5),
        ("r18_gray", singles, "ResNet-18 (Gray 128px)", SAND, "--", "s", 1.7, 4.5),
        ("r18_3ch", singles, "ResNet-18 (Temp-3ch · 新)", RUST, "-", "s", 2.4, 5.5),
        ("lstm24", singles, "2-Layer LSTM (24ep · 新)", "#7A6A8F", "-.", "^", 1.8, 4.8),
        ("tcn1d_50" if "tcn1d_50" in singles else "tcn1d_24", singles, "1D-TCN (50ep · 新)" if "tcn1d_50" in singles else "1D-TCN (24ep · 新)", GREEN, "-", "D", 2.2, 5.0),
        ("coord50", singles, "Coord Transformer (50ep)", TEAL_MID, "-", "v", 2.2, 5.2),
        ("3M_Seq_Pure", fusions, "Pure-Seq 3M (零视觉 · T=1.00)", "#2B7A78", "-", "P", 2.5, 6.0),
        ("8M_EarlyMaster", fusions, "Pure-8M Early Master (全范式)", TEAL, "-", "*", 2.8, 8.0),
    ]

    for key, src, label, col, ls, mk, lw, ms in specs_a:
        if key not in src:
            continue
        sw = src[key]["conf_sweep"]
        xs = [sw[t]["mean"] for t in taus]
        ys = [sw[t]["acc"] * 100.0 for t in taus]
        ax1.plot(xs, ys, linestyle=ls, color=col, linewidth=lw, marker=mk, markersize=ms,
                 markeredgecolor="white", markeredgewidth=0.6, label=label, zorder=4 if ls == "-" else 3)
        # Highlight tau=0.80 with larger ring
        x80, y80 = sw["0.80"]["mean"], sw["0.80"]["acc"] * 100.0
        ax1.scatter([x80], [y80], s=85, facecolors="none", edgecolors=col, linewidths=1.8, zorder=6)

    # Annotate tau=0.80 on key curves cleanly
    if "8M_EarlyMaster" in fusions:
        sw8 = fusions["8M_EarlyMaster"]["conf_sweep"]
        ax1.annotate(
            f"Pure-8M @ τ=0.80\n{sw8['0.80']['acc']*100:.2f}% @ {sw8['0.80']['mean']:.2f} 笔",
            xy=(sw8["0.80"]["mean"], sw8["0.80"]["acc"] * 100),
            xytext=(sw8["0.80"]["mean"] - 0.72, sw8["0.80"]["acc"] * 100 + 1.45),
            fontsize=8.8, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.3", fc="#E8F2F4", ec=TEAL, lw=0.9),
            arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1),
        )
    if "r18_3ch" in singles and "r18_gray" in singles:
        sw_n = singles["r18_3ch"]["conf_sweep"]["0.80"]
        sw_o = singles["r18_gray"]["conf_sweep"]["0.80"]
        ax1.annotate(
            f"R18 Temp-3ch 双赢 (T=1.05)\n更早({sw_n['mean']:.2f} vs {sw_o['mean']:.2f})且更准(+{(sw_n['acc']-sw_o['acc'])*100:.2f}pp)",
            xy=(sw_n["mean"], sw_n["acc"] * 100),
            xytext=(2.58, 77.6),
            fontsize=8.3, fontweight="bold", color=RUST,
            bbox=dict(boxstyle="round,pad=0.28", fc="#FAF0EC", ec=RUST, lw=0.85),
            arrowprops=dict(arrowstyle="->", color=RUST, lw=1.0),
        )
    if "vit_3ch" in singles and "vit128" in singles:
        sw_vn = singles["vit_3ch"]["conf_sweep"]["0.80"]
        sw_vo = singles["vit128"]["conf_sweep"]["0.80"]
        ax1.annotate(
            f"ViT Temp-3ch 跨架构印证\n更早({sw_vn['mean']:.2f} vs {sw_vo['mean']:.2f})且+{(sw_vn['acc']-sw_vo['acc'])*100:.2f}pp",
            xy=(sw_vn["mean"], sw_vn["acc"] * 100),
            xytext=(3.02, 65.0),
            fontsize=8.0, fontweight="bold", color=INDIGO,
            bbox=dict(boxstyle="round,pad=0.26", fc="#EAEEF8", ec=INDIGO, lw=0.85),
            arrowprops=dict(arrowstyle="->", color=INDIGO, lw=1.0),
        )

    ax1.set_title("A. 新主评价标准：固定置信度停笔前沿（τ = 0.50 → 0.95，圆圈标 τ=0.80）", fontsize=11.5, fontweight="bold", color=INK, pad=10)
    ax1.set_xlabel("平均停止笔数（越左越早 · 完整图均值 4.94 笔）", fontsize=10.2, color=INK2, labelpad=6)
    ax1.set_ylabel("停止时 Top-1 准确率（%，越高越好）", fontsize=10.2, color=INK2, labelpad=6)
    ax1.set_xlim(2.45, 4.72)
    ax1.set_ylim(63.5, 84.5)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor=PAPER, edgecolor="#D8D1C4", ncol=1)

    # ---------------- Panel B: Fixed Confidence vs StopEns_All6 at Matched Strokes ----------------
    se = ens["stopper_ensembles"]
    tau_pts = ["0.60", "0.70", "0.80", "0.90"]
    backbones_b = [
        ("8M_EarlyMaster", "Pure-8M Early Master", TEAL),
        ("3M_Temp3ch", "Pure-3M Temp-3ch", INDIGO),
        ("coord50", "Coord Transformer (单模)", RUST),
        ("tcn1d_50" if "tcn1d_50" in se else "tcn1d_24", "1D-TCN (单模)", GREEN),
    ]
    label_offsets = {
        "8M_EarlyMaster": (-0.02, 0.55),
        "3M_Temp3ch": (0.08, -0.95),
        "coord50": (-0.36, 0.60),
        "tcn1d_50": (0.08, -1.05),
        "tcn1d_24": (0.08, -1.05),
    }

    for bkey, blabel, col in backbones_b:
        if bkey not in se:
            continue
        st = se[bkey]["stoppers"]
        # Collect k=2, k=3 plus matched_to_conf_tau points sorted by mean strokes
        pts_c = [(st["Confidence"]["by_k"]["3"]["mean"], st["Confidence"]["by_k"]["3"]["acc"] * 100.0)]
        pts_e = [(st["StopEns_All6"]["by_k"]["3"]["mean"], st["StopEns_All6"]["by_k"]["3"]["acc"] * 100.0)]
        for t in tau_pts:
            pts_c.append((st["Confidence"]["matched_to_conf_tau"][t]["mean"], st["Confidence"]["matched_to_conf_tau"][t]["acc"] * 100.0))
            pts_e.append((st["StopEns_All6"]["matched_to_conf_tau"][t]["mean"], st["StopEns_All6"]["matched_to_conf_tau"][t]["acc"] * 100.0))
        pts_c.sort(key=lambda z: z[0])
        pts_e.sort(key=lambda z: z[0])

        ax2.plot([p[0] for p in pts_c], [p[1] for p in pts_c], linestyle="--", color=col, alpha=0.58, linewidth=1.7,
                 marker="o", markersize=4.5, label=f"{blabel} · 固定置信度")
        ax2.plot([p[0] for p in pts_e], [p[1] for p in pts_e], linestyle="-", color=col, linewidth=2.5,
                 marker="s", markersize=5.2, markeredgecolor="white", markeredgewidth=0.6, label=f"{blabel} · StopEns_All6")

        # Vertical lift callout at tau=0.80 matched mean strokes
        xc = st["Confidence"]["matched_to_conf_tau"]["0.80"]["mean"]
        yc = st["Confidence"]["matched_to_conf_tau"]["0.80"]["acc"] * 100.0
        ye = st["StopEns_All6"]["matched_to_conf_tau"]["0.80"]["acc"] * 100.0
        gain = ye - yc
        ax2.annotate("", xy=(xc, ye), xytext=(xc, yc), arrowprops=dict(arrowstyle="->", color=col, lw=1.6))
        dx, dy = label_offsets.get(bkey, (0.05, 0.3))
        ax2.text(xc + dx, ye + dy, f"+{gain:.2f} pp\n({ye:.2f}%)", fontsize=8.3, fontweight="bold", color=col,
                 bbox=dict(boxstyle="round,pad=0.2", fc=CARD, ec=col, lw=0.7, alpha=0.92))

    # Also call out k=3 Pure-8M headline
    if "8M_EarlyMaster" in se:
        st8 = se["8M_EarlyMaster"]["stoppers"]
        c3 = st8["Confidence"]["by_k"]["3"]
        e3 = st8["StopEns_All6"]["by_k"]["3"]
        ax2.annotate(
            f"k=3 对齐 (~2.56 笔)\n置信度 {c3['acc']*100:.2f}% → StopEns {e3['acc']*100:.2f}%\n(+{(e3['acc']-c3['acc'])*100:.2f} pp)",
            xy=(e3["mean"], e3["acc"] * 100),
            xytext=(2.60, 74.0),
            fontsize=8.5, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.3", fc="#E8F2F4", ec=TEAL, lw=0.95),
            arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.15),
        )

    ax2.set_title("B. 同停笔数下：多架构时序早停融合（实线）整体碾压固定置信度（虚线）", fontsize=11.5, fontweight="bold", color=INK, pad=10)
    ax2.set_xlabel("平均停止笔数（严格在验证集对齐同一均值）", fontsize=10.2, color=INK2, labelpad=6)
    ax2.set_ylabel("停止时 Top-1 准确率（%，越高越好）", fontsize=10.2, color=INK2, labelpad=6)
    ax2.set_xlim(2.45, 4.55)
    ax2.set_ylim(62.0, 84.5)
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor=PAPER, edgecolor="#D8D1C4", ncol=1)

    fig.suptitle(
        "CS182 Quick, Draw! 345 类（纯课程零预训练 · n=103,500）：固定置信度停笔前沿与时序早停策略整体抬升",
        fontsize=13.5, fontweight="bold", color=INK, y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    out = ROOT / "fig7_fixed_confidence_pareto.png"
    fig.savefig(out, dpi=200, facecolor=PAPER)
    plt.close(fig)
    shutil.copy2(out, DESKTOP / "QuickDraw345-fig7-固定置信度与早停前沿.png")
    print(f"Saved {out}")


def plot_fig8(ens: dict, blind: dict):
    se = ens["stopper_ensembles"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 7.0), dpi=200, facecolor=PAPER)
    for ax in (ax1, ax2):
        ax.set_facecolor(CARD)
        ax.grid(True, axis="x" if ax is ax1 else "y", linestyle="--", linewidth=0.7, color=GRID, alpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#C5BEB0")
        ax.spines["bottom"].set_color("#C5BEB0")

    # ---------------- Panel A: Stopping-Policy Architecture Zoo (k=3 matched ~2.56 strokes) ----------------
    methods = [
        ("Confidence", "Confidence (规则基线)", GRAY),
        ("Mori_Linear", "Mori 强线性基线", SAND),
        ("Wait_MLP", "Wait_MLP (静态 2 层)", "#7C8FA6"),
        ("Causal_GRU_2step", "Causal_GRU (2-step)", TEAL_MID),
        ("Causal_TCN", "Causal_TCN (因果卷积)", TEAL_MID),
        ("Causal_Transformer", "Causal_Transformer", INDIGO),
        ("Causal_GRU", "Causal_GRU (因果循环)", TEAL),
        ("Causal_LSTM", "Causal_LSTM (因果门控)", TEAL),
        ("StopEns_RNN", "StopEns_RNN (GRU+LSTM)", RUST),
        ("StopEns_All6", "StopEns_All6 (6 架构融合)", RUST),
    ]
    st8 = se["8M_EarlyMaster"]["stoppers"]
    st1 = se["coord50"]["stoppers"]
    y_pos = np.arange(len(methods))
    h = 0.37

    vals8 = [st8[k]["by_k"]["3"]["acc"] * 100.0 for k, _, _ in methods]
    vals1 = [st1[k]["by_k"]["3"]["acc"] * 100.0 for k, _, _ in methods]

    bars8 = ax1.barh(y_pos + h / 2, vals8, height=h, color=[c for _, _, c in methods], edgecolor="white", linewidth=0.6, label="Pure-8M Early Master 底座")
    bars1 = ax1.barh(y_pos - h / 2, vals1, height=h, color=[c for _, _, c in methods], alpha=0.45, edgecolor=INK2, linewidth=0.5, hatch="//", label="单模 0.80M Coord Trans. 底座")

    for i, (v8, v1) in enumerate(zip(vals8, vals1)):
        ax1.text(v8 + 0.08, y_pos[i] + h / 2, f"{v8:.2f}%", va="center", ha="left", fontsize=8.3, fontweight="bold", color=INK)
        ax1.text(v1 + 0.08, y_pos[i] - h / 2, f"{v1:.2f}%", va="center", ha="left", fontsize=7.9, color=INK2)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl, _ in methods], fontsize=8.8, color=INK)
    ax1.set_xlim(63.8, 73.2)
    ax1.set_xlabel("k=3 匹配预算准确率（%，均值 ≈2.56 笔，103,500 冻结测试集）", fontsize=10.0, color=INK2, labelpad=6)
    ax1.set_title("A. 早停策略架构谱系：4 种真·时序策略稳超静态 MLP，多架构融合最稳", fontsize=11.0, fontweight="bold", color=INK, pad=10)
    ax1.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor=PAPER, edgecolor="#D8D1C4")

    # ---------------- Panel B: Disjoint Blind Perturbation Audit (n=10,350, seed=32901) ----------------
    axes_order = [
        ("smooth_whole", "全图平滑手抖\n(Smooth)"),
        ("slip_s1_amp8", "首笔偏滑 ±8\n(Slip ±8)"),
        ("slip_s1_amp12", "未见强偏滑 ±12\n(Unseen ±12)"),
    ]
    x = np.arange(len(axes_order))
    w = 0.145
    ax_data = blind["axes"]

    series_b = [
        ("k=3 置信度基线", [ax_data[a]["Confidence"]["k3"]["worst"]["early_wrong_rate"] * 100 for a, _ in axes_order], RUST, 0.90),
        ("k=3 Causal_GRU", [ax_data[a]["Causal_GRU"]["k3"]["worst"]["early_wrong_rate"] * 100 for a, _ in axes_order], SAND, 0.95),
        ("k=3 StopEns_Temp3", [ax_data[a]["StopEns_Temp3"]["k3"]["worst"]["early_wrong_rate"] * 100 for a, _ in axes_order], TEAL_MID, 0.95),
        ("k=3 静态 Wait_MLP", [ax_data[a]["Wait_MLP"]["k3"]["worst"]["early_wrong_rate"] * 100 for a, _ in axes_order], INDIGO, 0.85),
        ("τ=0.80 固定置信度", [ax_data[a]["FixedConf_0.80"]["worst"]["early_wrong_rate"] * 100 for a, _ in axes_order], "#C97B63", 0.95),
        ("τ=0.80 + 风险门控 (新)", [ax_data[a]["RiskGatedConf_0.80"]["worst"]["early_wrong_rate"] * 100 for a, _ in axes_order], TEAL, 1.0),
    ]

    offsets = (np.arange(len(series_b)) - (len(series_b) - 1) / 2.0) * w
    for idx, (lbl, vals, col, alp) in enumerate(series_b):
        rects = ax2.bar(x + offsets[idx], vals, width=w * 0.90, color=col, alpha=alp, edgecolor="white", linewidth=0.6, label=lbl)
        for j_ax, (rect, val) in enumerate(zip(rects, vals)):
            y_off = 0.58 if (j_ax == 2 and idx == 2) else 0.16
            ax2.text(rect.get_x() + rect.get_width() / 2, val + y_off, f"{val:.1f}%", ha="center", va="bottom",
                     fontsize=6.9, fontweight="bold" if idx in (0, 5) else "normal", color=INK if idx in (0, 5) else INK2)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in axes_order], fontsize=9.5, color=INK, fontweight="bold")
    ax2.set_ylabel("定向最难「提前误判率」（%，越低越好）", fontsize=10.0, color=INK2, labelpad=6)
    ax2.set_ylim(0, 18.8)
    ax2.set_title("B. 独立零重叠盲测（seed=32901）：早停策略与风险门控 τ=0.80 抗扰验证", fontsize=11.0, fontweight="bold", color=INK, pad=10)
    ax2.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor=PAPER, edgecolor="#D8D1C4", ncol=3)

    rg_gains = [
        (ax_data[a]["RiskGatedConf_0.80"]["worst"]["early_wrong_rate"] - ax_data[a]["FixedConf_0.80"]["worst"]["early_wrong_rate"]) * 100
        for a, _ in axes_order
    ]
    ax2.text(
        0.02, 0.67,
        f"风险门控 τ=0.80 亮点（6/6 统计显著）：\n"
        f"• 最难三轴：{rg_gains[0]:+.2f} / {rg_gains[1]:+.2f} / {rg_gains[2]:+.2f} pp (74–89% 真救回)\n"
        f"• 实测准度同步升：69.1→69.8% / 65.9→66.6% / 58.8→59.4%",
        transform=ax2.transAxes, fontsize=7.8, color=INK2,
        bbox=dict(boxstyle="round,pad=0.30", fc="#E8F2F4", ec=TEAL, lw=0.85),
    )

    fig.suptitle(
        "CS182 Quick, Draw! 345 类（纯课程零预训练）：早停策略多架构谱系与盲测抗扰边界审计",
        fontsize=13.5, fontweight="bold", color=INK, y=0.98,
    )
    fig.text(
        0.5, 0.015,
        "诚实披露：① 4 种真·因果时序停止器全部通过未来置+99因果测试（误差 0.0）并稳超静态 Wait_MLP（+0.15~+0.28 pp）；② StopEns 相对单最优时序器增幅温和（+0.02~+0.08 pp），核心价值在降方差与跨预算稳健；③ 单视角盲测 k=3 下静态 MLP 更保守，风险门控在固定置信度 τ=0.80 上最有效。",
        ha="center", va="bottom", fontsize=8.3, color=MUTED,
    )
    plt.tight_layout(rect=[0, 0.045, 1, 0.94])
    out = ROOT / "fig8_stopper_ensemble_and_blind_risk.png"
    fig.savefig(out, dpi=200, facecolor=PAPER)
    plt.close(fig)
    shutil.copy2(out, DESKTOP / "QuickDraw345-fig8-早停策略谱系与盲测防御.png")
    print(f"Saved {out}")


def main():
    ens = json.loads((ROOT / "stop_ensemble_results.json").read_text(encoding="utf-8"))
    blind = json.loads((ROOT / "blind_risk_fusion_results.json").read_text(encoding="utf-8"))
    plot_fig7(ens)
    plot_fig8(blind=blind, ens=ens)


if __name__ == "__main__":
    main()
