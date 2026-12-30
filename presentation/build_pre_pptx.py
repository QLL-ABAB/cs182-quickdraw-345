"""Generate a clean, 11-slide, native editable vector PowerPoint presentation for CS182 Quick, Draw! (345 classes).

Realigned 100% to the original CS182-pj.pdf task (Track A Pure-Course Early-Stroke Prediction, 0 external pretraining):
- New Primary Standard: Fixed-Confidence Threshold Stopping (tau=0.50..0.95 + Guo 2017 Temperature Calibration)
- 15 Pure-Course Architectures incl. 128px 3ch Temporal-Ink ResNet-18 (79.66%) & ViT-6L (78.48%), 1D-TCN 50ep (k3 62.94%), 2-Layer LSTM (78.35%), Stroke Causal-GRU (77.48%)
- Multi-Paradigm Pure-Course Fusions: Pure-Seq 3M (81.94%, T=1.00), Pure-5M Sweet Spot (83.33%), Pure-8M Online Record (83.46%, Top-5 97.11%)
- Core Innovation: True Causal Temporal Stopping Zoo (Causal_GRU/LSTM/TCN/Transformer, 0.0 causal leak) + Stopper Multi-Arch Ensemble (StopEns k=3 71.80%, +1.36~+1.95pp over Fixed-Conf at matched strokes)
- Original-Task Required Visuals: 345-Class Early Difficulty & 6 Real Vector Sketch Evolution Cases (fig6)
- Bonus: Whole-Sketch Smooth vs Local Slip (4/4 arch) + Disjoint Blind Risk-Gated tau=0.80 (6/6 significant) & MultiShift-RiskHead (12.03% -> 6.22%, 83.2% rescued)
- Track B (ImageNet pretrained) strictly demoted to a 1-line footnote reference.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

WORKSPACE = Path(__file__).resolve().parents[1] / "course345"
OUT_PPTX = Path(__file__).resolve().parent / "CS182-QuickDraw-345-Pre.pptx"
OUT_PPTX_PRIMARY = Path(__file__).resolve().parent / "CS182-QuickDraw-345-Pre.pptx"

BG_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BG_SUBTLE = RGBColor(0xF6, 0xF7, 0xF8)
BG_TINT_TEAL = RGBColor(0xEC, 0xF3, 0xF5)
BG_TINT_RED = RGBColor(0xFA, 0xEF, 0xED)

INK = RGBColor(0x1B, 0x1E, 0x22)
INK_BODY = RGBColor(0x3A, 0x3F, 0x45)
INK_MUTED = RGBColor(0x73, 0x7A, 0x82)
LINE_LIGHT = RGBColor(0xDC, 0xE1, 0xE6)
LINE_MED = RGBColor(0xB8, 0xC0, 0xC8)

TEAL = RGBColor(0x1C, 0x4E, 0x5A)
TEAL_MID = RGBColor(0x5A, 0x8A, 0x98)
RED = RGBColor(0xB5, 0x48, 0x38)
RED_SOFT = RGBColor(0xD8, 0x8C, 0x7E)
SAND = RGBColor(0xB8, 0x95, 0x62)
GRAY = RGBColor(0x9A, 0xA2, 0xAA)

FONT_ZH = "Microsoft YaHei"
FONT_NUM = "Segoe UI"
TOTAL_PAGES = 11


def set_slide_bg(slide, color=BG_WHITE):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_line(slide, x1, y1, x2, y2, color=LINE_LIGHT, width_pt=1.0, dashed=False, arrow_end=False):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    if dashed:
        ln = conn.line._get_or_add_ln()
        prst = OxmlElement("a:prstDash")
        prst.set("val", "dash")
        ln.append(prst)
    if arrow_end:
        ln = conn.line._get_or_add_ln()
        tail = OxmlElement("a:tailEnd")
        tail.set("type", "triangle")
        tail.set("w", "med")
        tail.set("len", "med")
        ln.append(tail)
    conn.shadow.inherit = False
    return conn


def add_rect(slide, x, y, w, h, fill=None, line=None, line_pt=1.0, radius=0.0):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius > 0 else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, x, y, w, h)
    if radius > 0:
        shp.adjustments[0] = radius
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_pt)
    shp.shadow.inherit = False
    return shp


def add_text(
    slide, x, y, w, h, text, size=13, color=INK_BODY, bold=False,
    align=PP_ALIGN.LEFT, font=FONT_ZH, valign=MSO_ANCHOR.TOP, line_spacing=1.25,
):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def add_rich_lines(slide, x, y, w, h, items, size=12.0, line_spacing=1.26, space_after=6):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, segs in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        for txt, bld, col in segs:
            r = p.add_run()
            r.text = txt
            r.font.name = FONT_ZH
            r.font.size = Pt(size)
            r.font.bold = bld
            r.font.color.rgb = col
    return tb


def add_header(slide, kicker, title, page_num, accent=TEAL):
    set_slide_bg(slide, BG_WHITE)
    add_rect(slide, Inches(0.65), Inches(0.40), Inches(0.32), Inches(0.045), fill=accent)
    add_text(slide, Inches(1.06), Inches(0.30), Inches(11.2), Inches(0.28), kicker, size=10.5, color=accent, bold=True)
    add_text(slide, Inches(0.65), Inches(0.60), Inches(12.05), Inches(0.55), title, size=21.0, color=INK, bold=True)
    add_line(slide, Inches(0.65), Inches(1.22), Inches(12.68), Inches(1.22), color=LINE_LIGHT, width_pt=0.9)
    add_line(slide, Inches(0.65), Inches(7.05), Inches(12.68), Inches(7.05), color=LINE_LIGHT, width_pt=0.6)
    add_text(
        slide, Inches(0.65), Inches(7.10), Inches(10.3), Inches(0.28),
        "CS182 Fall 2026  ·  Quick, Draw! 345 Classes  ·  Pure-Course Early-Stroke Main Line (0 External Pretraining, n=103,500 Test)",
        size=9.3, color=INK_MUTED,
    )
    add_text(
        slide, Inches(11.4), Inches(7.10), Inches(1.28), Inches(0.28),
        f"{page_num} / {TOTAL_PAGES}", size=9.5, color=INK_MUTED, align=PP_ALIGN.RIGHT, font=FONT_NUM,
    )


def style_chart_common(chart, show_legend=True, legend_pos=XL_LEGEND_POSITION.TOP, font_size=9.5):
    chart.has_title = False
    chart.has_legend = show_legend
    if show_legend:
        chart.legend.position = legend_pos
        chart.legend.include_in_layout = False
        chart.legend.font.name = FONT_ZH
        chart.legend.font.size = Pt(font_size)
        chart.legend.font.color.rgb = INK_BODY


def style_axis(axis, font_size=9.5, num_format=None, grid=False, min_v=None, max_v=None, major_unit=None):
    axis.tick_labels.font.name = FONT_ZH
    axis.tick_labels.font.size = Pt(font_size)
    axis.tick_labels.font.color.rgb = INK_BODY
    if num_format:
        axis.tick_labels.number_format = num_format
    axis.format.line.color.rgb = LINE_MED
    axis.format.line.width = Pt(0.75)
    axis.has_major_gridlines = grid
    if grid:
        axis.major_gridlines.format.line.color.rgb = RGBColor(0xEA, 0xED, 0xF0)
        axis.major_gridlines.format.line.width = Pt(0.6)
    if min_v is not None:
        axis.minimum_scale = min_v
    if max_v is not None:
        axis.maximum_scale = max_v
    if major_unit is not None:
        axis.major_unit = major_unit


def set_series_data_labels(series, fmt="0.0", font_size=8.6, color=INK, pos=None):
    series.has_data_labels = True
    dl = series.data_labels
    dl.show_value = True
    dl.show_category_name = False
    dl.show_series_name = False
    dl.number_format = fmt
    dl.font.name = FONT_NUM
    dl.font.size = Pt(font_size)
    dl.font.color.rgb = color
    if pos is not None:
        dl.position = pos


def disable_invert_if_negative(series):
    ser_el = series._element
    for existing in ser_el.findall(qn("c:invertIfNegative")):
        ser_el.remove(existing)
    inv = OxmlElement("c:invertIfNegative")
    inv.set("val", "0")
    anchor = ser_el.find(qn("c:spPr")) or ser_el.find(qn("c:tx")) or ser_el.find(qn("c:order"))
    if anchor is not None:
        anchor.addnext(inv)
    else:
        ser_el.append(inv)
    for dpt in ser_el.findall(qn("c:dPt")):
        for existing in dpt.findall(qn("c:invertIfNegative")):
            dpt.remove(existing)
        dpt_inv = OxmlElement("c:invertIfNegative")
        dpt_inv.set("val", "0")
        dpt_idx = dpt.find(qn("c:idx"))
        if dpt_idx is not None:
            dpt_idx.addnext(dpt_inv)
        else:
            dpt.insert(0, dpt_inv)


def set_cell(cell, text, size=9.8, bold=False, color=INK_BODY, fill=None, align=PP_ALIGN.LEFT):
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.06)
    cell.margin_right = Inches(0.06)
    cell.margin_top = Inches(0.03)
    cell.margin_bottom = Inches(0.03)
    if fill is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
    else:
        cell.fill.background()
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_ZH
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color


def set_table_borders(table, border_color="DCE1E6"):
    for row in table.rows:
        for cell in row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            for side in ("lnL", "lnR", "lnT", "lnB"):
                for existing in tcPr.findall(qn(f"a:{side}")):
                    tcPr.remove(existing)
                ln = OxmlElement(f"a:{side}")
                if side in ("lnT", "lnB"):
                    ln.set("w", "6350")
                    sf = OxmlElement("a:solidFill")
                    srgb = OxmlElement("a:srgbClr")
                    srgb.set("val", border_color)
                    sf.append(srgb)
                    ln.append(sf)
                else:
                    ln.append(OxmlElement("a:noFill"))
                tcPr.append(ln)


def add_freeform_polyline(slide, pts_in, color, width_pt=2.2, dashed=False):
    x0, y0 = pts_in[0]
    fb = slide.shapes.build_freeform(Inches(x0), Inches(y0))
    fb.add_line_segments([(Inches(x), Inches(y)) for x, y in pts_in[1:]], close=False)
    shp = fb.convert_to_shape()
    shp.fill.background()
    shp.line.color.rgb = color
    shp.line.width = Pt(width_pt)
    if dashed:
        ln = shp.line._get_or_add_ln()
        prst = OxmlElement("a:prstDash")
        prst.set("val", "dash")
        ln.append(prst)
    shp.shadow.inherit = False
    return shp


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    ens_path = WORKSPACE / "outputs/temporal51/stop_ensemble_results.json"
    ens = json.loads(ens_path.read_text(encoding="utf-8"))
    singles = {r["key"]: r for r in ens["single_arch_conf_sweep"]}
    fusions = {r["key"]: r for r in ens["fusion_ladder_conf_sweep"]}
    se = ens["stopper_ensembles"]

    # =========================================================================
    # SLIDE 1: 极简学术封面（100% 回归纯课程早期笔画主线）
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, BG_WHITE)
    add_rect(s1, Inches(0.85), Inches(1.45), Inches(0.08), Inches(4.55), fill=TEAL)

    add_text(
        s1, Inches(1.25), Inches(1.45), Inches(10.8), Inches(0.36),
        "SHANGHAITECH  ·  CS182 INTRODUCTION TO MACHINE LEARNING  ·  FALL 2026",
        size=11.5, color=TEAL, bold=True, font=FONT_NUM,
    )
    add_text(
        s1, Inches(1.25), Inches(2.05), Inches(11.4), Inches(1.20),
        "Quick, Draw! Recognition from Early Strokes",
        size=36, color=INK, bold=True, font=FONT_NUM, line_spacing=1.12,
    )
    add_text(
        s1, Inches(1.25), Inches(3.05), Inches(11.2), Inches(0.65),
        "345 类草图时序早期识别、固定置信度停笔前沿与多架构因果早停研究",
        size=21.5, color=INK_BODY, bold=False,
    )
    add_line(s1, Inches(1.25), Inches(3.98), Inches(8.6), Inches(3.98), color=LINE_LIGHT, width_pt=1.0)

    outline_items = [
        ("01  总性能与前沿", "固定置信度 τ=0.80 + 71.80%"),
        ("02  方法框架", "3ch时序视觉 + 因果早停融合"),
        ("03  算法探索", "15主干 + StopEns + 盲测门控"),
        ("04  实验消融", "结构 / 分辨率 / 校准与扩容"),
        ("05  研究发现", "早猜机理、物理不对称与反例"),
    ]
    for i, (h, sub) in enumerate(outline_items):
        cx = Inches(1.25 + i * 2.26)
        add_text(s1, cx, Inches(4.25), Inches(2.18), Inches(0.32), h, size=12, color=TEAL if i != 2 else RED, bold=True)
        add_text(s1, cx, Inches(4.56), Inches(2.18), Inches(0.42), sub, size=10.1, color=INK_MUTED)

    add_text(
        s1, Inches(1.25), Inches(5.72), Inches(11.2), Inches(0.38),
        "Problem #1  |  Official 345 Classes (690,000 Sketches · Pure-Course 0 External Pretraining)  |  Group Members: [请填写组员姓名]",
        size=11.0, color=INK_MUTED,
    )

    # =========================================================================
    # SLIDE 2: 总模型性能 & 新主评价标准：固定置信度停笔前沿（Performance · 15%）
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(
        s2,
        "01  MODEL PERFORMANCE  ·  纯课程总性能与固定置信度停笔主评价标准",
        "固定置信度 τ=0.80 同步测早猜速度与准度；因果早停融合 k=3 达 71.80%",
        2,
    )

    # 左：原生矢量折线图——核心模型固定置信度扫描（tau = 0.50 -> 0.95）准确率 vs 停笔数
    taus = ["0.50", "0.60", "0.70", "0.80", "0.85", "0.90", "0.95"]
    cd2 = CategoryChartData()
    cd2.categories = [f"τ={t}" for t in taus]
    cd2.add_series("Pure-8M Early Master (83.46%, T=0.93)", [round(fusions["8M_EarlyMaster"]["conf_sweep"][t]["acc"] * 100, 2) for t in taus])
    cd2.add_series("Pure-5M Spatio-Temporal (83.33%, 甜点)", [round(fusions["5M_SpatioTemp"]["conf_sweep"][t]["acc"] * 100, 2) for t in taus])
    cd2.add_series("Pure-Seq 3M 零视觉 (81.94%, T=1.00)", [round(fusions["3M_Seq_Pure"]["conf_sweep"][t]["acc"] * 100, 2) for t in taus])
    cd2.add_series("Coord Transformer 50ep (80.73%, 0.80M)", [round(singles["coord50"]["conf_sweep"][t]["acc"] * 100, 2) for t in taus])
    cd2.add_series("ResNet-18 Temp-3ch (79.66%, T=1.05)", [round(singles["r18_3ch"]["conf_sweep"][t]["acc"] * 100, 2) for t in taus])

    ch2_shp = s2.shapes.add_chart(
        XL_CHART_TYPE.LINE_MARKERS, Inches(0.55), Inches(1.40), Inches(8.15), Inches(5.32), cd2
    )
    ch2 = ch2_shp.chart
    style_chart_common(ch2, True, XL_LEGEND_POSITION.TOP, 8.8)
    style_axis(ch2.category_axis, font_size=9.5, grid=False)
    style_axis(ch2.value_axis, font_size=9.2, num_format='0"%"', grid=True, min_v=62, max_v=85, major_unit=4)
    ch2.category_axis.has_title = True
    ch2.category_axis.axis_title.text_frame.text = "Fixed-Confidence Stopping Threshold τ (Stop as soon as max P(c) ≥ τ, else full sketch)"
    ch2.category_axis.axis_title.text_frame.paragraphs[0].font.size = Pt(9.3)
    ch2.category_axis.axis_title.text_frame.paragraphs[0].font.color.rgb = INK_MUTED
    ch2.category_axis.axis_title.text_frame.paragraphs[0].font.name = FONT_NUM

    for idx, (col, wpt) in enumerate([(TEAL, 2.6), (TEAL_MID, 2.1), (SAND, 2.0), (RED, 2.1), (GRAY, 1.8)]):
        ser = ch2.series[idx]
        ser.format.line.color.rgb = col
        ser.format.line.width = Pt(wpt)
        ser.marker.size = 5
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = col
        ser.marker.format.line.color.rgb = BG_WHITE

    # 下方干净留白区标注 τ=0.80 停笔数与 Track B 1 行脚注
    add_rect(s2, Inches(2.55), Inches(5.04), Inches(5.98), Inches(1.02), fill=BG_TINT_TEAL, line=TEAL, line_pt=1.1, radius=0.06)
    add_text(
        s2, Inches(2.68), Inches(5.11), Inches(5.74), Inches(0.88),
        "τ=0.80 停笔速度与准度（原始 / 温度校准后，完整图均值 4.94 笔）\n• Pure-8M：81.37%@3.97 (校80.17%@3.76)  |  Pure-5M：80.97%@3.89 (校80.14%@3.75)\n• 同笔数下用 StopEns 替代固定置信度再涨 +1.36~+1.95 pp；(含ImageNet Track B 85.30% 仅作参照)",
        size=8.3, color=TEAL, bold=True, line_spacing=1.28,
    )

    kpis = [
        ("纯课程在线 Top-1", "83.46% / 83.33%", "Pure-8M (Top-5 97.11%) / 5范式甜点 Pure-5M 83.33%；零视觉 Pure-Seq 3M 81.94%", TEAL),
        ("多架构因果早停 (k=3)", "71.80% (+5.3pp)", "Pure-5M & 8M 双刷纯课程新高（2.56笔省48%），对齐 τ=0.80 净胜置信度 +1.36~+1.95pp", RED),
        ("3ch 时序视觉跨架构双赢", "+0.72 / +1.01 pp", "ResNet-18 (79.66%) 与 ViT-6L (78.48%) 同 T=1.05 下同时停更早且更准", TEAL_MID),
        ("盲测风险门控 (τ=0.80)", "6/6 统计显著", "零重叠盲测 (n=10,350) 三轴全线降提前误判 (74–98%真救回) 且实测准度同步涨 +0.6~0.8pp", INK),
    ]
    for i, (lbl, num, desc, col) in enumerate(kpis):
        yy = Inches(1.48 + i * 1.34)
        if i > 0:
            add_line(s2, Inches(8.98), yy - Inches(0.10), Inches(12.65), yy - Inches(0.10), color=LINE_LIGHT, width_pt=0.8)
        add_text(s2, Inches(8.98), yy, Inches(3.68), Inches(0.24), lbl, size=10.4, color=INK_MUTED, bold=True)
        add_text(s2, Inches(8.98), yy + Inches(0.22), Inches(3.68), Inches(0.44), num, size=23, color=col, bold=True, font=FONT_NUM)
        add_text(s2, Inches(8.98), yy + Inches(0.66), Inches(3.68), Inches(0.54), desc, size=9.5, color=INK_BODY, line_spacing=1.22)

    # =========================================================================
    # SLIDE 3: 方法框架——多范式时序分类 + 因果早停融合 + 风险门控
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(
        s3,
        "02  METHOD EXPLANATION  ·  面向早期笔画的端到端因果解耦架构",
        "双机制轨迹预处理 → 时空多范式早猜 → 因果时序早停融合（StopEns）",
        3,
    )

    add_rect(s3, Inches(0.65), Inches(2.12), Inches(2.25), Inches(1.80), fill=BG_SUBTLE, line=LINE_MED, line_pt=1.3, radius=0.06)
    add_text(s3, Inches(0.78), Inches(2.22), Inches(2.00), Inches(0.30), "在线前缀 S(1:t) & 预处理", size=11.3, color=INK, bold=True)
    add_text(
        s3, Inches(0.78), Inches(2.55), Inches(2.00), Inches(1.26),
        "仅用前 t 笔重算包围盒\n绝不泄漏未来笔画与总笔数 T\n矢量层双机制预处理：\n① 全图平滑手抖 (低频通用)\n② 局部突发偏滑 (高频尖刺)",
        size=9.7, color=INK_BODY, line_spacing=1.26,
    )

    add_line(s3, Inches(2.90), Inches(2.70), Inches(3.55), Inches(2.12), color=TEAL, width_pt=1.6, arrow_end=True)
    add_line(s3, Inches(2.90), Inches(3.32), Inches(3.55), Inches(3.86), color=TEAL_MID, width_pt=1.6, arrow_end=True)

    add_rect(s3, Inches(3.60), Inches(1.50), Inches(3.25), Inches(1.30), fill=BG_TINT_TEAL, line=TEAL, line_pt=1.5, radius=0.06)
    add_text(s3, Inches(3.74), Inches(1.60), Inches(2.98), Inches(0.28), "分支 1 · 多范式纯时序坐标主干", size=10.8, color=TEAL, bold=True)
    add_text(
        s3, Inches(3.74), Inches(1.90), Inches(2.98), Inches(0.84),
        "Coord Trans. (80.73%) + 1D-TCN (k3 62.94%)\n+ 2-Layer LSTM (78.35%) + 笔画级 Causal-GRU\n→ 零视觉 Pure-Seq 3M 即达 81.94% (T=1.00)",
        size=9.5, color=INK_BODY, line_spacing=1.24,
    )

    add_rect(s3, Inches(3.60), Inches(3.22), Inches(3.25), Inches(1.30), fill=BG_TINT_TEAL, line=TEAL_MID, line_pt=1.5, radius=0.06)
    add_text(s3, Inches(3.74), Inches(3.32), Inches(2.98), Inches(0.28), "分支 2 · 128px 3通道时序笔序视觉", size=10.8, color=TEAL_MID, bold=True)
    add_text(
        s3, Inches(3.74), Inches(3.62), Inches(2.98), Inches(0.84),
        "Ch0 累计轮廓 + Ch1 相对笔序 j/t + Ch2 最新笔高亮\nResNet-18 Temp-3ch (79.66%, k3 +0.72pp)\n+ ViT-6L Temp-3ch (78.48%, k3 +1.01pp)",
        size=9.5, color=INK_BODY, line_spacing=1.24,
    )

    add_line(s3, Inches(6.85), Inches(2.12), Inches(7.50), Inches(2.12), color=TEAL, width_pt=1.6, arrow_end=True)
    add_line(s3, Inches(6.85), Inches(3.66), Inches(7.50), Inches(2.35), color=TEAL_MID, width_pt=1.4, arrow_end=True)

    add_rect(s3, Inches(7.55), Inches(1.50), Inches(2.35), Inches(1.26), fill=TEAL, line=TEAL, line_pt=1.2, radius=0.06)
    add_text(s3, Inches(7.68), Inches(1.62), Inches(2.10), Inches(0.28), "答什么 · 时空多范式融合", size=11.0, color=BG_WHITE, bold=True)
    add_text(
        s3, Inches(7.68), Inches(1.94), Inches(2.10), Inches(0.76),
        "Pure-5M (83.33%) 性价比甜点\nPure-8M (83.46%, Top-5 97.1%)\n严格验证集温度校准 T 核查",
        size=9.6, color=RGBColor(0xE8, 0xF2, 0xF4), line_spacing=1.24,
    )

    add_line(s3, Inches(6.85), Inches(2.45), Inches(7.50), Inches(3.68), color=RED, width_pt=1.4, dashed=True, arrow_end=True)
    add_line(s3, Inches(6.85), Inches(3.96), Inches(7.50), Inches(3.96), color=RED, width_pt=1.6, dashed=True, arrow_end=True)

    add_rect(s3, Inches(7.55), Inches(3.20), Inches(2.35), Inches(1.36), fill=BG_TINT_RED, line=RED, line_pt=1.6, radius=0.06)
    add_text(s3, Inches(7.68), Inches(3.30), Inches(2.10), Inches(0.28), "何时答 · 因果早停融合", size=11.0, color=RED, bold=True)
    add_text(
        s3, Inches(7.68), Inches(3.60), Inches(2.10), Inches(0.90),
        "Causal GRU/LSTM/TCN/Trans.\n+ 345类笔数先验 + 跨视角一致\n→ StopEns (0.0 因果泄漏)\n+ 3架构风险门控制动",
        size=9.5, color=INK_BODY, line_spacing=1.22,
    )

    add_line(s3, Inches(9.90), Inches(2.12), Inches(10.55), Inches(2.74), color=TEAL, width_pt=1.6, arrow_end=True)
    add_line(s3, Inches(9.90), Inches(3.86), Inches(10.55), Inches(3.24), color=RED, width_pt=1.6, arrow_end=True)

    add_rect(s3, Inches(10.60), Inches(2.34), Inches(2.08), Inches(1.34), fill=BG_WHITE, line=INK, line_pt=1.5, radius=0.06)
    add_text(s3, Inches(10.72), Inches(2.46), Inches(1.85), Inches(0.30), "在线决策输出", size=12, color=INK, bold=True)
    add_text(
        s3, Inches(10.72), Inches(2.80), Inches(1.85), Inches(0.82),
        "满足停止条件或到末笔：\n输出 (预测类别, 已看笔数 t)\n简单图 1–2 笔秒停省预算",
        size=9.8, color=INK_BODY, line_spacing=1.24,
    )

    pillars = [
        ("1. 3通道时序视觉 + 纯时序坐标补齐", "视觉端用功能等价卷积核扩展加入相对笔序 j/t 与最新笔高亮，CNN 与 ViT 同步实现更早停笔且更准；序列端补齐 1D-TCN、LSTM 与笔画级无泄漏 Causal-GRU。", TEAL),
        ("2. 真·因果时序早停与多架构融合", "把逐笔置信度、345类笔数先验与跨视角分歧喂给 4 种因果时序网络（未来置 +99 误差 0.0），标准化融合为 StopEns，全 6 底座显著胜静态 MLP 与固定置信度。", RED),
        ("3. 固定置信度风险门控防手抖误判", "在全新固定置信度标准 τ=0.80 下外挂 3 架构风险头（Conf − 0.55·P_risk），严格对齐干净停笔数，零重叠盲测 6/6 统计显著压低提前误判并同步提准。", TEAL_MID),
    ]
    for i, (h, body, col) in enumerate(pillars):
        px = Inches(0.65 + i * 4.10)
        add_line(s3, px, Inches(4.92), px + Inches(3.80), Inches(4.92), color=col, width_pt=2.0)
        add_text(s3, px, Inches(5.04), Inches(3.80), Inches(0.32), h, size=12.0, color=INK, bold=True)
        add_text(s3, px, Inches(5.38), Inches(3.80), Inches(1.42), body, size=10.2, color=INK_BODY, line_spacing=1.30)

    # =========================================================================
    # SLIDE 4: 算法探索（1/5）——纯课程 15 单模 + 多范式早猜分类谱系
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(
        s4,
        "03  ALGORITHM EXPLORATION (1/5)  ·  面向早期笔画的纯课程分类器全景",
        "15 个纯课程架构与多范式早猜阶梯：3ch 时序视觉与 1D-TCN 全面领跑",
        4,
    )

    models_cmp = [
        ("52D Geometry + LR (经典)", 42.42, 28.96),
        ("8-Layer CNN Gray (32px)", 74.63, 58.56),
        ("SketchXAI Tiny Mixed (笔画)", 75.59, 60.20),
        ("Sketch-R2CNN (GRU+CNN)", 75.99, 60.46),
        ("ConvNeXt (128px)", 76.33, 59.49),
        ("Stroke Causal-GRU (新·24ep)", 77.48, 60.78),
        ("ViT-6L Gray → Temp-3ch (新)", 78.48, 61.71),
        ("2-Layer LSTM (新·24ep)", 78.35, 61.43),
        ("1D-TCN 50ep (新·早对率第1)", 79.01, 62.94),
        ("ResNet-18 Temp-3ch (新)", 79.66, 63.13),
        ("Coord Trans. 50ep (0.80M)", 80.73, 64.26),
        ("Pure-Seq 3M (零视觉·T=1.00)", 81.94, 65.42),
        ("Pure-5M Spatio-Temp (甜点)", 83.33, 66.69),
        ("Pure-8M Early Master (在线)", 83.46, 66.63),
    ]
    cd4 = CategoryChartData()
    cd4.categories = [m[0] for m in models_cmp]
    cd4.add_series("完整图 Top-1 (%)", [m[1] for m in models_cmp])
    cd4.add_series("固定三笔 k=3 Top-1 (%)", [m[2] for m in models_cmp])

    ch4_shp = s4.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.50), Inches(1.34), Inches(8.75), Inches(5.56), cd4
    )
    ch4 = ch4_shp.chart
    style_chart_common(ch4, True, XL_LEGEND_POSITION.TOP, 9.2)
    style_axis(ch4.category_axis, font_size=8.8, grid=False)
    style_axis(ch4.value_axis, font_size=9.0, num_format='0"%"', grid=True, min_v=0, max_v=90, major_unit=15)
    ch4.plots[0].gap_width = 75
    ch4.plots[0].overlap = -15
    ch4.series[0].format.fill.solid()
    ch4.series[0].format.fill.fore_color.rgb = TEAL
    ch4.series[1].format.fill.solid()
    ch4.series[1].format.fill.fore_color.rgb = SAND
    set_series_data_labels(ch4.series[0], fmt="0.00", font_size=7.9, color=TEAL, pos=XL_LABEL_POSITION.OUTSIDE_END)
    set_series_data_labels(ch4.series[1], fmt="0.00", font_size=7.7, color=INK_MUTED, pos=XL_LABEL_POSITION.OUTSIDE_END)

    add_text(s4, Inches(9.42), Inches(1.42), Inches(3.28), Inches(0.32), "早期时序架构核心发现", size=13.2, color=INK, bold=True)
    add_rich_lines(
        s4, Inches(9.42), Inches(1.78), Inches(3.28), Inches(5.08),
        [
            [("1. 3通道时序视觉跨架构双赢\n", True, RED), ("相对纯灰度，ResNet-18 Temp-3ch 完整图 +0.53 / k3 +0.72 pp；ViT-6L Temp-3ch 完整图 +0.94 / k3 +1.01 pp（同 T=1.05 更早更准）。", False, INK_BODY)],
            [("2. 纯时序坐标新主力：1D-TCN & LSTM\n", True, TEAL), ("50轮 1D-TCN 前三笔达 62.94%、τ=0.80 早停且答对率 36.4% 全单模第一；2-Layer LSTM (78.35%) 与笔画 Causal-GRU (60.78%) 均胜同轮 GRU。", False, INK_BODY)],
            [("3. 零视觉 Pure-Seq 3M 完美校准\n", True, INK), ("Coord + 1D-TCN + Stroke-GRU 无任何像素渲染即达 81.94%（T=1.00，τ=0.80 78.79%@3.76笔）。", False, INK_BODY)],
            [("4. 性价比拐点在 Pure-5M\n", True, INK_MUTED), ("5 范式时空融合达 83.33%（k3 66.69%），已拿满 Pure-8M (83.46%) 几乎全部早停收益。", False, INK_MUTED)],
        ],
        size=9.8, line_spacing=1.24, space_after=8,
    )

    # =========================================================================
    # SLIDE 5: 算法探索（2/5）——通用轨迹双机制预处理（4/4 异构架构 + 跨模态不对称）
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(
        s5,
        "03  ALGORITHM EXPLORATION (2/5)  ·  通用轨迹双机制预处理与跨模态物理",
        "全图平滑手抖 × 局部偏滑：4 类异构架构全线收益（+5.5 ~ +11.6 pp）",
        5,
    )

    add_text(s5, Inches(0.60), Inches(1.38), Inches(6.20), Inches(0.28), "A. 4 类异构架构首笔局部偏滑 ±8（8选最难三笔 Top-1，n=10,350）", size=10.8, color=INK, bold=True)
    cd5a = CategoryChartData()
    cd5a.categories = [
        "ViT 6-Layer\n(128px, +0.24全图)",
        "ResNet-18\n(128px, +0.15全图)",
        "2-Layer GRU\n(0.65M, +0.12全图)",
        "Coord Trans.\n(0.80M, +0.14全图)",
    ]
    cd5a.add_series("对照组 (Base)", [32.71, 34.45, 34.77, 40.19])
    cd5a.add_series("+双机制轨迹预处理 (Combo)", [38.23, 41.56, 46.32, 50.29])

    ch5a_shp = s5.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.50), Inches(1.70), Inches(6.35), Inches(4.15), cd5a
    )
    ch5a = ch5a_shp.chart
    style_chart_common(ch5a, True, XL_LEGEND_POSITION.TOP, 9.5)
    style_axis(ch5a.category_axis, font_size=9.2, grid=False)
    style_axis(ch5a.value_axis, font_size=9.2, num_format='0"%"', grid=True, min_v=25, max_v=58, major_unit=5)
    ch5a.plots[0].gap_width = 70
    ch5a.plots[0].overlap = -15
    ch5a.series[0].format.fill.solid()
    ch5a.series[0].format.fill.fore_color.rgb = SAND
    ch5a.series[1].format.fill.solid()
    ch5a.series[1].format.fill.fore_color.rgb = RED
    set_series_data_labels(ch5a.series[0], fmt="0.00", font_size=8.5, color=INK_MUTED, pos=XL_LABEL_POSITION.OUTSIDE_END)
    set_series_data_labels(ch5a.series[1], fmt="0.00", font_size=8.8, color=RED, pos=XL_LABEL_POSITION.OUTSIDE_END)

    add_text(
        s5, Inches(0.60), Inches(5.96), Inches(6.20), Inches(0.95),
        "普适性结论：在光栅化之前于矢量层施加双机制预处理，不仅序列主干（Transformer +10.10 pp、GRU +11.55 pp、1D-TCN 50ep 49.97%）大涨，视觉主干（ResNet-18 +7.11 pp、ViT +5.52 pp）同步受益，且 103.5k 干净完整图 4/4 全正！",
        size=10.0, color=INK_BODY, line_spacing=1.26,
    )

    add_text(s5, Inches(7.05), Inches(1.38), Inches(5.65), Inches(0.28), "B. 两类物理正交的真实草图偏差（均满足 L∞ ≤ 8）", size=10.8, color=INK, bold=True)
    tri_specs = [
        ("干净原图", "理想参考笔画", BG_SUBTLE, LINE_MED, TEAL,
         [(7.28, 2.55), (7.52, 2.24), (7.80, 2.15), (8.08, 2.24), (8.32, 2.55)]),
        ("全图平滑手抖", "每笔低通缓变(通用)", BG_TINT_TEAL, TEAL, TEAL,
         [(9.18, 2.58), (9.44, 2.30), (9.74, 2.22), (10.02, 2.28), (10.26, 2.52)]),
        ("局部突发偏滑", "单笔≤8点高频尖刺", BG_TINT_RED, RED, RED,
         [(11.08, 2.55), (11.27, 2.36), (11.42, 2.09), (11.58, 2.33), (11.74, 2.08), (11.90, 2.35), (12.14, 2.55)]),
    ]
    for idx, (tl, bl, bgc, bdc, sc, pts) in enumerate(tri_specs):
        bx = 7.05 + idx * 1.90
        add_rect(s5, Inches(bx), Inches(1.72), Inches(1.80), Inches(1.42), fill=bgc, line=bdc, line_pt=1.2, radius=0.05)
        add_text(s5, Inches(bx + 0.04), Inches(1.77), Inches(1.72), Inches(0.24), tl, size=9.8, color=bdc if idx > 0 else INK, bold=True, align=PP_ALIGN.CENTER)
        if idx > 0:
            off = idx * 1.90
            add_freeform_polyline(s5, [(x + off, y) for x, y in tri_specs[0][5]], LINE_MED, width_pt=1.1, dashed=True)
        add_freeform_polyline(s5, pts, sc, width_pt=2.4)
        base2 = [(bx + 0.30, 2.59), (bx + 0.34, 2.77), (bx + 1.44, 2.74), (bx + 1.47, 2.56)] if idx == 1 else [(bx + 0.32, 2.55), (bx + 0.32, 2.75), (bx + 1.46, 2.75), (bx + 1.46, 2.55)]
        add_freeform_polyline(s5, base2, TEAL_MID if idx == 1 else GRAY, width_pt=1.6)
        add_text(s5, Inches(bx + 0.04), Inches(2.85), Inches(1.72), Inches(0.24), bl, size=8.8, color=INK_MUTED, align=PP_ALIGN.CENTER)

    add_text(s5, Inches(7.05), Inches(3.34), Inches(5.65), Inches(0.28), "C. 等幅 L∞≤8 下的跨模态脆弱性物理不对称（相对干净三笔跌幅）", size=10.6, color=INK, bold=True)
    t5_shp = s5.shapes.add_table(4, 4, Inches(7.05), Inches(3.66), Inches(5.63), Inches(1.88))
    t5 = t5_shp.table
    for ci, cw in enumerate([1.88, 1.22, 1.25, 1.28]):
        t5.columns[ci].width = Inches(cw)
    for c, h in enumerate(["未增强 50 轮基线", "全图平滑(随机)", "全图平滑(最难)", "局部偏滑(最难)"]):
        set_cell(t5.cell(0, c), h, size=9.2, bold=True, color=TEAL, fill=BG_TINT_TEAL, align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    for r, row in enumerate([
        ("Coord Trans. (序列)", "−1.01 pp", "−10.47 pp", "−20.57 pp"),
        ("ResNet-18 (128px CNN)", "−2.19 pp", "−16.23 pp", "−27.75 pp"),
        ("ViT 6-Layer (128px)", "−1.52 pp", "−17.12 pp", "−27.94 pp"),
    ], start=1):
        for c, val in enumerate(row):
            is_hi = (r >= 2 and c in (1, 2)) or (c == 3)
            set_cell(t5.cell(r, c), val, size=9.8, bold=(c == 0 or is_hi), color=RED if is_hi else INK_BODY, fill=BG_SUBTLE if r % 2 == 0 else None, align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    set_table_borders(t5)

    add_text(
        s5, Inches(7.05), Inches(5.70), Inches(5.63), Inches(1.20),
        "物理机制：序列切线抗低频缓变（仅 −1.0 pp），但高频尖刺会翻转切线方向（−20.6 pp）；像素 CNN 则因笔画相对位置飘移，全图平滑跌幅超序列 2 倍（−2.2 / −16.2 pp）。Codex 位移重排实验（同位移集改聚集，图像回升 +3.81 pp）反向印证。",
        size=9.7, color=INK_BODY, line_spacing=1.26,
    )

    # =========================================================================
    # SLIDE 6: 算法探索（3/5）· 原题核心——真·因果时序早停家族与多架构早停融合（StopEns）
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(
        s6,
        "03  ALGORITHM EXPLORATION (3/5)  ·  原题核心：真·因果时序早停与多架构融合（StopEns）",
        "4 类因果时序早停器全线稳超静态 MLP；早停融合 k=3 达 71.80%，胜固定置信度 +5.3pp",
        6,
        accent=RED,
    )

    add_text(s6, Inches(0.55), Inches(1.38), Inches(7.55), Inches(0.28), "A. 早停策略架构谱系（k=3 匹配预算 ≈2.56 笔，103.5k 测试集，全部 0.0 因果误差）", size=10.6, color=INK, bold=True)
    m_keys = [
        ("Confidence", "Confidence\n(规则基线)"),
        ("Mori_Linear", "Mori 强线性\n(分差+步数)"),
        ("Wait_MLP", "Wait_MLP\n(静态 2层)"),
        ("Causal_TCN", "Causal_TCN\n(因果卷积)"),
        ("Causal_Transformer", "Causal_Trans\n(因果注意)"),
        ("Causal_GRU", "Causal_GRU\n(因果循环)"),
        ("Causal_LSTM", "Causal_LSTM\n(因果门控)"),
        ("StopEns_RNN", "StopEns_RNN\n(GRU+LSTM)"),
        ("StopEns_All6", "StopEns_All6\n(6架构融合)"),
    ]
    st8 = se["8M_EarlyMaster"]["stoppers"]
    st1 = se["coord50"]["stoppers"]
    cd6 = CategoryChartData()
    cd6.categories = [lbl for _, lbl in m_keys]
    cd6.add_series("Pure-8M Early Master 底座 (%)", [round(st8[k]["by_k"]["3"]["acc"] * 100, 2) for k, _ in m_keys])
    cd6.add_series("单模 0.80M Coord Trans. 底座 (%)", [round(st1[k]["by_k"]["3"]["acc"] * 100, 2) for k, _ in m_keys])

    ch6_shp = s6.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.48), Inches(1.72), Inches(7.72), Inches(5.12), cd6
    )
    ch6 = ch6_shp.chart
    style_chart_common(ch6, True, XL_LEGEND_POSITION.TOP, 9.0)
    style_axis(ch6.category_axis, font_size=8.2, grid=False)
    style_axis(ch6.value_axis, font_size=9.0, num_format='0"%"', grid=True, min_v=63, max_v=73, major_unit=2)
    ch6.plots[0].gap_width = 65
    ch6.series[0].format.fill.solid()
    ch6.series[0].format.fill.fore_color.rgb = TEAL
    ch6.series[1].format.fill.solid()
    ch6.series[1].format.fill.fore_color.rgb = SAND
    set_series_data_labels(ch6.series[0], fmt="0.00", font_size=7.6, color=TEAL, pos=XL_LABEL_POSITION.OUTSIDE_END)
    set_series_data_labels(ch6.series[1], fmt="0.00", font_size=7.4, color=INK_MUTED, pos=XL_LABEL_POSITION.OUTSIDE_END)

    # 右上：6 底座对齐 τ=0.80 笔数的净胜表
    add_text(s6, Inches(8.35), Inches(1.38), Inches(4.35), Inches(0.28), "B. 同笔数（对齐 τ=0.80）StopEns 净胜置信度", size=10.6, color=RED, bold=True)
    t6_shp = s6.shapes.add_table(7, 4, Inches(8.35), Inches(1.72), Inches(4.35), Inches(2.85))
    t6 = t6_shp.table
    for ci, cw in enumerate([1.50, 0.92, 0.95, 0.98]):
        t6.columns[ci].width = Inches(cw)
    for c, h in enumerate(["纯课程底座", "置信度", "StopEns", "净增益"]):
        set_cell(t6.cell(0, c), h, size=8.9, bold=True, color=RED, fill=BG_TINT_RED, align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    rows6 = [
        ("1D-TCN (50ep)", "73.69%", "75.60%", "+1.91 pp"),
        ("ResNet-18 3ch", "75.84%", "77.51%", "+1.67 pp"),
        ("Coord Trans.", "76.03%", "77.98%", "+1.95 pp"),
        ("Pure-3M 3ch", "80.19%", "81.68%", "+1.49 pp"),
        ("Pure-5M (甜点)", "80.97%", "82.42%", "+1.45 pp"),
        ("Pure-8M Master", "81.37%", "82.73%", "+1.36 pp"),
    ]
    for r, row in enumerate(rows6, start=1):
        for c, val in enumerate(row):
            set_cell(t6.cell(r, c), val, size=9.0, bold=(c in (0, 3)), color=TEAL if c == 3 else INK_BODY, fill=BG_SUBTLE if r % 2 == 0 else None, align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    set_table_borders(t6)

    add_rich_lines(
        s6, Inches(8.35), Inches(4.72), Inches(4.35), Inches(2.18),
        [
            [("1. 全 6 底座显著胜静态 MLP：", True, TEAL), ("3 种子配对 95% CI 全部 >0（+0.13~+0.23 pp）；相对 Mori 强线性基线净高 +1.81~+2.43 pp。", False, INK_BODY)],
            [("2. 零视觉算力先验加持：", True, RED), ("仅引入训练集 345 类笔数分布先验，单模 0.80M 即涨 +1.49 pp 至 68.79%。", False, INK_BODY)],
            [("3. 诚实披露：", True, INK_MUTED), ("StopEns 相对单最优时序器（GRU/LSTM）增幅温和（+0.02~+0.08 pp），核心在降方差与跨预算稳健；GRU/LSTM 比 Transformer 快 3–4×。", False, INK_MUTED)],
        ],
        size=9.3, line_spacing=1.22, space_after=5,
    )

    # =========================================================================
    # SLIDE 7: 算法探索（4/5）· 原题必交——345 类早猜难度全景 & 真实草图逐笔案例
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(
        s7,
        "03  ALGORITHM EXPLORATION (4/5)  ·  原题必交分析：类别早猜难度与真实案例",
        "为何不能一刀切：首笔即识（line 84%）vs 后笔定音（ladder +91pp）真实草图演化",
        7,
    )

    # 左：345 类早猜分化可编辑汇总表
    add_text(s7, Inches(0.60), Inches(1.38), Inches(5.30), Inches(0.28), "A. 345 类早期可识别性极端分化（n=103,500）", size=11.0, color=INK, bold=True)
    t7_shp = s7.shapes.add_table(7, 3, Inches(0.60), Inches(1.72), Inches(5.30), Inches(3.25))
    t7 = t7_shp.table
    for ci, cw in enumerate([1.45, 1.90, 1.95]):
        t7.columns[ci].width = Inches(cw)
    for c, h in enumerate(["类别分组", "代表类别", "实测数据 / 混淆对"]):
        set_cell(t7.cell(0, c), h, size=9.2, bold=True, color=TEAL, fill=BG_TINT_TEAL)
    rows_cls = [
        ("一笔即识 Top\n(独有强轮廓)", "line / star / stairs\ntriangle / zigzag", "首笔 Top-1 即达\n78% ~ 84%"),
        ("早猜最稳\n(2笔内定型)", "umbrella / ear\neyeglasses / tooth", "第 1–2 笔即可省去\n50% ~ 67% 笔画"),
        ("最难早猜\n(共用外框)", "tiger / bear / cake\nschool bus / ambulance", "常见混淆：\ntiger→dog, bus→van"),
        ("最值得多等\n(后笔定音)", "ladder / sun / cookie\nMona Lisa / stop sign", "多等几笔净涨\n+84 pp ~ +91 pp"),
        ("高风险抢答\n(置信度陷阱)", "alarm clock / smiley\nbasketball", "第 2 笔圆框高分误判\n需第 3–4 笔细节救回"),
        ("自适应结论\n(原题核心)", "动态分配笔画预算\n(均值 2.56 笔)", "简单图 1–2 笔省预算\n留给难图多看 1–2 笔"),
    ]
    for r, row in enumerate(rows_cls, start=1):
        for c, val in enumerate(row):
            set_cell(t7.cell(r, c), val, size=9.0, bold=(c == 0), color=RED if (r in (3, 5) and c == 0) else (TEAL if r in (1, 4, 6) and c == 0 else INK_BODY), fill=BG_SUBTLE if r % 2 == 0 else None)
    set_table_borders(t7)

    add_rect(s7, Inches(0.60), Inches(5.12), Inches(5.30), Inches(1.78), fill=BG_TINT_TEAL, line=TEAL, line_pt=1.0, radius=0.05)
    add_rich_lines(
        s7, Inches(0.74), Inches(5.22), Inches(5.02), Inches(1.60),
        [
            [("真实测试草图对照解读（右图 fig6）：\n", True, TEAL), ("• 上 3 行（有效早猜）：umbrella（第 2/6 笔 100% 停手省 67%）、eyeglasses（2/4 笔 99%）、ladder（2/4 笔 88%）。", False, INK_BODY)],
            [("• 下 3 行（等待救回）：", True, RED), ("alarm clock 第 2 笔被置信度误判为 wristwatch (78%)，等待策略忍到第 3 笔闹铃画出瞬间 95% 救回；basketball / smiley face 同理。", False, INK_BODY)],
        ],
        size=9.5, line_spacing=1.26, space_after=5,
    )

    # 右：高清实测真实向量草图案例 fig6_early_prediction_cases.png（按高度严格适配画布不越界）
    fig6_path = WORKSPACE / "outputs/temporal51/fig6_early_prediction_cases.png"
    if fig6_path.exists():
        pic = s7.shapes.add_picture(str(fig6_path), Inches(6.15), Inches(1.32), height=Inches(5.60))
        # Center nicely in right region [6.05 .. 12.70]
        pic.left = int(Inches(6.05) + (Inches(6.65) - pic.width) / 2)
    else:
        add_text(s7, Inches(6.2), Inches(3.2), Inches(6.4), Inches(1.0), "[Missing fig6_early_prediction_cases.png]", size=14, color=RED)

    # =========================================================================
    # SLIDE 8: 算法探索（5/5）· BONUS——零重叠盲测抗扰与风险门控 τ=0.80
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(
        s8,
        "03  ALGORITHM EXPLORATION (5/5)  ·  BONUS：零重叠盲测抗扰与风险门控 τ=0.80",
        "Bonus：风险门控 τ=0.80 三轴 6/6 显著双赢；跨视角旗舰 + RiskHead 压半提前误判",
        8,
        accent=RED,
    )

    # 左：跨视角 3M 旗舰 k=3 五级防线柱状图（4 轴全部来自 blind_bonus2 零重叠盲测）
    add_text(s8, Inches(0.55), Inches(1.38), Inches(6.95), Inches(0.28), "A. 跨视角 3M 旗舰独立盲测 k=3（seed=32901）：定向最难「提前误判率」（越低越好）", size=10.5, color=RED, bold=True)
    cd8 = CategoryChartData()
    cd8.categories = ["全图平滑\n(Smooth)", "首笔偏滑\n(±8)", "未见强偏滑\n(±12 OOD)", "未见多笔\n(Multi ±8)"]
    cd8.add_series("原 3M + 置信度", [7.57, 12.03, 13.93, 9.83])
    cd8.add_series("原 3M + 等待", [6.09, 9.76, 13.60, 8.92])
    cd8.add_series("新 3M(Combo) + 等待", [6.35, 7.60, 9.94, 7.08])
    cd8.add_series("新 3M + 等待 + RiskHead", [5.52, 6.22, 8.16, 5.89])

    ch8_shp = s8.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.48), Inches(1.70), Inches(7.05), Inches(4.15), cd8
    )
    ch8 = ch8_shp.chart
    style_chart_common(ch8, True, XL_LEGEND_POSITION.TOP, 8.8)
    style_axis(ch8.category_axis, font_size=9.2, grid=False)
    style_axis(ch8.value_axis, font_size=9.0, num_format='0"%"', grid=True, min_v=0, max_v=16, major_unit=4)
    ch8.plots[0].gap_width = 75
    for idx, col in enumerate([RED, RED_SOFT, SAND, TEAL]):
        ch8.series[idx].format.fill.solid()
        ch8.series[idx].format.fill.fore_color.rgb = col
    set_series_data_labels(ch8.series[0], fmt="0.0", font_size=8.2, color=RED, pos=XL_LABEL_POSITION.OUTSIDE_END)
    set_series_data_labels(ch8.series[3], fmt="0.0", font_size=8.4, color=TEAL, pos=XL_LABEL_POSITION.OUTSIDE_END)

    add_text(
        s8, Inches(0.55), Inches(5.94), Inches(6.98), Inches(0.96),
        "真救回验证（非“推迟后照样猜错”）：k=3 拦截误判中 79.5%–86.3% 真正答对（±8 轴 430/517=83.2%，准度 48.78%→58.55%）；紧预算 k=2 上 RiskHead 同样大砍 −6.03 / −7.16 pp，且 Codex 同节奏审计（逐笔对齐交卷人数）独立证实风险项仍净降 −2.56~−2.96 pp。",
        size=9.6, color=INK_BODY, line_spacing=1.26,
    )

    # 右上：新发现——风险门控固定置信度 τ=0.80 盲测 6/6 显著双赢表
    add_text(s8, Inches(7.72), Inches(1.38), Inches(4.95), Inches(0.28), "B. 新主标准突破：风险门控固定置信度 τ=0.80（盲测 n=10,350）", size=10.3, color=TEAL, bold=True)
    t8_shp = s8.shapes.add_table(4, 4, Inches(7.72), Inches(1.72), Inches(4.95), Inches(2.25))
    t8 = t8_shp.table
    for ci, cw in enumerate([1.25, 1.25, 1.32, 1.13]):
        t8.columns[ci].width = Inches(cw)
    for c, h in enumerate(["盲测轴 (τ=0.80)", "提前误判 (最难)", "95% CI / 真救回", "受扰实测准度"]):
        set_cell(t8.cell(0, c), h, size=8.6, bold=True, color=TEAL, fill=BG_TINT_TEAL, align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    rows8 = [
        ("全图平滑", "3.41% → 3.01%", "−0.40* (88.6%)", "69.1→69.8%"),
        ("首笔 ±8", "4.62% → 4.06%", "−0.56* (88.0%)", "65.9→66.6%"),
        ("未见 ±12", "6.39% → 5.84%", "−0.56* (74.4%)", "58.8→59.4%"),
    ]
    for r, row in enumerate(rows8, start=1):
        for c, val in enumerate(row):
            set_cell(t8.cell(r, c), val, size=8.8, bold=(c in (0, 2, 3)), color=TEAL if c >= 2 else INK_BODY, fill=BG_SUBTLE if r % 2 == 0 else None, align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    set_table_borders(t8)

    add_rich_lines(
        s8, Inches(7.72), Inches(4.14), Inches(4.95), Inches(2.76),
        [
            [("1. 固定置信度 + 3架构风险头 (GRU+TCN+MLP)：\n", True, TEAL), ("以 Conf − 0.55·P_risk 对齐同等干净停笔数，三轴随机与最难 6/6 项全部统计显著（* 95% CI 全 <0），拦截样本 74.4%–98.0% 真救回！", False, INK_BODY)],
            [("2. 诚实边界发现（单视角强时序器对照）：\n", True, RED), ("在单视角盲测 k=3 下，StopEns_Temp3 虽稳胜单 Causal_GRU 并大幅碾压置信度（−1.9~−2.5 pp），但静态 Wait_MLP 更保守；且直接对单视角强时序器叠加线性 −w·P_risk 扣分 95% CI 跨 0——证明风险门控应优先配对固定置信度或跨视角底座。", False, INK_BODY)],
        ],
        size=9.4, line_spacing=1.24, space_after=6,
    )

    # =========================================================================
    # SLIDE 9: 实验设置消融（1/2）——结构、分辨率、3ch 笔序与轮数消融
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(
        s9,
        "04  EXPERIMENTAL SETTINGS & ABLATIONS (1/2)  ·  结构、分辨率与 3ch 时序视觉消融",
        "形状主导（−52.1pp）、128px 助深视觉却伤浅 CNN，3ch 时序笔序跨架构普适",
        9,
    )

    add_text(s9, Inches(0.65), Inches(1.40), Inches(5.95), Inches(0.30), "A. 笔画级结构消融（SketchXAI Tiny, 20 轮 · 测试 103,500 张）", size=11.0, color=INK, bold=True)
    cd9a = CategoryChartData()
    cd9a.categories = ["仅全图\n基准", "去笔内形状\n(BiLSTM)", "去起点位置\n(Linear)", "去笔序嵌入\n(Embed)", "改混合前缀\n训练"]
    cd9a.add_series("完整图 Top-1 (%)", [74.26, 22.14, 66.75, 73.79, 75.59])
    cd9a.add_series("最多三笔 Top-1 (%)", [50.22, 10.68, 45.81, 49.95, 60.20])

    ch9a_shp = s9.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.55), Inches(1.74), Inches(6.05), Inches(4.15), cd9a
    )
    ch9a = ch9a_shp.chart
    style_chart_common(ch9a, True, XL_LEGEND_POSITION.TOP, 9.2)
    style_axis(ch9a.category_axis, font_size=9.2, grid=False)
    style_axis(ch9a.value_axis, font_size=9.2, num_format='0"%"', grid=True, min_v=0, max_v=90, major_unit=15)
    ch9a.series[0].format.fill.solid()
    ch9a.series[0].format.fill.fore_color.rgb = TEAL
    ch9a.series[1].format.fill.solid()
    ch9a.series[1].format.fill.fore_color.rgb = SAND
    set_series_data_labels(ch9a.series[0], fmt="0.0", font_size=8.5, color=TEAL, pos=XL_LABEL_POSITION.OUTSIDE_END)
    set_series_data_labels(ch9a.series[1], fmt="0.0", font_size=8.5, color=INK_BODY, pos=XL_LABEL_POSITION.OUTSIDE_END)

    add_text(
        s9, Inches(0.65), Inches(5.98), Inches(5.85), Inches(0.92),
        "结论：信息贡献排序为 笔内形状 (−52.1 pp) ≫ 起点位置 (−7.5 pp) ≫ 笔序 (−0.5 pp)；不改架构仅混入未画完前缀训练，三笔准确率直涨 +10.0 pp（50.2% → 60.2%）。",
        size=10.1, color=INK_BODY, line_spacing=1.28,
    )

    add_text(s9, Inches(6.95), Inches(1.40), Inches(5.75), Inches(0.30), "B. 128px 分辨率与 3 通道时序笔序单变量增益（103.5k 测试集）", size=11.0, color=INK, bold=True)
    cd9b = CategoryChartData()
    cd9b.categories = [
        "8-Layer CNN\n(32→128 反例)",
        "ResNet-18\n(128 Gray→3ch)",
        "ViT 6-Layer\n(128 Gray→3ch)",
        "DenseNet-BC\n(64→128px)",
        "ConvNeXt\n(64→128px)",
        "ViT 6-Layer\n(64→128px)",
    ]
    cd9b.add_series("完整图净变化 (pp)", [-6.23, 0.53, 0.94, 1.20, 2.30, 2.87])

    ch9b_shp = s9.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Inches(6.85), Inches(1.74), Inches(5.85), Inches(3.75), cd9b
    )
    ch9b = ch9b_shp.chart
    style_chart_common(ch9b, False)
    style_axis(ch9b.category_axis, font_size=9.0, grid=False)
    ch9b.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    style_axis(ch9b.value_axis, font_size=9.2, num_format='+0;-0;0', grid=True, min_v=-8, max_v=4, major_unit=2)
    ch9b.plots[0].gap_width = 55
    for idx, val in enumerate([-6.23, 0.53, 0.94, 1.20, 2.30, 2.87]):
        pt = ch9b.series[0].points[idx]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = RED if val < 0 else (SAND if idx in (1, 2) else TEAL)
    disable_invert_if_negative(ch9b.series[0])
    set_series_data_labels(ch9b.series[0], fmt='+0.00;-0.00', font_size=9.0, color=INK, pos=XL_LABEL_POSITION.OUTSIDE_END)

    add_rich_lines(
        s9, Inches(6.95), Inches(5.55), Inches(5.72), Inches(1.40),
        [
            [("3通道时序笔序单变量收益：", True, TEAL), ("在已有 128px 满配 Combo 底座上仅加笔序 j/t + 最新笔高亮，ResNet-18 k3 +0.72 pp，ViT k3 更是大涨 +1.01 pp (+1,046 张)！", False, INK_BODY)],
            [("轮数与反例：", True, RED), ("同尺度 16→50 轮近饱和；浅层 8-Layer CNN 强切 128px 因感受野失配反跌 −6.23 pp；CNN 切 128px 先跌后涨而 ViT 插值当轮即涨 +1.64 pp。", False, INK_BODY)],
        ],
        size=9.8, line_spacing=1.24, space_after=5,
    )

    # =========================================================================
    # SLIDE 10: 实验设置消融（2/2）——静态扩容、幅值无免费午餐与温度校准 T 核查
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(
        s10,
        "04  EXPERIMENTAL SETTINGS & ABLATIONS (2/2)  ·  幅值消融、静态扩容与温度校准",
        "跨机制无免费午餐；验证集温度缩放排除过自信假象，证实双赢真实稳健",
        10,
    )

    add_text(s10, Inches(0.60), Inches(1.40), Inches(6.55), Inches(0.28), "A. 平滑幅值扫描 vs 双机制 Combo（24 轮 Coord Trans.，最难三笔 Top-1）", size=10.6, color=INK, bold=True)
    cd10 = CategoryChartData()
    cd10.categories = ["无平滑\n(Base)", "平滑\namp=2.5", "平滑\namp=4.5", "平滑\namp=7.5", "双机制\nCombo"]
    cd10.add_series("全图平滑手抖 (8选最难)", [53.10, 53.01, 53.57, 53.78, 53.49])
    cd10.add_series("首笔局部偏滑 ±8 (8选最难)", [41.91, 42.10, 42.28, 43.06, 49.42])

    ch10_shp = s10.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.50), Inches(1.74), Inches(6.75), Inches(4.22), cd10
    )
    ch10 = ch10_shp.chart
    style_chart_common(ch10, True, XL_LEGEND_POSITION.TOP, 9.2)
    style_axis(ch10.category_axis, font_size=9.3, grid=False)
    style_axis(ch10.value_axis, font_size=9.0, num_format='0"%"', grid=True, min_v=36, max_v=58, major_unit=4)
    ch10.plots[0].gap_width = 75
    ch10.series[0].format.fill.solid()
    ch10.series[0].format.fill.fore_color.rgb = TEAL
    ch10.series[1].format.fill.solid()
    ch10.series[1].format.fill.fore_color.rgb = RED
    set_series_data_labels(ch10.series[0], fmt="0.0", font_size=8.5, color=TEAL, pos=XL_LABEL_POSITION.OUTSIDE_END)
    set_series_data_labels(ch10.series[1], fmt="0.0", font_size=8.7, color=RED, pos=XL_LABEL_POSITION.OUTSIDE_END)

    add_text(
        s10, Inches(0.60), Inches(6.02), Inches(6.65), Inches(0.92),
        "静态扩容 vs 在线：24 轮紧预算静态 3× 峰值（80.11%）；50 轮完整余弦零存储在线 Combo 反超（80.73%）并多赚 +8.89 pp 抗偏滑红利。拉大平滑至 amp=7.5 仍无法替偏滑（43.1% vs 49.4%）。",
        size=9.8, color=INK_BODY, line_spacing=1.26,
    )

    # 右：温度缩放校准（Guo 2017）防过自信核查表
    add_text(s10, Inches(7.45), Inches(1.40), Inches(5.22), Inches(0.28), "B. 固定置信度 τ=0.80 温度校准核查（防过自信装早停）", size=10.6, color=TEAL, bold=True)
    t10_shp = s10.shapes.add_table(8, 4, Inches(7.45), Inches(1.74), Inches(5.22), Inches(3.25))
    t10 = t10_shp.table
    for ci, cw in enumerate([1.72, 0.62, 1.44, 1.44]):
        t10.columns[ci].width = Inches(cw)
    for c, h in enumerate(["纯课程模型", "温度 T", "原始 τ=0.80", "校准 cal τ=0.80"]):
        set_cell(t10.cell(0, c), h, size=8.9, bold=True, color=TEAL, fill=BG_TINT_TEAL, align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    rows10 = [
        ("1D-TCN (50ep)", "1.10", "73.69%@3.40笔", "75.80%@3.67笔"),
        ("Coord Trans.", "1.08", "76.03%@3.50笔", "77.46%@3.69笔"),
        ("ViT Gray→3ch", "1.05", "74.0→74.7% (早)", "74.9→75.7% (早)"),
        ("R18 Gray→3ch", "1.05", "75.4→75.8% (早)", "76.3→76.8% (早)"),
        ("Pure-Seq 3M", "1.00", "78.79%@3.76笔", "78.79%@3.76笔"),
        ("Pure-5M (甜点)", "0.95", "80.97%@3.89笔", "80.14%@3.75笔"),
        ("Pure-8M Master", "0.93", "81.37%@3.97笔", "80.17%@3.76笔"),
    ]
    for r, row in enumerate(rows10, start=1):
        for c, val in enumerate(row):
            hi = (r in (3, 4) and c >= 2) or (r == 5 and c == 1)
            set_cell(t10.cell(r, c), val, size=8.8, bold=(c == 0 or hi), color=RED if hi else INK_BODY, fill=BG_TINT_TEAL if r in (3, 4, 6) else (BG_SUBTLE if r % 2 == 0 else None), align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    set_table_borders(t10)

    add_rich_lines(
        s10, Inches(7.45), Inches(5.12), Inches(5.22), Inches(1.82),
        [
            [("校准核查结论：", True, TEAL), ("① 1D-TCN (T=1.10) 与 Coord (T=1.08) 未校准略过自信，但校准后 1D-TCN (3.67笔) 仍为全单模最早；② R18/ViT Temp-3ch 在相同 T=1.05 下校准前后双双更早更准；③ Pure-5M 校准后 (80.14%@3.75笔) 与 8M (80.17%@3.76笔) 几乎重合，坐实 5M 为最佳拐点。", False, INK_BODY)],
        ],
        size=9.4, line_spacing=1.24, space_after=4,
    )

    # =========================================================================
    # SLIDE 11: 研究发现、通用 ML 启示与诚实边界（Findings · 20%）
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header(
        s11,
        "05  KEY FINDINGS, ML TAKEAWAYS & HONEST BOUNDARIES  ·  研究发现与诚实边界",
        "从 345 类早期笔画研究中提炼的核心规律、通用 ML 启示与诚实反例",
        11,
    )

    add_rect(s11, Inches(0.65), Inches(1.42), Inches(5.80), Inches(0.38), fill=BG_TINT_TEAL)
    add_text(s11, Inches(0.80), Inches(1.48), Inches(5.50), Inches(0.26), "A. 问题核心规律（Quick, Draw! 早期识别与时序早停）", size=11.6, color=TEAL, bold=True)

    left_f = [
        ("1. 时序笔序信号对视觉与坐标模型均具强泛化价值",
         "在 128px 视觉输入中加入因果相对笔序 j/t 与最新笔高亮，CNN (ResNet-18 k3 +0.72 pp) 与 ViT (k3 +1.01 pp) 在相同校准温度下同步实现停得更早且更准；1D-TCN 在固定置信度下创全单模最高早停答对率 (36.4%)。"),
        ("2. 「答什么」与「何时答」解耦 + 因果时序早停融合极具实效",
         "4 种因果时序停止器全部 0.0 未来泄漏且全 6 底座显著胜静态 MLP；Pure-5M / 8M 叠加 StopEns 在 k=3 达 71.80%（+5.1~5.3 pp），对齐 τ=0.80 同笔数净胜固定置信度 +1.36~+1.95 pp，345 类先验单模零视觉算力即涨 +1.49 pp。"),
        ("3. 轨迹偏差存在物理正交性与跨模态脆弱性不对称",
         "等幅 L∞≤8 下，序列抗平滑（−1.0 pp）但惧局部尖刺（−20.6 pp），像素 CNN 遇全图平滑跌幅超序列 2×。光栅化前双机制预处理让 4/4 异构架构全线提效。"),
    ]
    for i, (h, desc) in enumerate(left_f):
        yy = Inches(1.96 + i * 1.56)
        if i > 0:
            add_line(s11, Inches(0.65), yy - Inches(0.08), Inches(6.45), yy - Inches(0.08), color=LINE_LIGHT, width_pt=0.7)
        add_text(s11, Inches(0.65), yy, Inches(5.80), Inches(0.28), h, size=11.5, color=INK, bold=True)
        add_text(s11, Inches(0.65), yy + Inches(0.30), Inches(5.80), Inches(1.12), desc, size=10.0, color=INK_BODY, line_spacing=1.28)

    add_line(s11, Inches(6.66), Inches(1.42), Inches(6.66), Inches(6.55), color=LINE_LIGHT, width_pt=1.0)

    add_rect(s11, Inches(6.88), Inches(1.42), Inches(5.80), Inches(0.38), fill=BG_TINT_RED)
    add_text(s11, Inches(7.03), Inches(1.48), Inches(5.50), Inches(0.26), "B. 通用 ML 启示与诚实失效边界（Where It Fails）", size=11.6, color=RED, bold=True)

    right_f = [
        ("4. 校准核查与强基线对照是防止虚假领先的关键",
         "未校准的固定置信度会掩盖模型过自信（如 1D-TCN T=1.10 vs 融合 T=0.93），必须双报校准前后前沿；Mori 强线性基线（分差+步数）将早停真实净优与弱基线错觉清晰剥离。"),
        ("5. 反例一：早停融合与多模扩容的真实边际收益边界",
         "StopEns 相对单最优时序器（GRU/LSTM）干净图增幅仅 +0.02~+0.08 pp（核心在降方差与稳定）；Pure-5M (83.33% / k3 71.80%) 已近早停饱和，扩至 8M 增益极微；8-Layer CNN 切 128px 反跌 −6.23 pp。"),
        ("6. 反例二：抗扰防线并非“处处盲加都有效”",
         "风险门控在固定置信度 τ=0.80（6/6 统计显著）与跨视角 3M（12.0%→6.2%）上大胜，但直接对单视角强时序器加线性扣分 95% CI 跨 0；平滑 TTA 塞入干净等待网在强偏滑下反增提前误判 (+1.5~2.6 pp)。"),
    ]
    for i, (h, desc) in enumerate(right_f):
        yy = Inches(1.96 + i * 1.56)
        if i > 0:
            add_line(s11, Inches(6.88), yy - Inches(0.08), Inches(12.68), yy - Inches(0.08), color=LINE_LIGHT, width_pt=0.7)
        add_text(s11, Inches(6.88), yy, Inches(5.80), Inches(0.28), h, size=11.5, color=INK, bold=True)
        add_text(s11, Inches(6.88), yy + Inches(0.30), Inches(5.80), Inches(1.12), desc, size=10.0, color=INK_BODY, line_spacing=1.28)

    add_text(
        s11, Inches(0.65), Inches(6.64), Inches(12.05), Inches(0.32),
        "独立外部对照脚注（不混入纯课程主线）：Track B 含 ImageNet 预训练 25 路在线早停 72.89%，流式 EOF 仅 4.4% 条件转交 plus（省 75.8% 调用）达 73.99%；已知画完终图专用评分器纯课程 84.46% / 含预训练 85.30%。",
        size=8.8, color=INK_MUTED,
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved realigned {len(prs.slides)}-slide editable PPTX to {OUT_PPTX} ({OUT_PPTX.stat().st_size} bytes)")
    try:
        prs.save(str(OUT_PPTX_PRIMARY))
        print(f"Also updated primary {OUT_PPTX_PRIMARY}")
    except PermissionError:
        print(f"Note: {OUT_PPTX_PRIMARY.name} is open/locked; kept updated version in {OUT_PPTX.name}")


if __name__ == "__main__":
    build()
