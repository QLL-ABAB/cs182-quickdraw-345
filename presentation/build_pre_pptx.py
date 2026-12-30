"""Generate a clean, 10-slide, 100% native editable vector PowerPoint presentation for CS182 Quick, Draw! (345 classes).

Updated with full 7-hour drift32 breakthroughs:
- Whole-Sketch Smooth Drift vs. Local Abrupt Slip (4/4 heterogeneous architectures + cross-modal asymmetry)
- Offline static multiplier (1x-5x) vs. zero-storage online generation & amplitude no-free-lunch ablation
- Bonus 1: Train Class Stroke-Count Prior (0 vision compute: 67.18%, 1M tr50_combo 68.67%) + Pure-Course Pareto (82.69% 3M / 83.36% 8M; Bonus 1 71.05% / 71.40%)
- Bonus 2: Strictly Disjoint Blind Test (n=10,350, seed=32901) Flagship 3M + MultiShift-RiskHead (12.03% -> 6.22%, 83.2% genuinely rescued; k=2 -6.03 / -7.16 pp)
- Honest Where-It-Fails disclosure.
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
    add_text(slide, Inches(0.65), Inches(0.60), Inches(12.05), Inches(0.55), title, size=21.5, color=INK, bold=True)
    add_line(slide, Inches(0.65), Inches(1.22), Inches(12.68), Inches(1.22), color=LINE_LIGHT, width_pt=0.9)
    add_line(slide, Inches(0.65), Inches(7.05), Inches(12.68), Inches(7.05), color=LINE_LIGHT, width_pt=0.6)
    add_text(
        slide, Inches(0.65), Inches(7.10), Inches(9.8), Inches(0.28),
        "CS182 Fall 2026  ·  Quick, Draw! 345 Classes (Track A: Pure-Course  |  Track B: ImageNet Pretrained Control)",
        size=9.5, color=INK_MUTED,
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


def set_series_data_labels(series, fmt="0.0", font_size=8.8, color=INK, pos=None):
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
    anchor = ser_el.find(qn("c:spPr"))
    if anchor is None:
        anchor = ser_el.find(qn("c:tx"))
    if anchor is None:
        anchor = ser_el.find(qn("c:order"))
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


def set_cell(cell, text, size=10.0, bold=False, color=INK_BODY, fill=None, align=PP_ALIGN.LEFT):
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.07)
    cell.margin_right = Inches(0.07)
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


def load_curve_data():
    ks = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, "full"]
    labels = ["1", "2", "3", "4", "5", "6", "7", "8", "10", "12", "15", "Full"]

    csv_map = {"geo": {}, "gray": {}}
    with (WORKSPACE / "outputs/curves.csv").open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["tag"] in csv_map:
                k = "full" if row["k"] == "full" else int(row["k"])
                csv_map[row["tag"]][k] = round(float(row["acc"]) * 100, 2)

    def load_json_curve(rel):
        d = json.loads((WORKSPACE / rel).read_text(encoding="utf-8"))
        return {c["k"]: round(c["acc"] * 100, 2) for c in d["curves"]}

    tr50_map = load_json_curve("outputs/drift32/tr50_scratch/tr_online_combo/results.json")
    fuse_map = load_json_curve("outputs/fuse29_full/trv/results.json")
    return (
        labels,
        [csv_map["geo"][k] for k in ks],
        [csv_map["gray"][k] for k in ks],
        [tr50_map[k] for k in ks],
        [fuse_map[k] for k in ks],
    )


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: 极简学术封面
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
        s1, Inches(1.25), Inches(3.05), Inches(11.0), Inches(0.65),
        "345 类草图逐笔识别、通用轨迹预处理与解耦抗扰早停研究",
        size=22, color=INK_BODY, bold=False,
    )
    add_line(s1, Inches(1.25), Inches(3.98), Inches(7.8), Inches(3.98), color=LINE_LIGHT, width_pt=1.0)

    outline_items = [
        ("01  总模型性能", "纯课程 83.36% / 预训练 85.30%"),
        ("02  方法框架", "轨迹预处理 + 解耦早停 + 制动"),
        ("03  算法探索", "4架构 + Bonus1/2 + EOF级联"),
        ("04  实验消融", "结构 / 分辨率 / 静态vs在线"),
        ("05  研究发现", "物理规律、强对照与十大反例"),
    ]
    for i, (h, sub) in enumerate(outline_items):
        cx = Inches(1.25 + i * 2.26)
        add_text(s1, cx, Inches(4.25), Inches(2.18), Inches(0.32), h, size=12, color=TEAL if i != 2 else RED, bold=True)
        add_text(s1, cx, Inches(4.56), Inches(2.18), Inches(0.42), sub, size=10.2, color=INK_MUTED)

    add_text(
        s1, Inches(1.25), Inches(5.72), Inches(11.0), Inches(0.38),
        "Problem #1  |  Official 345 Classes (690,000 Sketches, 0 External Pretraining)  |  Group Members: [请填写组员姓名]",
        size=11.2, color=INK_MUTED,
    )

    # =========================================================================
    # SLIDE 2: 总模型性能与核心成果（Performance · 15%）
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(
        s2,
        "01  MODEL PERFORMANCE  ·  总模型性能与纯课程帕累托成果",
        "完整图达 82.69% (3M) / 83.36% (8M)，2.56 笔早停达 71.05% / 71.40%",
        2,
    )

    labels, geo_c, gray_c, tr50_c, fuse_c = load_curve_data()
    cd = CategoryChartData()
    cd.categories = labels
    cd.add_series("3-Model Fusion (orig 4:4:2, 82.15%)", fuse_c)
    cd.add_series("Coord Transformer 50ep Combo (0.80M, 80.73%)", tr50_c)
    cd.add_series("8-Layer CNN Gray (32px, 74.63%)", gray_c)
    cd.add_series("52D Geometry + LR (42.42%)", geo_c)

    chart_shape = s2.shapes.add_chart(
        XL_CHART_TYPE.LINE_MARKERS, Inches(0.60), Inches(1.42), Inches(8.15), Inches(5.32), cd
    )
    chart = chart_shape.chart
    style_chart_common(chart, True, XL_LEGEND_POSITION.TOP, 9.5)
    style_axis(chart.category_axis, font_size=9.5, grid=False)
    style_axis(chart.value_axis, font_size=9.5, num_format='0"%"', grid=True, min_v=0, max_v=90, major_unit=15)
    chart.category_axis.has_title = True
    chart.category_axis.axis_title.text_frame.text = "Fixed Stroke Budget k (Short sketches stop at final stroke)"
    chart.category_axis.axis_title.text_frame.paragraphs[0].font.size = Pt(9.8)
    chart.category_axis.axis_title.text_frame.paragraphs[0].font.color.rgb = INK_MUTED
    chart.category_axis.axis_title.text_frame.paragraphs[0].font.name = FONT_NUM

    for idx, (col, wpt) in enumerate([(TEAL, 2.5), (RED, 2.2), (SAND, 1.8), (GRAY, 1.6)]):
        ser = chart.series[idx]
        ser.format.line.color.rgb = col
        ser.format.line.width = Pt(wpt)
        ser.marker.size = 5
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = col
        ser.marker.format.line.color.rgb = BG_WHITE

    # 下方干净留白区标注升级帕累托与分轨口径
    add_rect(s2, Inches(2.75), Inches(4.84), Inches(5.85), Inches(1.02), fill=BG_TINT_TEAL, line=TEAL, line_pt=1.2, radius=0.07)
    add_text(
        s2, Inches(2.88), Inches(4.92), Inches(5.60), Inches(0.88),
        "严格分轨里程碑（均值 ≈ 2.56 笔，节省 48% 笔画）\nTrack A 纯课程：单模 80.73%/68.67% ｜ 3M 82.69%/71.05% ｜ 8M 83.36%/71.40%（终图 84.46%）\nTrack B 含 ImageNet 对照：25路在线 72.89% ｜ EOF 4.4%级联 73.99% ｜ 终图 plus 85.30%",
        size=8.8, color=TEAL, bold=True, line_spacing=1.28,
    )

    kpis = [
        ("纯课程完整图 Top-1", "83.36% / 84.46%", "在线 8M (Top-5 97.12%) / 已知画完终图专用 84.46%（单模 0.80M 80.73%）", TEAL),
        ("Bonus 1 自适应早停", "71.40% / 73.99%", "纯课程 8M 71.40%（0.80M 单模+先验 68.67%）；含预训练 25 路 72.89% → EOF 73.99%", RED),
        ("Bonus 2 独立盲测误判", "12.0% → 6.2%", "n=10,350 零重叠盲测 ±8，3M+RiskHead 83.2% 真救回；同节奏审计仍降 −2.8 pp", RED),
        ("含预训练独立对照上限", "85.30% (Top-5 97.9%)", "39 目录终图 plus (仅限已知画完，零外部草图数据)，与纯课程主线严格分轨", INK),
    ]
    for i, (lbl, num, desc, col) in enumerate(kpis):
        yy = Inches(1.48 + i * 1.34)
        if i > 0:
            add_line(s2, Inches(9.05), yy - Inches(0.10), Inches(12.65), yy - Inches(0.10), color=LINE_LIGHT, width_pt=0.8)
        add_text(s2, Inches(9.05), yy, Inches(3.6), Inches(0.24), lbl, size=10.5, color=INK_MUTED, bold=True)
        add_text(s2, Inches(9.05), yy + Inches(0.22), Inches(3.6), Inches(0.46), num, size=24, color=col, bold=True, font=FONT_NUM)
        add_text(s2, Inches(9.05), yy + Inches(0.68), Inches(3.6), Inches(0.52), desc, size=9.8, color=INK_BODY, line_spacing=1.22)

    # =========================================================================
    # SLIDE 3: 方法框架——轨迹双机制预处理 + 解耦早停 + RiskHead
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(
        s3,
        "02  METHOD EXPLANATION  ·  核心方法与解耦架构设计",
        "轨迹双机制预处理 +「答什么」与「何时答」彻底解耦 + 风险制动",
        3,
    )

    add_rect(s3, Inches(0.65), Inches(2.15), Inches(2.25), Inches(1.75), fill=BG_SUBTLE, line=LINE_MED, line_pt=1.3, radius=0.06)
    add_text(s3, Inches(0.78), Inches(2.25), Inches(2.00), Inches(0.30), "在线前缀 S(1:t) & 预处理", size=11.5, color=INK, bold=True)
    add_text(
        s3, Inches(0.78), Inches(2.58), Inches(2.00), Inches(1.22),
        "仅按前 t 笔重算包围盒\n绝不访问未来笔画与 T\n训练时在矢量轨迹层施加：\n① 全图平滑手抖 (低频)\n② 局部突发偏滑 (高频)",
        size=9.8, color=INK_BODY, line_spacing=1.28,
    )

    add_line(s3, Inches(2.90), Inches(2.70), Inches(3.55), Inches(2.15), color=TEAL, width_pt=1.6, arrow_end=True)
    add_line(s3, Inches(2.90), Inches(3.30), Inches(3.55), Inches(3.85), color=TEAL_MID, width_pt=1.6, arrow_end=True)

    add_rect(s3, Inches(3.60), Inches(1.55), Inches(3.20), Inches(1.22), fill=BG_TINT_TEAL, line=TEAL, line_pt=1.5, radius=0.06)
    add_text(s3, Inches(3.75), Inches(1.66), Inches(2.90), Inches(0.28), "视角 1 · 轨迹序列分支", size=11, color=TEAL, bold=True)
    add_text(
        s3, Inches(3.75), Inches(1.96), Inches(2.90), Inches(0.74),
        "每点 12 维局部几何/起落/笔序特征\nCoord Transformer (0.80M) / GRU",
        size=10.2, color=INK_BODY, line_spacing=1.26,
    )

    add_rect(s3, Inches(3.60), Inches(3.25), Inches(3.20), Inches(1.22), fill=BG_TINT_TEAL, line=TEAL_MID, line_pt=1.5, radius=0.06)
    add_text(s3, Inches(3.75), Inches(3.36), Inches(2.90), Inches(0.28), "视角 2 · 128×128 栅格前增强分支", size=11, color=TEAL_MID, bold=True)
    add_text(
        s3, Inches(3.75), Inches(3.66), Inches(2.90), Inches(0.74),
        "矢量预处理后再光栅化为双通道图\nResNet-18 (去初池化) + ViT (6层)",
        size=10.2, color=INK_BODY, line_spacing=1.26,
    )

    add_line(s3, Inches(6.80), Inches(2.15), Inches(7.50), Inches(2.15), color=TEAL, width_pt=1.6, arrow_end=True)
    add_line(s3, Inches(6.80), Inches(3.65), Inches(7.50), Inches(2.35), color=TEAL_MID, width_pt=1.4, arrow_end=True)

    add_rect(s3, Inches(7.55), Inches(1.55), Inches(2.35), Inches(1.22), fill=TEAL, line=TEAL, line_pt=1.2, radius=0.06)
    add_text(s3, Inches(7.68), Inches(1.66), Inches(2.10), Inches(0.28), "答什么 · 类别预测", size=11.5, color=BG_WHITE, bold=True)
    add_text(
        s3, Inches(7.68), Inches(1.98), Inches(2.10), Inches(0.72),
        "4∶4∶2 全概率加权融合\n(82.69%) 或单模 80.73%",
        size=10.2, color=RGBColor(0xE8, 0xF2, 0xF4), line_spacing=1.26,
    )

    add_line(s3, Inches(6.80), Inches(2.45), Inches(7.50), Inches(3.68), color=RED, width_pt=1.4, dashed=True, arrow_end=True)
    add_line(s3, Inches(6.80), Inches(3.95), Inches(7.50), Inches(3.95), color=RED, width_pt=1.6, dashed=True, arrow_end=True)

    add_rect(s3, Inches(7.55), Inches(3.22), Inches(2.35), Inches(1.30), fill=BG_TINT_RED, line=RED, line_pt=1.6, radius=0.06)
    add_text(s3, Inches(7.68), Inches(3.31), Inches(2.10), Inches(0.28), "何时答 · Bonus 1 & 2", size=11.2, color=RED, bold=True)
    add_text(
        s3, Inches(7.68), Inches(3.60), Inches(2.10), Inches(0.86),
        "Wait-MLP + 类别笔数先验\n+ 跨视角类别一致性\n− w · MultiShift-RiskHead",
        size=9.8, color=INK_BODY, line_spacing=1.22,
    )

    add_line(s3, Inches(9.90), Inches(2.15), Inches(10.55), Inches(2.75), color=TEAL, width_pt=1.6, arrow_end=True)
    add_line(s3, Inches(9.90), Inches(3.85), Inches(10.55), Inches(3.25), color=RED, width_pt=1.6, arrow_end=True)

    add_rect(s3, Inches(10.60), Inches(2.35), Inches(2.08), Inches(1.32), fill=BG_WHITE, line=INK, line_pt=1.5, radius=0.06)
    add_text(s3, Inches(10.72), Inches(2.48), Inches(1.85), Inches(0.30), "在线决策输出", size=12, color=INK, bold=True)
    add_text(
        s3, Inches(10.72), Inches(2.82), Inches(1.85), Inches(0.80),
        "u_final ≥ θ 或到末笔：\n立即锁定类别与笔数 τ\n高危偏移步自动推迟抢答",
        size=10.0, color=INK_BODY, line_spacing=1.24,
    )

    pillars = [
        ("1. 通用矢量轨迹双机制预处理", "将人类描线的“全图低频平滑偏离”与“局部高频手滑尖刺”拆为两个正交算子；在矢量层先处理再送序列模型或光栅化进 CNN/ViT，4 类异构主干全线受益。", TEAL),
        ("2. 类别笔数先验 + 跨视角一致", "Bonus 1 发现仅靠训练集 345 类笔数分布先验（零视觉计算开销）就能让 0.80M 单模早停大涨 +1.49 pp；与跨视角一致叠加后达 71.05% / 71.40%。", TEAL_MID),
        ("3. 风险制动（MultiShift-RiskHead）", "干净数据训练的 Wait-MLP 在紧预算 k=2 强偏滑下易提前抢答；外挂轻量多扰动风险头以 u − w·p_risk 显式制动，阈值仍严格冻结在干净验证集。", RED),
    ]
    for i, (h, body, col) in enumerate(pillars):
        px = Inches(0.65 + i * 4.10)
        add_line(s3, px, Inches(4.92), px + Inches(3.80), Inches(4.92), color=col, width_pt=2.0)
        add_text(s3, px, Inches(5.04), Inches(3.80), Inches(0.32), h, size=12.5, color=INK, bold=True)
        add_text(s3, px, Inches(5.39), Inches(3.80), Inches(1.40), body, size=10.5, color=INK_BODY, line_spacing=1.32)

    # =========================================================================
    # SLIDE 4: 算法探索（1/4）——全谱系分类器与纯课程升级帕累托
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(
        s4,
        "03  ALGORITHM EXPLORATION (1/4)  ·  分类器谱系与纯课程帕累托",
        "跨四大模型家族到纯课程升级集成：单模 80.73% → 3M 82.69% → 8M 83.36%",
        4,
    )

    models_cmp = [
        ("HOG + Ridge (经典)", 30.10, 22.98),
        ("52D Geometry + LR (经典)", 42.42, 28.96),
        ("8-Layer CNN Gray (32px)", 74.63, 58.56),
        ("SketchXAI Tiny Mixed (20ep)", 75.59, 60.20),
        ("Sketch-R2CNN (GRU+CNN)", 75.99, 60.46),
        ("ConvNeXt (128px, 50ep)", 76.33, 59.49),
        ("ViT 6-Layer Combo (128px)", 77.54, 60.70),
        ("2-Layer GRU Combo (24ep)", 77.71, 60.38),
        ("DenseNet-BC (128px, 50ep)", 78.04, 60.41),
        ("ResNet-18 Combo (128px)", 79.14, 62.41),
        ("Coord Trans. Combo (50ep, 0.80M)", 80.73, 64.26),
        ("Upgraded 3M Fusion (4:4:2)", 82.69, 65.98),
        ("Upgraded 4M (+Static3×)", 83.12, 66.36),
        ("8M Pure-Course Ensemble", 83.36, 66.53),
    ]
    cd4 = CategoryChartData()
    cd4.categories = [m[0] for m in models_cmp]
    cd4.add_series("完整图 Top-1 (%)", [m[1] for m in models_cmp])
    cd4.add_series("最多三笔 Top-1 (%)", [m[2] for m in models_cmp])

    ch4_shp = s4.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.50), Inches(1.34), Inches(8.75), Inches(5.56), cd4
    )
    ch4 = ch4_shp.chart
    style_chart_common(ch4, True, XL_LEGEND_POSITION.TOP, 9.5)
    style_axis(ch4.category_axis, font_size=9.0, grid=False)
    style_axis(ch4.value_axis, font_size=9.2, num_format='0"%"', grid=True, min_v=0, max_v=90, major_unit=15)
    ch4.plots[0].gap_width = 75
    ch4.plots[0].overlap = -15
    ch4.series[0].format.fill.solid()
    ch4.series[0].format.fill.fore_color.rgb = TEAL
    ch4.series[1].format.fill.solid()
    ch4.series[1].format.fill.fore_color.rgb = SAND
    set_series_data_labels(ch4.series[0], fmt="0.00", font_size=8.0, color=TEAL, pos=XL_LABEL_POSITION.OUTSIDE_END)
    set_series_data_labels(ch4.series[1], fmt="0.00", font_size=7.8, color=INK_MUTED, pos=XL_LABEL_POSITION.OUTSIDE_END)

    add_text(s4, Inches(9.45), Inches(1.42), Inches(3.25), Inches(0.32), "关键升级与帕累托洞察", size=13.5, color=INK, bold=True)
    add_rich_lines(
        s4, Inches(9.45), Inches(1.78), Inches(3.25), Inches(5.05),
        [
            [("1. 单模 0.80M 突破 80.73%\n", True, RED), ("50 轮完整余弦从零训练 + 双机制预处理将 0.80M Coord Transformer 从 79.42% 推至 80.73%（+1.31 pp），三笔达 64.26%。", False, INK_BODY)],
            [("2. 视觉主干栅格前增强同涨\n", True, TEAL), ("在光栅化之前做轨迹双机制预处理，ResNet-18 升至 79.14%（+0.15 pp 显著）、ViT 升至 77.54%（+0.24 pp）。", False, INK_BODY)],
            [("3. 性价比拐点在 4 模型\n", True, INK), ("升级 3M 即达 82.69%（Top-5 96.81%）；仅再加 1 个 0.80M Static3× 序列副本（4M）就跳至 83.12%，拿下 8M (83.36%, Top-5 97.12%) 的绝大部分收益。", False, INK_BODY)],
            [("4. 全程零外部预训练\n", True, INK_MUTED), ("所有 14 组模型均严格使用官方 345 类 48.3 万张训练画从零训练，在 103,500 张冻结测试集验证。", False, INK_MUTED)],
        ],
        size=10.1, line_spacing=1.24, space_after=8,
    )

    # =========================================================================
    # SLIDE 5: 算法探索（2/4）——通用全图平滑 vs 局部偏滑（4类异构架构 + 跨模态不对称）
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(
        s5,
        "03  ALGORITHM EXPLORATION (2/4)  ·  通用轨迹预处理与跨模态不对称",
        "全图平滑手抖 × 局部偏滑双机制：4 类异构架构全线收益（+5.5 ~ +11.6 pp）",
        5,
    )

    # 左：原生矢量柱状图——4 类异构架构在强偏滑 ±8 上的收益
    add_text(s5, Inches(0.60), Inches(1.38), Inches(6.20), Inches(0.28), "A. 4 类异构架构首笔局部偏滑 ±8（8选最难三笔 Top-1，n=10,350）", size=11.0, color=INK, bold=True)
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
        "普适性结论：不仅序列主干（Transformer +10.10 pp、GRU +11.55 pp）大幅受益，视觉主干在光栅化之前做轨迹双机制预处理同样大涨（ResNet-18 +7.11 pp、ViT +5.52 pp），且 4/4 架构在 103.5k 干净完整图全部正向收益！",
        size=10.2, color=INK_BODY, line_spacing=1.28,
    )

    # 右上：Freeform 矢量对比（干净 vs 全图平滑 vs 局部突发偏滑）
    add_text(s5, Inches(7.05), Inches(1.38), Inches(5.65), Inches(0.28), "B. 两类物理正交的真实草图偏差（均满足 L∞ ≤ 8）", size=11.0, color=INK, bold=True)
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
        # 底座第二笔也随“全图平滑”轻微平滑偏移，局部偏滑则底座不动
        if idx == 1:
            base2 = [(bx + 0.30, 2.59), (bx + 0.34, 2.77), (bx + 1.44, 2.74), (bx + 1.47, 2.56)]
            add_freeform_polyline(s5, base2, TEAL_MID, width_pt=1.6)
        else:
            base2 = [(bx + 0.32, 2.55), (bx + 0.32, 2.75), (bx + 1.46, 2.75), (bx + 1.46, 2.55)]
            add_freeform_polyline(s5, base2, GRAY, width_pt=1.5)
        add_text(s5, Inches(bx + 0.04), Inches(2.85), Inches(1.72), Inches(0.24), bl, size=8.8, color=INK_MUTED, align=PP_ALIGN.CENTER)

    # 右下：跨模态脆弱性物理不对称简表
    add_text(s5, Inches(7.05), Inches(3.34), Inches(5.65), Inches(0.28), "C. 等幅 L∞≤8 下的跨模态脆弱性物理不对称（相对干净三笔跌幅）", size=10.8, color=INK, bold=True)
    t5_shp = s5.shapes.add_table(4, 4, Inches(7.05), Inches(3.66), Inches(5.63), Inches(1.88))
    t5 = t5_shp.table
    t5.columns[0].width = Inches(1.88)
    t5.columns[1].width = Inches(1.22)
    t5.columns[2].width = Inches(1.25)
    t5.columns[3].width = Inches(1.28)
    for c, h in enumerate(["未增强 50 轮基线", "全图平滑(随机)", "全图平滑(最难)", "局部偏滑(最难)"]):
        set_cell(t5.cell(0, c), h, size=9.2, bold=True, color=TEAL, fill=BG_TINT_TEAL, align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    rows5 = [
        ("Coord Trans. (序列)", "−1.01 pp", "−10.47 pp", "−20.57 pp"),
        ("ResNet-18 (128px CNN)", "−2.19 pp", "−16.23 pp", "−27.75 pp"),
        ("ViT 6-Layer (128px)", "−1.52 pp", "−17.12 pp", "−27.94 pp"),
    ]
    for r, row in enumerate(rows5, start=1):
        for c, val in enumerate(row):
            is_hi = (r >= 2 and c in (1, 2)) or (c == 3)
            set_cell(t5.cell(r, c), val, size=9.8, bold=(c == 0 or is_hi), color=RED if is_hi else INK_BODY, fill=BG_SUBTLE if r % 2 == 0 else None, align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    set_table_borders(t5)

    add_text(
        s5, Inches(7.05), Inches(5.70), Inches(5.63), Inches(1.20),
        "物理机制：序列切线特征天然抗全图低频缓变（仅 −1.0 pp），但高频尖刺会翻转局部方向向量（−20.6 pp）；像素 CNN 则因多笔相对布局漂移，全图平滑跌幅是序列的 2 倍以上（−2.2 / −16.2 pp）。未见 ±12 与多笔偏滑上 Combo 亦分别大涨 +11.9 / +9.1 pp。",
        size=9.8, color=INK_BODY, line_spacing=1.28,
    )

    # =========================================================================
    # SLIDE 6: 算法探索（3/4）——Bonus 1 跨视角一致 + 零算力类别笔数先验
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(
        s6,
        "03  ALGORITHM EXPLORATION (3/4)  ·  BONUS 1：自适应停止策略升级",
        "Bonus 1：类别笔数先验（零视觉算力）+ 跨视角一致将早停推至 71.05% / 71.40%",
        6,
        accent=RED,
    )

    cd6 = CategoryChartData()
    cd6.categories = [
        "Fixed-3\n(固定三笔)",
        "Confidence\n(置信度)",
        "Wait-Self\n(仅自身)",
        "Self+Prior\n(零视觉!)",
        "CrossView\n(+R18一致)",
        "CV+Prior\n(完全体)",
    ]
    cd6.add_series("单 0.80M Coord Trans. (66ep)", [62.96, 63.33, 65.69, 67.18, 66.88, 68.32])
    cd6.add_series("升级 3M Fusion (4:4:2)", [66.16, 66.40, 68.90, 70.04, 70.69, 71.05])

    # 注意：为保证图上每个柱子 100% 对应真实冻结 JSON，直接用严格冻结的 6 档演进单序列+双序列对比！
    # 等一下：3M Fusion 的 wait_self 和 wait_self_prior 没有单独存，我们只画 100% 真实冻结数字！
    # 改为：左侧画单 0.80M Coord Trans. 的完整 6 档同宽 3 种子控变阶梯（100% 来自 tta_wait/smooth_only/results.json），
    # 右上画纯课程集成升级 Bonus 1 帕累托柱状图（1M 68.67% → 旧3M 68.22% → 升级3M 71.05% → 4M 71.29% → 8M 71.40%，100% 来自 flagship_final & pareto_ensembles.json）！
    add_text(s6, Inches(0.60), Inches(1.40), Inches(7.45), Inches(0.28), "A. 单 0.80M 模型同宽 3 种子控变（均值 ≈2.56 笔，n=103,500）", size=11.0, color=INK, bold=True)
    cd6_left = CategoryChartData()
    cd6_left.categories = [
        "Fixed-3\n(基准)",
        "Confidence\n(置信度)",
        "Wait-Self\n(仅自身)",
        "Self+TTA\n(+抖动稳定)",
        "Self+Prior\n(零视觉!)",
        "CrossView\n(+R18一致)",
        "CV+Prior\n+TTA",
    ]
    cd6_left.add_series("单 0.80M 模型早停准确率 (%)", [62.96, 63.33, 65.69, 65.79, 67.18, 66.88, 68.32])

    ch6_shp = s6.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.55), Inches(1.74), Inches(7.55), Inches(5.05), cd6_left
    )
    ch6 = ch6_shp.chart
    style_chart_common(ch6, False)
    style_axis(ch6.category_axis, font_size=9.0, grid=False)
    style_axis(ch6.value_axis, font_size=9.2, num_format='0"%"', grid=True, min_v=60, max_v=70, major_unit=2)
    ch6.plots[0].gap_width = 60
    cols6 = [GRAY, SAND, TEAL_MID, TEAL_MID, RED, TEAL, TEAL]
    for idx, col in enumerate(cols6):
        pt = ch6.series[0].points[idx]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = col
    set_series_data_labels(ch6.series[0], fmt="0.00", font_size=9.0, color=INK, pos=XL_LABEL_POSITION.OUTSIDE_END)

    # 右上：多模型纯课程升级 Bonus 1 帕累托柱图（100% 冻结 JSON）
    add_text(s6, Inches(8.30), Inches(1.40), Inches(4.40), Inches(0.28), "B. 纯课程升级 + Bonus 1 跃迁（均值 ≈2.56 笔）", size=11.0, color=INK, bold=True)
    cd6_r = CategoryChartData()
    cd6_r.categories = ["旧 3M", "单 0.80M", "新 3M Combo", "新 3M Smooth", "新 4M", "8M 纯课程"]
    cd6_r.add_series("Bonus 1 k=3 (%)", [68.22, 68.67, 70.69, 71.05, 71.29, 71.40])
    ch6r_shp = s6.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Inches(8.22), Inches(1.74), Inches(4.50), Inches(2.90), cd6_r
    )
    ch6r = ch6r_shp.chart
    style_chart_common(ch6r, False)
    style_axis(ch6r.category_axis, font_size=9.0, grid=False)
    style_axis(ch6r.value_axis, font_size=8.8, num_format='0"%"', grid=True, min_v=66, max_v=73, major_unit=2)
    ch6r.plots[0].gap_width = 50
    for idx, col in enumerate([GRAY, RED, TEAL_MID, TEAL, TEAL, TEAL]):
        pt = ch6r.series[0].points[idx]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = col
    set_series_data_labels(ch6r.series[0], fmt="0.00", font_size=8.6, color=INK, pos=XL_LABEL_POSITION.OUTSIDE_END)

    add_rich_lines(
        s6, Inches(8.35), Inches(4.78), Inches(4.32), Inches(2.15),
        [
            [("1. 零视觉算力跃升（+1.49 pp）：", True, RED), ("仅查训练集 345 类笔数分布先验，单 0.80M 模型即达 67.18%，超越需 11.35M ResNet-18 的 CrossView（66.88%）。", False, INK_BODY)],
            [("2. 0.80M 单模反超旧 3M：", True, TEAL), ("tr50_online_combo + ClassPrior 仅 1 个模型即达 68.67%（超过旧版 3 模型融合 68.22%）。", False, INK_BODY)],
            [("3. 完整体再创新高：", True, INK), ("4M 达 71.29%、8M 达 71.40%（k=5 达 81.03%），较旧版 3M 净涨 +3.18 pp。", False, INK_BODY)],
        ],
        size=9.8, line_spacing=1.24, space_after=6,
    )

    # =========================================================================
    # SLIDE 7: 算法探索（4/4）——Bonus 2 独立盲测与 MultiShift-RiskHead
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(
        s7,
        "03  ALGORITHM EXPLORATION (4/4)  ·  BONUS 2：独立盲测与风险制动",
        "Bonus 2：零重叠盲测（n=10,350）下，三模型旗舰 + RiskHead 压半提前误判",
        7,
        accent=RED,
    )

    # 左侧：k=3 五级防线柱状图（4 轴全部来自 flagship_3m_blind_bonus2.json）
    add_text(s7, Inches(0.60), Inches(1.38), Inches(6.95), Inches(0.28), "A. 独立盲测 k=3（seed=32901，零重叠）：定向最难「提前误判率」（越低越好）", size=10.8, color=RED, bold=True)
    cd7 = CategoryChartData()
    cd7.categories = ["全图平滑\n(Smooth)", "首笔偏滑\n(±8)", "未见强偏滑\n(±12 OOD)", "未见多笔\n(Multi ±8)"]
    cd7.add_series("原 3M + 置信度", [7.57, 12.03, 13.93, 9.83])
    cd7.add_series("原 3M + 等待", [6.09, 9.76, 13.60, 8.92])
    cd7.add_series("新 3M(Combo) + 等待", [6.35, 7.60, 9.94, 7.08])
    cd7.add_series("新 3M + 等待 + RiskHead", [5.52, 6.22, 8.16, 5.89])

    ch7_shp = s7.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.50), Inches(1.70), Inches(7.10), Inches(4.15), cd7
    )
    ch7 = ch7_shp.chart
    style_chart_common(ch7, True, XL_LEGEND_POSITION.TOP, 9.0)
    style_axis(ch7.category_axis, font_size=9.2, grid=False)
    style_axis(ch7.value_axis, font_size=9.0, num_format='0"%"', grid=True, min_v=0, max_v=16, major_unit=4)
    ch7.plots[0].gap_width = 75
    for idx, col in enumerate([RED, RED_SOFT, SAND, TEAL]):
        ch7.series[idx].format.fill.solid()
        ch7.series[idx].format.fill.fore_color.rgb = col
    set_series_data_labels(ch7.series[0], fmt="0.0", font_size=8.2, color=RED, pos=XL_LABEL_POSITION.OUTSIDE_END)
    set_series_data_labels(ch7.series[3], fmt="0.0", font_size=8.5, color=TEAL, pos=XL_LABEL_POSITION.OUTSIDE_END)

    add_text(
        s7, Inches(0.60), Inches(5.96), Inches(6.95), Inches(0.95),
        "核心分解验证（非“推迟后照样猜错”）：k=3 档拦截的提前误判中，79.5% ~ 86.3% 真正反败为胜答对（±8 轴 430/517 = 83.2%，实际准确率 48.78% → 58.55%，净涨 +9.77 pp；k=5 轴提前误判压至 1.96% ~ 2.90%）。",
        size=10.0, color=INK_BODY, line_spacing=1.28,
    )

    # 右上：紧预算 k=2 诚实陷阱 + MultiShift-RiskHead 救场简表
    add_text(s7, Inches(7.82), Inches(1.38), Inches(4.85), Inches(0.28), "B. 紧预算 k=2（≈1.9 笔）：RiskHead 专治早停陷阱", size=10.8, color=INK, bold=True)
    t7_shp = s7.shapes.add_table(5, 4, Inches(7.82), Inches(1.72), Inches(4.85), Inches(2.55))
    t7 = t7_shp.table
    t7.columns[0].width = Inches(1.42)
    t7.columns[1].width = Inches(1.08)
    t7.columns[2].width = Inches(1.12)
    t7.columns[3].width = Inches(1.23)
    for c, h in enumerate(["扰动轴 (k=2)", "原3M等待", "新3M等待", "+RiskHead"]):
        set_cell(t7.cell(0, c), h, size=9.2, bold=True, color=RED, fill=BG_TINT_RED, align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    rows7 = [
        ("全图平滑", "8.68%", "8.18%", "5.40% (−2.8)"),
        ("首笔偏滑 ±8", "17.47%", "13.78%", "7.76% (−6.0)"),
        ("未见强偏滑 ±12", "22.99%", "18.56%", "11.40% (−7.2)"),
        ("未见多笔 ±8", "11.10%", "8.09%", "5.20% (−2.9)"),
    ]
    for r, row in enumerate(rows7, start=1):
        for c, val in enumerate(row):
            col = TEAL if c == 3 else (RED if c == 1 and r in (2, 3) else INK_BODY)
            set_cell(t7.cell(r, c), val, size=9.4, bold=(c in (0, 3)), color=col, fill=BG_SUBTLE if r % 2 == 0 else None, align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    set_table_borders(t7)

    # 右下：机制解释 + 单模型对照
    add_rich_lines(
        s7, Inches(7.82), Inches(4.46), Inches(4.85), Inches(2.45),
        [
            [("为何紧预算 k=2 会暴露陷阱？\n", True, RED), ("仅用干净数据训练的 Wait-MLP 在预算紧绷时会激进首笔停手，导致强偏滑 ±8/±12 提前误判高于置信度（17.5% vs 16.9%；23.0% vs 17.6%）。", False, INK_BODY)],
            [("MultiShift-RiskHead 机制：\n", True, TEAL), ("轻量风险头仅在验证集多扰动样本上学习检测高危偏移，以 u − w·p_risk 推迟抢答，所有停止阈值仍严格冻结在干净验证集；单模型六级防线（16.2% → 7.7%）结论一致。", False, INK_BODY)],
        ],
        size=9.9, line_spacing=1.25, space_after=7,
    )

    # =========================================================================
    # SLIDE 8 (NEW): 算法与系统深化（5/5）——Codex Round 30–49 强基线、反事实与 EOF 条件级联
    # =========================================================================
    s_cx = prs.slides.add_slide(blank)
    add_header(
        s_cx,
        "03  ALGORITHM & SYSTEM AUDIT (5/5)  ·  强基线审计、反事实核验与流式 EOF 级联",
        "流式 EOF 条件级联省 75.8% 重型调用达 73.99%；强对照全面核验真实净增益",
        8,
    )

    # 左：原生矢量折线图——EOF 条件级联成本-准确率曲线（Round 48 end25_48）
    add_text(s_cx, Inches(0.60), Inches(1.38), Inches(6.20), Inches(0.28), "A. 流式 EOF 条件级联：调用 plus 比例 vs 三笔档准确率（2.570 笔）", size=10.8, color=INK, bold=True)
    cd_eof = CategoryChartData()
    cd_eof.categories = ["无EOF\n原25路", "0%调用\nprior重排", "1.65%\n(10%分位)", "4.41%\n(25%甜点)", "9.08%\n(50%分位)", "18.23%\n全落空调plus"]
    cd_eof.add_series("三笔档整体 Top-1 (%)", [72.89, 73.82, 73.92, 73.99, 74.01, 74.01])

    ch_eof_shp = s_cx.shapes.add_chart(
        XL_CHART_TYPE.LINE_MARKERS, Inches(0.50), Inches(1.72), Inches(6.35), Inches(4.10), cd_eof
    )
    ch_eof = ch_eof_shp.chart
    style_chart_common(ch_eof, False)
    style_axis(ch_eof.category_axis, font_size=8.8, grid=False)
    style_axis(ch_eof.value_axis, font_size=9.0, num_format='0.0"%"', grid=True, min_v=72.6, max_v=74.3, major_unit=0.3)
    ser_e = ch_eof.series[0]
    ser_e.format.line.color.rgb = TEAL
    ser_e.format.line.width = Pt(2.4)
    ser_e.marker.size = 6
    ser_e.marker.format.fill.solid()
    ser_e.marker.format.fill.fore_color.rgb = TEAL
    ser_e.marker.format.line.color.rgb = BG_WHITE
    set_series_data_labels(ser_e, fmt="0.00", font_size=8.8, color=TEAL, pos=XL_LABEL_POSITION.ABOVE)
    ser_e.points[0].data_label.position = XL_LABEL_POSITION.BELOW

    add_text(
        s_cx, Inches(0.60), Inches(5.94), Inches(6.20), Inches(0.96),
        "协议严守：主动早停绝不调用终图模型；仅当策略决定“继续看下一笔”却收到流结束事件（EOF，占 18.23%）时触发。仅复用已有 25 路做 prior 重排即涨 +0.93 pp（73.82%）；按分差仅对 4.41% 决策转交 plus（省 75.8% 调用）即达 73.99%（五笔档达 83.18%）。",
        size=9.8, color=INK_BODY, line_spacing=1.26,
    )

    # 右上：强基线、反事实与分轨核心审计表
    add_text(s_cx, Inches(7.05), Inches(1.38), Inches(5.63), Inches(0.28), "B. 强基线、反事实与外部预训练独立对照（Round 30–49）", size=10.8, color=INK, bold=True)
    tcx_shp = s_cx.shapes.add_table(6, 3, Inches(7.05), Inches(1.72), Inches(5.63), Inches(3.25))
    tcx = tcx_shp.table
    tcx.columns[0].width = Inches(1.68)
    tcx.columns[1].width = Inches(1.65)
    tcx.columns[2].width = Inches(2.30)
    for c, h in enumerate(["审计方向 / 轨道", "核心实测结果", "科学验证结论"]):
        set_cell(tcx.cell(0, c), h, size=9.2, bold=True, color=TEAL, fill=BG_TINT_TEAL)
    rows_cx = [
        ("Mori 线性强基线\n(Round 40, 纯课程)", "分差 63.15% →\n加笔数 66.44% / 66.53%", "等待网相对强基线净优为 +0.80 pp（防弱基线虚高）"),
        ("同节奏风险审计\n(Round 40/42, 纯课程)", "逐笔匹配交卷人数后\n提前错再降 −2.56~−2.96", "风险项在同笔配额下真正在选图，而非整体拖慢"),
        ("位移重排控制\n(Round 45, 第四批)", "同位移集改为方向聚集\n图像+3.81 / 坐标+0.79", "独立反向印证 drift32 低频平滑与高频尖刺正交"),
        ("纯课程终图专用\n(Round 30, 已知画完)", "84.46% (87,421张)\n双视图JS九版全对+5.26", "零外部预训练终图上限；与在线早停严格分开"),
        ("含 ImageNet 预训练\n(Round 41/47 另列)", "25路在线 72.89%\n终图 plus 85.30%", "零外部草图数据；多步折外续看纯改时刻 +0.21 pp"),
    ]
    for r, row in enumerate(rows_cx, start=1):
        for c, val in enumerate(row):
            set_cell(tcx.cell(r, c), val, size=9.1, bold=(c == 0), color=RED if (r == 5 and c == 0) else INK_BODY, fill=BG_SUBTLE if r % 2 == 0 else None)
    set_table_borders(tcx)

    add_rect(s_cx, Inches(7.05), Inches(5.12), Inches(5.63), Inches(1.75), fill=BG_SUBTLE, line=LINE_MED, line_pt=1.0, radius=0.05)
    add_rich_lines(
        s_cx, Inches(7.18), Inches(5.20), Inches(5.38), Inches(1.60),
        [
            [("因果零泄漏与多批次防复用纪律：\n", True, TEAL), ("全线通过截断未来笔画 + 改标签 + 换 ID 的因果校验（最大偏差 ≤3e-8）；压力测试横跨 4 批严格互不重叠原画池（每批 n=10,350）。", False, INK_BODY)],
            [("探索性口径透明：", True, RED), ("除独立盲测外，多次在既有 103.5k 测试集追问的新机制均标为探索性证据，不以测试最优倒推选型。", False, INK_BODY)],
        ],
        size=9.5, line_spacing=1.24, space_after=6,
    )

    # =========================================================================
    # SLIDE 9: 实验设置消融（1/2）——结构、分辨率与轮数消融
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(
        s8,
        "04  EXPERIMENTAL SETTINGS & ABLATIONS (1/2)  ·  结构、分辨率与轮数消融",
        "形状主导识别（−52.1 pp）；128px 助深视觉涨点却令浅 CNN 掉点",
        9,
    )

    add_text(s8, Inches(0.65), Inches(1.40), Inches(5.95), Inches(0.30), "A. 笔画级结构消融（SketchXAI Tiny, 20 轮 · 测试 103,500 张）", size=11.2, color=INK, bold=True)
    cd8a = CategoryChartData()
    cd8a.categories = ["仅全图\n基准", "去笔内形状\n(BiLSTM)", "去起点位置\n(Linear)", "去笔序嵌入\n(Embed)", "改混合前缀\n训练"]
    cd8a.add_series("完整图 Top-1 (%)", [74.26, 22.14, 66.75, 73.79, 75.59])
    cd8a.add_series("最多三笔 Top-1 (%)", [50.22, 10.68, 45.81, 49.95, 60.20])

    ch8a_shp = s8.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.55), Inches(1.74), Inches(6.05), Inches(4.15), cd8a
    )
    ch8a = ch8a_shp.chart
    style_chart_common(ch8a, True, XL_LEGEND_POSITION.TOP, 9.5)
    style_axis(ch8a.category_axis, font_size=9.2, grid=False)
    style_axis(ch8a.value_axis, font_size=9.2, num_format='0"%"', grid=True, min_v=0, max_v=90, major_unit=15)
    ch8a.series[0].format.fill.solid()
    ch8a.series[0].format.fill.fore_color.rgb = TEAL
    ch8a.series[1].format.fill.solid()
    ch8a.series[1].format.fill.fore_color.rgb = SAND
    set_series_data_labels(ch8a.series[0], fmt="0.0", font_size=8.5, color=TEAL, pos=XL_LABEL_POSITION.OUTSIDE_END)
    set_series_data_labels(ch8a.series[1], fmt="0.0", font_size=8.5, color=INK_BODY, pos=XL_LABEL_POSITION.OUTSIDE_END)

    add_text(
        s8, Inches(0.65), Inches(5.98), Inches(5.85), Inches(0.92),
        "结论：信息贡献排序为 笔内形状 (−52.1 pp) ≫ 起点位置 (−7.5 pp) ≫ 笔序 (−0.5 pp)；不改架构仅改用混合前缀训练，三笔准确率直接跃升 +10.0 pp（50.2% → 60.2%）。",
        size=10.3, color=INK_BODY, line_spacing=1.28,
    )

    add_text(s8, Inches(6.95), Inches(1.40), Inches(5.75), Inches(0.30), "B. 输入分辨率消融（17→50 轮切 128px 相对 16 轮原尺寸变化）", size=11.2, color=INK, bold=True)
    cd8b = CategoryChartData()
    cd8b.categories = [
        "8-Layer CNN\n(32→128 反例)",
        "ResNet-18\n(64→128)",
        "DenseNet-BC\n(64→128)",
        "ConvNeXt\n(64→128)",
        "ViT 6-Layer\n(64→128)",
    ]
    cd8b.add_series("完整图净变化 (pp)", [-6.23, 0.90, 1.20, 2.30, 2.87])

    ch8b_shp = s8.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Inches(6.85), Inches(1.74), Inches(5.85), Inches(3.75), cd8b
    )
    ch8b = ch8b_shp.chart
    style_chart_common(ch8b, False)
    style_axis(ch8b.category_axis, font_size=9.3, grid=False)
    ch8b.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    style_axis(ch8b.value_axis, font_size=9.3, num_format='+0;-0;0', grid=True, min_v=-8, max_v=4, major_unit=2)
    ch8b.plots[0].gap_width = 60
    for idx, val in enumerate([-6.23, 0.90, 1.20, 2.30, 2.87]):
        pt = ch8b.series[0].points[idx]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = RED if val < 0 else TEAL
    disable_invert_if_negative(ch8b.series[0])
    set_series_data_labels(ch8b.series[0], fmt='+0.00;-0.00', font_size=9.2, color=INK, pos=XL_LABEL_POSITION.OUTSIDE_END)

    add_rich_lines(
        s8, Inches(6.95), Inches(5.55), Inches(5.72), Inches(1.40),
        [
            [("轮数消融：", True, INK), ("同尺度 16→50 轮几乎饱和（8-Layer CNN 32px: 74.64% → 74.58%），证实涨点主因在 128px 轮廓而非多训轮数。", False, INK_BODY)],
            [("适应差异与反例：", True, RED), ("CNN 切 128px 第 17 轮先跌（ConvNeXt −15.6 pp）至 32 轮翻正，ViT 插值位置编码当轮即涨 +1.64 pp；8-Layer CNN 感受野失配反跌 −6.23 pp。", False, INK_BODY)],
        ],
        size=10.0, line_spacing=1.24, space_after=5,
    )

    # =========================================================================
    # SLIDE 10: 实验设置消融（2/2）——静态扩容倍数、平滑幅值无免费午餐与在线生成
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(
        s9,
        "04  EXPERIMENTAL SETTINGS & ABLATIONS (2/2)  ·  静态扩容 vs 在线生成与幅值消融",
        "紧预算静态 3× 登顶、长预算在线反超；增大平滑幅值无法代替局部偏滑",
        10,
    )

    # 左：平滑幅值无免费午餐柱状图（24ep Coord Transformer，100% 冻结 JSON）
    add_text(s9, Inches(0.60), Inches(1.40), Inches(6.95), Inches(0.28), "A. 平滑幅值扫描 vs 双机制 Combo（24 轮从零 Coord Trans.，最难三笔 Top-1）", size=10.8, color=INK, bold=True)
    cd9 = CategoryChartData()
    cd9.categories = ["无平滑\n(Base)", "平滑\namp=2.5", "平滑\namp=4.5", "平滑\namp=7.5", "双机制\nCombo"]
    cd9.add_series("全图平滑手抖 (8选最难)", [53.10, 53.01, 53.57, 53.78, 53.49])
    cd9.add_series("首笔局部偏滑 ±8 (8选最难)", [41.91, 42.10, 42.28, 43.06, 49.42])

    ch9_shp = s9.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.50), Inches(1.74), Inches(7.10), Inches(4.25), cd9
    )
    ch9 = ch9_shp.chart
    style_chart_common(ch9, True, XL_LEGEND_POSITION.TOP, 9.5)
    style_axis(ch9.category_axis, font_size=9.5, grid=False)
    style_axis(ch9.value_axis, font_size=9.2, num_format='0"%"', grid=True, min_v=36, max_v=58, major_unit=4)
    ch9.plots[0].gap_width = 75
    ch9.series[0].format.fill.solid()
    ch9.series[0].format.fill.fore_color.rgb = TEAL
    ch9.series[1].format.fill.solid()
    ch9.series[1].format.fill.fore_color.rgb = RED
    set_series_data_labels(ch9.series[0], fmt="0.0", font_size=8.6, color=TEAL, pos=XL_LABEL_POSITION.OUTSIDE_END)
    set_series_data_labels(ch9.series[1], fmt="0.0", font_size=8.8, color=RED, pos=XL_LABEL_POSITION.OUTSIDE_END)

    add_text(
        s9, Inches(0.60), Inches(6.05), Inches(7.00), Inches(0.88),
        "无免费午餐实证：即使把全图平滑幅值推高至 amp=7.5，首笔局部偏滑仍滞留在 43.06%（仅 +1.15 pp）；一旦加入局部偏滑双机制（Combo），立即跃升至 49.42%（50 轮 50.29%），证实两类增强正交互补。",
        size=10.1, color=INK_BODY, line_spacing=1.26,
    )

    # 右上：离线静态倍数 vs 零存储在线生成简表
    add_text(s9, Inches(7.85), Inches(1.40), Inches(4.85), Inches(0.28), "B. 离线静态扩容 vs 零存储在线生成（103.5k 完整图）", size=10.8, color=INK, bold=True)
    t9_shp = s9.shapes.add_table(7, 4, Inches(7.85), Inches(1.74), Inches(4.83), Inches(3.05))
    t9 = t9_shp.table
    t9.columns[0].width = Inches(1.55)
    t9.columns[1].width = Inches(1.05)
    t9.columns[2].width = Inches(1.05)
    t9.columns[3].width = Inches(1.18)
    for c, h in enumerate(["数据生成方式", "24轮从零", "50轮完整", "偏滑±8(50轮)"]):
        set_cell(t9.cell(0, c), h, size=9.2, bold=True, color=TEAL, fill=BG_TINT_TEAL, align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    rows9 = [
        ("1× 原数据 (Base)", "79.94%", "80.59%", "40.19%"),
        ("离线静态 2× 平滑", "79.98%", "—", "—"),
        ("离线静态 3× 平滑", "80.11%", "80.72%", "41.40%"),
        ("离线静态 5× 平滑", "80.06%", "—", "—"),
        ("在线动态平滑 (0存储)", "79.90%", "—", "—"),
        ("在线双机制 Combo", "79.99%", "80.73%", "50.29%"),
    ]
    for r, row in enumerate(rows9, start=1):
        for c, val in enumerate(row):
            hi = (r == 3 and c == 1) or (r == 6 and c in (2, 3))
            set_cell(t9.cell(r, c), val, size=9.5, bold=(c == 0 or hi), color=RED if hi else INK_BODY, fill=BG_TINT_TEAL if r == 6 else (BG_SUBTLE if r % 2 == 0 else None), align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    set_table_borders(t9)

    add_rich_lines(
        s9, Inches(7.85), Inches(4.92), Inches(4.83), Inches(2.00),
        [
            [("预算交叉规律：", True, TEAL), ("24 轮短预算下固定 3× 副本更易收敛（80.11% 峰值）；放宽至 50 轮完整余弦后，零磁盘开销的在线 Combo 反超至 80.73% 且多赚 +8.89 pp 抗偏滑红利。", False, INK_BODY)],
            [("在线增强与校准：", True, INK), ("全程保拐角（余弦 >0.90 才抽点 7.3%）、不翻转、不乱笔序；温度缩放 T=1.087 将 ECE 从 3.76% 降至 2.14%。", False, INK_BODY)],
        ],
        size=9.8, line_spacing=1.25, space_after=7,
    )

    # =========================================================================
    # SLIDE 11: 研究发现、通用 ML 启示与双线十大诚实反例（Findings · 20%）
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(
        s10,
        "05  KEY FINDINGS, ML TAKEAWAYS & HONEST BOUNDARIES  ·  双线联合研究发现与反例",
        "从 345 类草图双线研究中提炼的物理规律、系统洞察与十大诚实反例",
        11,
    )

    add_rect(s10, Inches(0.65), Inches(1.45), Inches(5.80), Inches(0.40), fill=BG_TINT_TEAL)
    add_text(s10, Inches(0.80), Inches(1.51), Inches(5.50), Inches(0.28), "A. 具体问题发现（Quick, Draw! 早期笔画与扰动物理）", size=12.0, color=TEAL, bold=True)

    left_f = [
        ("1. 结构贡献主次分明，早期类别高度分化",
         "笔内形状 (−52.1 pp) ≫ 起点位置 (−7.5 pp) ≫ 笔序 (−0.5 pp)；ear 首笔即可达 75.3%，而 basketball 3 笔时 127/300 混作 baseball，证明统一固定笔数浪费严重。"),
        ("2. 两类轨迹扰动正交，且存在跨模态脆弱性不对称",
         "等幅 L∞≤8 下，序列切线抗低频全图平滑（−1.0 pp）但惧高频偏滑（−20.6 pp）；像素 CNN 面对全图平滑的跌幅超序列 2×。双机制预处理使 4/4 异构架构同步受益。"),
        ("3. 训练分布与先验对齐极具性价比",
         "混合前缀使三笔直涨 +10.0 pp；仅凭训练集 345 类笔数分布先验（零视觉计算）就让 0.80M 单模型早停跳至 68.67%，超越旧版 3 模型融合。"),
    ]
    for i, (h, desc) in enumerate(left_f):
        yy = Inches(2.02 + i * 1.62)
        if i > 0:
            add_line(s10, Inches(0.65), yy - Inches(0.10), Inches(6.45), yy - Inches(0.10), color=LINE_LIGHT, width_pt=0.7)
        add_text(s10, Inches(0.65), yy, Inches(5.80), Inches(0.30), h, size=12.2, color=INK, bold=True)
        add_text(s10, Inches(0.65), yy + Inches(0.32), Inches(5.80), Inches(1.16), desc, size=10.5, color=INK_BODY, line_spacing=1.30)

    add_line(s10, Inches(6.66), Inches(1.45), Inches(6.66), Inches(6.85), color=LINE_LIGHT, width_pt=1.0)

    add_rect(s10, Inches(6.88), Inches(1.45), Inches(5.80), Inches(0.40), fill=BG_TINT_RED)
    add_text(s10, Inches(7.03), Inches(1.51), Inches(5.50), Inches(0.28), "B. 通用 ML 启示与诚实失效边界（Where It Fails）", size=12.0, color=RED, bold=True)

    right_f = [
        ("4. 「预测」与「决策」解耦 + 条件级联极具系统效率",
         "单步/多步净收益 + 类别先验 + RiskHead 在盲测压半提前误判（83.2% 真救回）；流式 EOF 仅以 4.4% 重型调用拿下 73.99%（省 75.8% 调用）。同节奏审计证实风险项真正在挑图（−2.8 pp）。"),
        ("5. 反例一：无监督 TTA 反伤 & 图像连续一致的“假稳定”",
         "平滑 TTA 塞入干净等待网面对 ±8 偏滑反增提前误判 +1.5~+2.6 pp；±12 下图像连续两笔一致仍有 54.9% 持续猜错（升权反跌 −1.01 pp）。39 路逐笔更准但交卷反跌，源于 EOF 落空错配。"),
        ("6. 反例二：弱基线错觉、负实验淘汰与严格口径边界",
         "Mori 线性强基线将等待优势由 3.92→0.80 pp；ModDrop、6 种终图前二重排、只学可挽回提前错 (rescue) 与 8-Layer CNN 128px (−6.23 pp) 均被证伪淘汰。纯课程与预训练、笔画成本与算力须严格分报。"),
    ]
    for i, (h, desc) in enumerate(right_f):
        yy = Inches(2.02 + i * 1.62)
        if i > 0:
            add_line(s10, Inches(6.88), yy - Inches(0.10), Inches(12.68), yy - Inches(0.10), color=LINE_LIGHT, width_pt=0.7)
        add_text(s10, Inches(6.88), yy, Inches(5.80), Inches(0.30), h, size=12.2, color=INK, bold=True)
        add_text(s10, Inches(6.88), yy + Inches(0.32), Inches(5.80), Inches(1.16), desc, size=10.5, color=INK_BODY, line_spacing=1.30)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved editable {len(prs.slides)}-slide vector PPTX to {OUT_PPTX} ({OUT_PPTX.stat().st_size} bytes, {len(prs.slides)} slides)")
    try:
        prs.save(str(OUT_PPTX_PRIMARY))
        print(f"Also updated primary {OUT_PPTX_PRIMARY}")
    except PermissionError:
        print(f"Note: {OUT_PPTX_PRIMARY.name} is open/locked; kept updated version in {OUT_PPTX.name}")


if __name__ == "__main__":
    build()
