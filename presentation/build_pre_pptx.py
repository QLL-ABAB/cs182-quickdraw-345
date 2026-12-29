"""Generate a clean, editable, vector-only PowerPoint presentation for CS182 Quick, Draw! (345 classes).

Design principles:
- Minimal academic seminar style (white paper canvas, restrained slate-teal + brick-red palette).
- 100% native PowerPoint editable shapes, native editable XML vector charts, native tables, and Freeform vector paths.
- Zero raster/PNG images, zero gradients, zero AI-template clutter.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

# Paths
WORKSPACE = Path(__file__).resolve().parents[1] / "course345"
OUT_PPTX = Path(__file__).resolve().parent / "CS182-QuickDraw-345-Pre.pptx"

# Restrained academic palette (no neon / no gradients)
BG_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BG_SUBTLE = RGBColor(0xF6, 0xF7, 0xF8)
BG_TINT_TEAL = RGBColor(0xEC, 0xF3, 0xF5)
BG_TINT_RED = RGBColor(0xFA, 0xEF, 0xED)

INK = RGBColor(0x1B, 0x1E, 0x22)
INK_BODY = RGBColor(0x3A, 0x3F, 0x45)
INK_MUTED = RGBColor(0x73, 0x7A, 0x82)
LINE_LIGHT = RGBColor(0xDC, 0xE1, 0xE6)
LINE_MED = RGBColor(0xB8, 0xC0, 0xC8)

TEAL = RGBColor(0x1C, 0x4E, 0x5A)       # primary method / best
TEAL_MID = RGBColor(0x5A, 0x8A, 0x98)   # secondary model
RED = RGBColor(0xB5, 0x48, 0x38)        # bonus / key alert / counterexample
SAND = RGBColor(0xB8, 0x95, 0x62)       # warm neutral contrast
GRAY = RGBColor(0x9A, 0xA2, 0xAA)       # baseline

FONT_ZH = "Microsoft YaHei"
FONT_NUM = "Segoe UI"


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
    slide,
    x,
    y,
    w,
    h,
    text,
    size=13,
    color=INK_BODY,
    bold=False,
    align=PP_ALIGN.LEFT,
    font=FONT_ZH,
    valign=MSO_ANCHOR.TOP,
    line_spacing=1.25,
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


def add_rich_lines(slide, x, y, w, h, items, size=12.5, line_spacing=1.28, space_after=6):
    """items: list of list of (text, bold, color)."""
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


def add_header(slide, kicker, title, page_num, total_pages=9, accent=TEAL):
    set_slide_bg(slide, BG_WHITE)
    # Minimal top accent marker
    add_rect(slide, Inches(0.65), Inches(0.40), Inches(0.32), Inches(0.045), fill=accent)
    add_text(slide, Inches(1.06), Inches(0.30), Inches(10.5), Inches(0.28), kicker, size=10.5, color=accent, bold=True)
    add_text(slide, Inches(0.65), Inches(0.60), Inches(12.0), Inches(0.55), title, size=22.5, color=INK, bold=True)
    add_line(slide, Inches(0.65), Inches(1.22), Inches(12.68), Inches(1.22), color=LINE_LIGHT, width_pt=0.9)
    # Subtle footer
    add_line(slide, Inches(0.65), Inches(7.05), Inches(12.68), Inches(7.05), color=LINE_LIGHT, width_pt=0.6)
    add_text(
        slide,
        Inches(0.65),
        Inches(7.10),
        Inches(8.0),
        Inches(0.28),
        "CS182 Fall 2026  ·  Quick, Draw! Recognition from Early Strokes (345 Classes)",
        size=9.5,
        color=INK_MUTED,
    )
    add_text(
        slide,
        Inches(11.4),
        Inches(7.10),
        Inches(1.28),
        Inches(0.28),
        f"{page_num} / {total_pages}",
        size=9.5,
        color=INK_MUTED,
        align=PP_ALIGN.RIGHT,
        font=FONT_NUM,
    )


def style_chart_common(chart, show_legend=True, legend_pos=XL_LEGEND_POSITION.TOP, font_size=10):
    chart.has_title = False
    chart.has_legend = show_legend
    if show_legend:
        chart.legend.position = legend_pos
        chart.legend.include_in_layout = False
        chart.legend.font.name = FONT_ZH
        chart.legend.font.size = Pt(font_size)
        chart.legend.font.color.rgb = INK_BODY


def style_axis(axis, font_size=10, num_format=None, grid=False, min_v=None, max_v=None, major_unit=None):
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


def set_series_data_labels(series, fmt="0.0", font_size=9, color=INK, pos=None):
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
    # OOXML CT_BarSer sequence: idx, order, tx, spPr, invertIfNegative, pictureOptions, dPt...
    anchor = ser_el.find(qn("c:spPr"))
    if anchor is None:
        anchor = ser_el.find(qn("c:tx"))
    if anchor is None:
        anchor = ser_el.find(qn("c:order"))
    if anchor is not None:
        anchor.addnext(inv)
    else:
        ser_el.append(inv)
    # Also set invertIfNegative=0 on each dPt (before spPr)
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


def set_cell(cell, text, size=10.5, bold=False, color=INK_BODY, fill=None, align=PP_ALIGN.LEFT):
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.08)
    cell.margin_right = Inches(0.08)
    cell.margin_top = Inches(0.04)
    cell.margin_bottom = Inches(0.04)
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
                    nf = OxmlElement("a:noFill")
                    ln.append(nf)
                tcPr.append(ln)


def add_freeform_polyline(slide, pts_in, color, width_pt=2.2, dashed=False):
    """Draw a clean vector polyline using PowerPoint native FreeformBuilder."""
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
    """Load real frozen accuracy-by-budget curves from course345 outputs."""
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

    tr_map = load_json_curve("outputs/l40s_128_long/transformer/results.json")
    fuse_map = load_json_curve("outputs/fuse29_full/trv/results.json")
    return (
        labels,
        [csv_map["geo"][k] for k in ks],
        [csv_map["gray"][k] for k in ks],
        [tr_map[k] for k in ks],
        [fuse_map[k] for k in ks],
    )


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: 极简学术封面（干净留白、无 AI 花哨装饰）
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, BG_WHITE)
    # 左侧克制竖线
    add_rect(s1, Inches(0.85), Inches(1.45), Inches(0.08), Inches(4.55), fill=TEAL)

    add_text(
        s1, Inches(1.25), Inches(1.45), Inches(10.5), Inches(0.36),
        "SHANGHAITECH  ·  CS182 INTRODUCTION TO MACHINE LEARNING  ·  FALL 2026",
        size=11.5, color=TEAL, bold=True, font=FONT_NUM,
    )
    add_text(
        s1, Inches(1.25), Inches(2.05), Inches(11.2), Inches(1.25),
        "Quick, Draw! Recognition from Early Strokes",
        size=36, color=INK, bold=True, font=FONT_NUM, line_spacing=1.12,
    )
    add_text(
        s1, Inches(1.25), Inches(3.05), Inches(10.8), Inches(0.65),
        "345 类草图逐笔识别、跨视角解耦早停与等幅扰动研究",
        size=22, color=INK_BODY, bold=False,
    )
    add_line(s1, Inches(1.25), Inches(3.98), Inches(7.5), Inches(3.98), color=LINE_LIGHT, width_pt=1.0)

    # 极简 5 步 Pre 路线（与评分标准对应）
    outline_items = [
        ("01  总模型性能", "103,500 张冻结测试成果"),
        ("02  方法框架", "答什么与何时答解耦"),
        ("03  算法探索", "13 主干 + Bonus 1 & 2"),
        ("04  实验消融", "结构 / 分辨率 / 轮数 / 增强"),
        ("05  研究发现", "问题规律与 ML 启示"),
    ]
    for i, (h, sub) in enumerate(outline_items):
        cx = Inches(1.25 + i * 2.26)
        add_text(s1, cx, Inches(4.25), Inches(2.15), Inches(0.32), h, size=12, color=TEAL if i != 2 else RED, bold=True)
        add_text(s1, cx, Inches(4.56), Inches(2.15), Inches(0.42), sub, size=10.5, color=INK_MUTED)

    add_text(
        s1, Inches(1.25), Inches(5.72), Inches(10.5), Inches(0.38),
        "Problem #1  |  Dataset: Official 345 Classes (690,000 Sketches)  |  Group Members: [请填写组员姓名]",
        size=11.5, color=INK_MUTED,
    )

    # =========================================================================
    # SLIDE 2: 总模型性能与核心成果（Performance · 15%）
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(
        s2,
        "01  MODEL PERFORMANCE  ·  总模型性能与核心成果",
        "完整图 Top-1 达 82.14%，平均 2.56 笔自适应早停达 68.22%",
        2,
    )

    # 左侧：原生可编辑矢量折线图（Accuracy vs. Stroke Budget）
    labels, geo_c, gray_c, tr_c, fuse_c = load_curve_data()
    cd = CategoryChartData()
    cd.categories = labels
    cd.add_series("3-Model Fusion (4:4:2)", fuse_c)
    cd.add_series("Coord Transformer (50 ep)", tr_c)
    cd.add_series("8-Layer CNN Gray (16 ep)", gray_c)
    cd.add_series("52D Geometry + LR", geo_c)

    chart_shape = s2.shapes.add_chart(
        XL_CHART_TYPE.LINE_MARKERS, Inches(0.60), Inches(1.42), Inches(8.15), Inches(5.32), cd
    )
    chart = chart_shape.chart
    style_chart_common(chart, True, XL_LEGEND_POSITION.TOP, 10)
    style_axis(chart.category_axis, font_size=10, grid=False)
    style_axis(chart.value_axis, font_size=10, num_format='0"%"', grid=True, min_v=0, max_v=90, major_unit=15)
    chart.category_axis.has_title = True
    chart.category_axis.axis_title.text_frame.text = "Fixed Stroke Budget k (Short sketches stop at final stroke)"
    chart.category_axis.axis_title.text_frame.paragraphs[0].font.size = Pt(10)
    chart.category_axis.axis_title.text_frame.paragraphs[0].font.color.rgb = INK_MUTED
    chart.category_axis.axis_title.text_frame.paragraphs[0].font.name = FONT_NUM

    line_styles = [
        (TEAL, 2.5),
        (TEAL_MID, 2.0),
        (SAND, 1.8),
        (GRAY, 1.6),
    ]
    for idx, (col, wpt) in enumerate(line_styles):
        ser = chart.series[idx]
        ser.format.line.color.rgb = col
        ser.format.line.width = Pt(wpt)
        ser.marker.size = 5
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = col
        ser.marker.format.line.color.rgb = BG_WHITE

    # 在折线下方干净留白区标注 k=3 自适应早停突破点（不遮挡任何曲线）
    add_rect(s2, Inches(3.85), Inches(5.08), Inches(4.45), Inches(0.76), fill=BG_TINT_RED, line=RED, line_pt=1.2, radius=0.08)
    add_text(
        s2, Inches(3.98), Inches(5.15), Inches(4.20), Inches(0.62),
        "k = 3 参照（实均仅 2.56 笔，节省 48% 笔画）\n固定三笔 65.10%  →  Bonus 1 自适应早停 68.22%",
        size=10.5, color=RED, bold=True, line_spacing=1.28,
    )

    # 右侧：4 条极简数字指标（细横线排版，非花哨卡片）
    kpis = [
        ("完整图最高 Top-1", "82.14%", "Top-5 达 96.71%；三模型全概率融合（Coord Trans. + ResNet-18 + ViT，4∶4∶2）", TEAL),
        ("Bonus 1 自适应早停", "68.22%", "平均仅看 2.559 笔，较同成本固定三笔（65.10%）净涨 +3.12 pp（3 种子均值）", RED),
        ("Bonus 2 定向提前误判率", "15.8% → 7.9%", "首笔 ±8 等幅定向微扰下，双视角等待 + 局部扰动增强将过早误判腰斩", RED),
        ("全量冻结评测规模", "103,500 张", "345 类官方数据（每类 300 张测试，511,602 前缀），全程零外部预训练权重", INK),
    ]
    for i, (lbl, num, desc, col) in enumerate(kpis):
        yy = Inches(1.48 + i * 1.34)
        if i > 0:
            add_line(s2, Inches(9.05), yy - Inches(0.10), Inches(12.65), yy - Inches(0.10), color=LINE_LIGHT, width_pt=0.8)
        add_text(s2, Inches(9.05), yy, Inches(3.6), Inches(0.24), lbl, size=10.5, color=INK_MUTED, bold=True)
        add_text(s2, Inches(9.05), yy + Inches(0.22), Inches(3.6), Inches(0.50), num, size=28, color=col, bold=True, font=FONT_NUM)
        add_text(s2, Inches(9.05), yy + Inches(0.72), Inches(3.6), Inches(0.48), desc, size=10, color=INK_BODY, line_spacing=1.22)

    # =========================================================================
    # SLIDE 3: 方法解释——解耦架构与防泄漏训练（Method · 35%）
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(
        s3,
        "02  METHOD EXPLANATION  ·  核心方法与架构设计",
        "将「答什么（分类）」与「何时答（停时）」彻底解耦，避免盲目早停",
        3,
    )

    # 上半部分：100% 原生 PowerPoint 矢量框图与连接线
    # Input box
    add_rect(s3, Inches(0.65), Inches(2.25), Inches(2.15), Inches(1.55), fill=BG_SUBTLE, line=LINE_MED, line_pt=1.3, radius=0.06)
    add_text(s3, Inches(0.78), Inches(2.38), Inches(1.90), Inches(0.32), "在线输入 S(1:t)", size=12.5, color=INK, bold=True)
    add_text(
        s3, Inches(0.78), Inches(2.74), Inches(1.90), Inches(0.95),
        "仅取前 t 笔可见点\n按当前外框重算缩放\n绝不访问未来笔画与 T",
        size=10.5, color=INK_BODY, line_spacing=1.3,
    )

    # Branch connectors from Input
    add_line(s3, Inches(2.80), Inches(2.75), Inches(3.55), Inches(2.15), color=TEAL, width_pt=1.6, arrow_end=True)
    add_line(s3, Inches(2.80), Inches(3.30), Inches(3.55), Inches(3.85), color=TEAL_MID, width_pt=1.6, arrow_end=True)

    # Branch A: Coord Transformer
    add_rect(s3, Inches(3.60), Inches(1.55), Inches(3.20), Inches(1.22), fill=BG_TINT_TEAL, line=TEAL, line_pt=1.5, radius=0.06)
    add_text(s3, Inches(3.75), Inches(1.66), Inches(2.90), Inches(0.30), "视角 1 · 轨迹序列分支", size=11, color=TEAL, bold=True)
    add_text(
        s3, Inches(3.75), Inches(1.96), Inches(2.90), Inches(0.74),
        "每点 12 维局部几何/起落/笔序特征\nCoord Transformer (4层4头, 0.80M)",
        size=10.5, color=INK_BODY, line_spacing=1.28,
    )

    # Branch B: Vision ResNet18 + ViT
    add_rect(s3, Inches(3.60), Inches(3.25), Inches(3.20), Inches(1.22), fill=BG_TINT_TEAL, line=TEAL_MID, line_pt=1.5, radius=0.06)
    add_text(s3, Inches(3.75), Inches(3.36), Inches(2.90), Inches(0.30), "视角 2 · 128×128 光栅图像分支", size=11, color=TEAL_MID, bold=True)
    add_text(
        s3, Inches(3.75), Inches(3.66), Inches(2.90), Inches(0.74),
        "仅重绘前 t 笔双通道轮廓图\nResNet-18 (去初池化) + ViT (6层)",
        size=10.5, color=INK_BODY, line_spacing=1.28,
    )

    # Merge to Classification ("What")
    add_line(s3, Inches(6.80), Inches(2.15), Inches(7.55), Inches(2.15), color=TEAL, width_pt=1.6, arrow_end=True)
    add_line(s3, Inches(6.80), Inches(3.65), Inches(7.55), Inches(2.35), color=TEAL_MID, width_pt=1.4, arrow_end=True)

    add_rect(s3, Inches(7.60), Inches(1.55), Inches(2.25), Inches(1.22), fill=TEAL, line=TEAL, line_pt=1.2, radius=0.06)
    add_text(s3, Inches(7.72), Inches(1.68), Inches(2.00), Inches(0.30), "答什么 · 类别输出", size=11.5, color=BG_WHITE, bold=True)
    add_text(
        s3, Inches(7.72), Inches(2.00), Inches(2.00), Inches(0.70),
        "4∶4∶2 全概率加权融合\n(或单模型固定输出)",
        size=10.5, color=RGBColor(0xE8, 0xF2, 0xF4), line_spacing=1.28,
    )

    # Separate Decoupled Stopping ("When" - Bonus 1)
    add_line(s3, Inches(6.80), Inches(2.45), Inches(7.55), Inches(3.70), color=RED, width_pt=1.4, dashed=True, arrow_end=True)
    add_line(s3, Inches(6.80), Inches(3.95), Inches(7.55), Inches(3.95), color=RED, width_pt=1.6, dashed=True, arrow_end=True)

    add_rect(s3, Inches(7.60), Inches(3.25), Inches(2.25), Inches(1.22), fill=BG_TINT_RED, line=RED, line_pt=1.6, radius=0.06)
    add_text(s3, Inches(7.72), Inches(3.36), Inches(2.00), Inches(0.30), "何时答 · Bonus 1", size=11.5, color=RED, bold=True)
    add_text(
        s3, Inches(7.72), Inches(3.68), Inches(2.00), Inches(0.74),
        "2-Layer Wait-MLP\n读双视角分数+一致性\n估 P(纠正) − P(变错)",
        size=10.2, color=INK_BODY, line_spacing=1.22,
    )

    # Final decision output
    add_line(s3, Inches(9.85), Inches(2.15), Inches(10.55), Inches(2.75), color=TEAL, width_pt=1.6, arrow_end=True)
    add_line(s3, Inches(9.85), Inches(3.85), Inches(10.55), Inches(3.25), color=RED, width_pt=1.6, arrow_end=True)

    add_rect(s3, Inches(10.60), Inches(2.35), Inches(2.08), Inches(1.32), fill=BG_WHITE, line=INK, line_pt=1.5, radius=0.06)
    add_text(s3, Inches(10.72), Inches(2.48), Inches(1.85), Inches(0.32), "在线决策输出", size=12, color=INK, bold=True)
    add_text(
        s3, Inches(10.72), Inches(2.84), Inches(1.85), Inches(0.78),
        "紧迫度 ≥ θ 或到末笔：\n立即输出类别与笔数 τ\n否则继续观察第 t+1 笔",
        size=10.2, color=INK_BODY, line_spacing=1.25,
    )

    # 下半部分：3 条核心实现支柱（顶细线，不画花框）
    pillars = [
        (
            "1. 在线前缀防泄漏",
            "每到第 t 笔仅用已画点重算包围盒缩放；每点 12 维特征分离“落笔画线”与“抬笔跳跃”位移，补零位全程布尔掩码屏蔽。",
            TEAL,
        ),
        (
            "2. 混合前缀训练 + 在线增强",
            "每轮每图按 40% 完整图 + 60% 均匀随机前缀采样，同以原画类别监督；坐标分支另加旋转、缩放斜切、保拐角抽点与局部扰动。",
            TEAL_MID,
        ),
        (
            "3. 单步净收益目标（可解释）",
            "仅在非末笔位置构造标签 r_t ∈ {−1, 0, +1}（下笔对错减当前对错）；Wait-MLP 输出三类概率，结构极简透明且易于按成本二分校准阈值。",
            RED,
        ),
    ]
    for i, (h, body, col) in enumerate(pillars):
        px = Inches(0.65 + i * 4.10)
        add_line(s3, px, Inches(4.92), px + Inches(3.80), Inches(4.92), color=col, width_pt=2.0)
        add_text(s3, px, Inches(5.05), Inches(3.80), Inches(0.34), h, size=13, color=INK, bold=True)
        add_text(s3, px, Inches(5.42), Inches(3.80), Inches(1.35), body, size=11, color=INK_BODY, line_spacing=1.35)

    # =========================================================================
    # SLIDE 4: 算法探索（一）——13 种具名模型跨家族对比（35%）
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(
        s4,
        "03  ALGORITHM EXPLORATION (1/3)  ·  分类器谱系探索",
        "跨四大模型家族横向对比：0.80M 点序列 Transformer 居单模型之首",
        4,
    )

    models_cmp = [
        ("HOG + Ridge (经典)", 30.10, 22.98),
        ("52D Geometry + LR (经典)", 42.42, 28.96),
        ("8-Layer CNN Gray (32px)", 74.63, 58.56),
        ("SketchXAI Tiny Mixed (20ep)", 75.59, 60.20),
        ("8-Layer CNN Order (32px)", 75.77, 59.57),
        ("Sketch-R2CNN (GRU+CNN)", 75.99, 60.46),
        ("ConvNeXt (128px, 50ep)", 76.33, 59.49),
        ("2-Layer GRU (坐标, 50ep)", 77.15, 60.23),
        ("ViT 6-Layer (128px, 50ep)", 77.47, 60.55),
        ("DenseNet-BC (128px, 50ep)", 78.04, 60.41),
        ("ResNet-18 (128px, 50ep)", 78.84, 62.15),
        ("Coord Transformer (50ep)", 79.42, 62.48),
        ("3-Model Fusion (4:4:2)", 82.14, 65.10),
    ]
    cd4 = CategoryChartData()
    cd4.categories = [m[0] for m in models_cmp]
    cd4.add_series("完整图 Top-1 (%)", [m[1] for m in models_cmp])
    cd4.add_series("最多三笔 Top-1 (%)", [m[2] for m in models_cmp])

    ch4_shp = s4.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.55), Inches(1.36), Inches(8.65), Inches(5.52), cd4
    )
    ch4 = ch4_shp.chart
    style_chart_common(ch4, True, XL_LEGEND_POSITION.TOP, 10)
    style_axis(ch4.category_axis, font_size=9.5, grid=False)
    style_axis(ch4.value_axis, font_size=9.5, num_format='0"%"', grid=True, min_v=0, max_v=90, major_unit=15)
    ch4.plots[0].gap_width = 75
    ch4.plots[0].overlap = -15
    ch4.series[0].format.fill.solid()
    ch4.series[0].format.fill.fore_color.rgb = TEAL
    ch4.series[1].format.fill.solid()
    ch4.series[1].format.fill.fore_color.rgb = SAND
    set_series_data_labels(ch4.series[0], fmt="0.0", font_size=8.5, color=TEAL, pos=XL_LABEL_POSITION.OUTSIDE_END)
    set_series_data_labels(ch4.series[1], fmt="0.0", font_size=8.5, color=INK_MUTED, pos=XL_LABEL_POSITION.OUTSIDE_END)

    # 右侧：4 条简明探索洞察
    add_text(s4, Inches(9.45), Inches(1.42), Inches(3.25), Inches(0.32), "核心对比结论", size=14, color=INK, bold=True)
    add_rich_lines(
        s4, Inches(9.45), Inches(1.78), Inches(3.25), Inches(5.05),
        [
            [("1. 经典特征与核扩展\n", True, INK), ("手工 52D 几何 LR 仅 42.4%。统一 3 笔对照引入 Nyström RBF 核（512 基点）使几何从 16.0% → 25.8%，仍远逊端到端模型。", False, INK_BODY)],
            [("2. 矢量坐标胜过像素光栅\n", True, TEAL), ("Coord Transformer 仅 0.80M 参数（不到 ResNet-18 的 1/14），却以 79.42% / 62.48% 夺单模第一，精准保留运笔与抬笔信息。", False, INK_BODY)],
            [("3. 笔序与可微墨迹补充\n", True, INK), ("32px CNN 加入可见笔序通道获 +1.10 pp 稳定收益；GRU 动态赋权渲染（Sketch-R2CNN）达 75.99%。", False, INK_BODY)],
            [("4. 跨模态全概率互补\n", True, RED), ("坐标序列与 128px 图像误差高度互补，4∶4∶2 融合不重训再涨 +2.72 pp，推至 82.14%。", False, INK_BODY)],
        ],
        size=10.4, line_spacing=1.26, space_after=8,
    )

    # =========================================================================
    # SLIDE 5: 算法探索（二）——Bonus 1 停止策略演进与同宽度控变（35%）
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(
        s5,
        "03  ALGORITHM EXPLORATION (2/3)  ·  BONUS 1：自适应停止策略",
        "Bonus 1：固定答题模型，跨视角类别一致性将早猜再推至 68.22%",
        5,
        accent=RED,
    )

    cd5 = CategoryChartData()
    cd5.categories = [
        "Fixed-3\n(固定上限)",
        "Confidence\n(置信度阈值)",
        "Wait-MLP\n(仅自身历史)",
        "Wait-MLP\n(+图像分数)",
        "Wait-MLP\n(+跨视角一致)",
    ]
    cd5.add_series("Coord Transformer 报答案", [62.48, 63.08, 65.17, 65.27, 66.35])
    cd5.add_series("3-Model Fusion 报答案", [65.10, 65.47, 67.96, 68.09, 68.22])

    ch5_shp = s5.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.60), Inches(1.42), Inches(7.75), Inches(5.32), cd5
    )
    ch5 = ch5_shp.chart
    style_chart_common(ch5, True, XL_LEGEND_POSITION.TOP, 10.5)
    style_axis(ch5.category_axis, font_size=9.5, grid=False)
    style_axis(ch5.value_axis, font_size=9.5, num_format='0"%"', grid=True, min_v=58, max_v=71, major_unit=2)
    ch5.plots[0].gap_width = 85
    ch5.series[0].format.fill.solid()
    ch5.series[0].format.fill.fore_color.rgb = TEAL_MID
    ch5.series[1].format.fill.solid()
    ch5.series[1].format.fill.fore_color.rgb = TEAL
    set_series_data_labels(ch5.series[0], fmt="0.00", font_size=8.8, color=INK_BODY, pos=XL_LABEL_POSITION.OUTSIDE_END)
    set_series_data_labels(ch5.series[1], fmt="0.00", font_size=8.8, color=TEAL, pos=XL_LABEL_POSITION.OUTSIDE_END)

    # 右上：原生矢量情景对照示意图
    add_text(s5, Inches(8.62), Inches(1.46), Inches(4.05), Inches(0.30), "机制直觉：为何“一致性”比分数更值钱？", size=12.5, color=INK, bold=True)

    # Case A
    add_rect(s5, Inches(8.62), Inches(1.86), Inches(4.05), Inches(1.00), fill=BG_TINT_TEAL, line=TEAL, line_pt=1.0, radius=0.06)
    add_text(s5, Inches(8.76), Inches(1.94), Inches(3.80), Inches(0.24), "情景 A · 两视角意见一致", size=10.5, color=TEAL, bold=True)
    add_rect(s5, Inches(8.76), Inches(2.24), Inches(1.10), Inches(0.48), fill=BG_WHITE, line=LINE_MED, line_pt=0.8, radius=0.08)
    add_text(s5, Inches(8.78), Inches(2.33), Inches(1.06), Inches(0.32), "坐标：A 类", size=10, color=INK, bold=True, align=PP_ALIGN.CENTER)
    add_text(s5, Inches(9.90), Inches(2.32), Inches(0.25), Inches(0.32), "=", size=13, color=TEAL, bold=True, align=PP_ALIGN.CENTER)
    add_rect(s5, Inches(10.18), Inches(2.24), Inches(1.10), Inches(0.48), fill=BG_WHITE, line=LINE_MED, line_pt=0.8, radius=0.08)
    add_text(s5, Inches(10.20), Inches(2.33), Inches(1.06), Inches(0.32), "图像：A 类", size=10, color=INK, bold=True, align=PP_ALIGN.CENTER)
    add_line(s5, Inches(11.32), Inches(2.48), Inches(11.58), Inches(2.48), color=TEAL, width_pt=1.5, arrow_end=True)
    add_rect(s5, Inches(11.62), Inches(2.24), Inches(0.95), Inches(0.48), fill=TEAL, radius=0.12)
    add_text(s5, Inches(11.64), Inches(2.33), Inches(0.91), Inches(0.32), "放心早停", size=10, color=BG_WHITE, bold=True, align=PP_ALIGN.CENTER)

    # Case B
    add_rect(s5, Inches(8.62), Inches(3.00), Inches(4.05), Inches(1.00), fill=BG_TINT_RED, line=RED, line_pt=1.0, radius=0.06)
    add_text(s5, Inches(8.76), Inches(3.08), Inches(3.80), Inches(0.24), "情景 B · 单模型盲目高分，但双视角分歧", size=10.5, color=RED, bold=True)
    add_rect(s5, Inches(8.76), Inches(3.38), Inches(1.10), Inches(0.48), fill=BG_WHITE, line=LINE_MED, line_pt=0.8, radius=0.08)
    add_text(s5, Inches(8.78), Inches(3.47), Inches(1.06), Inches(0.32), "坐标：棒球", size=10, color=INK, bold=True, align=PP_ALIGN.CENTER)
    add_text(s5, Inches(9.90), Inches(3.46), Inches(0.25), Inches(0.32), "≠", size=13, color=RED, bold=True, align=PP_ALIGN.CENTER)
    add_rect(s5, Inches(10.18), Inches(3.38), Inches(1.10), Inches(0.48), fill=BG_WHITE, line=LINE_MED, line_pt=0.8, radius=0.08)
    add_text(s5, Inches(10.20), Inches(3.47), Inches(1.06), Inches(0.32), "图像：篮球", size=10, color=INK, bold=True, align=PP_ALIGN.CENTER)
    add_line(s5, Inches(11.32), Inches(3.62), Inches(11.58), Inches(3.62), color=RED, width_pt=1.5, arrow_end=True)
    add_rect(s5, Inches(11.62), Inches(3.38), Inches(0.95), Inches(0.48), fill=RED, radius=0.12)
    add_text(s5, Inches(11.64), Inches(3.47), Inches(0.91), Inches(0.32), "多等一笔", size=10, color=BG_WHITE, bold=True, align=PP_ALIGN.CENTER)

    # 右下：控变要点
    add_rich_lines(
        s5, Inches(8.62), Inches(4.22), Inches(4.05), Inches(2.60),
        [
            [("同宽度控变实证（均值 ≈ 2.56 笔，3 种子）：\n", True, INK), ("固定由 Coord Transformer 报答案，仅加 ResNet-18 分数仅涨 +0.10 pp，而加入 6 项", False, INK_BODY), ("跨视角类别一致特征立刻再跳 +1.08 pp", True, RED), ("（总计超固定三笔 +3.87 pp）。", False, INK_BODY)],
            [("前置树模型单调校验（HistGBDT）：\n", True, INK), ("3 折折外 191 万笔对训练；7 分箱实测下一笔净改善从 −0.35% 严格单调升至 +35.05%。二步目标未见显著增益（+0.05 pp）。", False, INK_BODY)],
            [("诚实口径：", True, INK_MUTED), ("双视角需额外图像前向计算，此处对齐的是笔画观察成本。", False, INK_MUTED)],
        ],
        size=10.5, line_spacing=1.28, space_after=8,
    )

    # =========================================================================
    # SLIDE 6: 算法与安全性探索（三）——Bonus 2 等幅扰动与提前误判（35%）
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(
        s6,
        "03  ALGORITHM EXPLORATION (3/3)  ·  BONUS 2：等幅扰动与鲁棒性",
        "Bonus 2：首笔 ±8 等幅微扰下，训练与决策双重防线将提前误判腰斩",
        6,
        accent=RED,
    )

    # 左上：原生 Freeform 矢量三格扰动对比图
    add_text(s6, Inches(0.65), Inches(1.40), Inches(5.80), Inches(0.28), "同幅度首笔扰动设置（改第 1 笔连续 ≤8 点，每轴 ±8，每画 8 候选）", size=11, color=INK, bold=True)

    box_specs = [
        ("干净原图", "第 1 笔平滑", BG_SUBTLE, LINE_MED, TEAL,
         [(0.95, 2.75), (1.15, 2.46), (1.38, 2.34), (1.60, 2.34), (1.82, 2.46), (2.02, 2.75)]),
        ("随机扰动 (±8)", "模拟自然手抖", BG_SUBTLE, SAND, SAND,
         [(2.92, 2.75), (3.10, 2.52), (3.30, 2.39), (3.44, 2.30), (3.61, 2.40), (3.76, 2.44), (3.99, 2.75)]),
        ("定向最难 (同 ±8)", "8 候选挑最易骗错", BG_TINT_RED, RED, RED,
         [(4.89, 2.75), (5.07, 2.58), (5.23, 2.27), (5.40, 2.48), (5.56, 2.24), (5.73, 2.50), (5.96, 2.75)]),
    ]
    for idx, (t_lbl, b_lbl, bgc, bdc, stroke_c, pts) in enumerate(box_specs):
        bx = 0.65 + idx * 1.97
        add_rect(s6, Inches(bx), Inches(1.74), Inches(1.86), Inches(1.52), fill=bgc, line=bdc, line_pt=1.2, radius=0.05)
        add_text(s6, Inches(bx + 0.06), Inches(1.80), Inches(1.74), Inches(0.24), t_lbl, size=10, color=bdc if idx == 2 else INK, bold=True, align=PP_ALIGN.CENTER)
        # 参照虚线原弧（第 2、3 格）
        if idx > 0:
            off = idx * 1.97
            orig_pts = [(x + off, y) for x, y in box_specs[0][5]]
            add_freeform_polyline(s6, orig_pts, LINE_MED, width_pt=1.2, dashed=True)
        # 第 1 笔主折线
        add_freeform_polyline(s6, pts, stroke_c, width_pt=2.6, dashed=False)
        # 第 2 笔浅灰底座（保持不动）
        base_pts = [(bx + 0.36, 2.75), (bx + 0.36, 2.94), (bx + 1.50, 2.94), (bx + 1.50, 2.75)]
        add_freeform_polyline(s6, base_pts, GRAY, width_pt=1.6, dashed=False)
        add_text(s6, Inches(bx + 0.05), Inches(2.98), Inches(1.76), Inches(0.24), b_lbl, size=9.2, color=INK_MUTED, align=PP_ALIGN.CENTER)

    # 左下：原生可编辑简表（10,350 测试画，固定最多三笔）
    add_text(s6, Inches(0.65), Inches(3.48), Inches(5.80), Inches(0.28), "同幅度下固定三笔 Top-1 准确率（Coord Transformer 66 轮）", size=11, color=INK, bold=True)
    tbl6_shp = s6.shapes.add_table(4, 4, Inches(0.65), Inches(3.82), Inches(5.80), Inches(1.78))
    tbl6 = tbl6_shp.table
    tbl6.columns[0].width = Inches(1.85)
    tbl6.columns[1].width = Inches(1.32)
    tbl6.columns[2].width = Inches(1.32)
    tbl6.columns[3].width = Inches(1.31)
    headers6 = ["测试条件 (n=10,350)", "无局部扰动", "+局部扰动", "净变化"]
    for c, h in enumerate(headers6):
        set_cell(tbl6.cell(0, c), h, size=10, bold=True, color=TEAL, fill=BG_TINT_TEAL, align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    rows6 = [
        ("干净原图", "62.53%", "62.31%", "−0.22 pp"),
        ("随机扰动（第 1 候选）", "57.87%", "59.84%", "+1.96 pp"),
        ("定向最难（8 候选）", "42.08%", "47.53%", "+5.45 pp"),
    ]
    for r, row in enumerate(rows6, start=1):
        for c, val in enumerate(row):
            col = TEAL if (c == 3 and val.startswith("+")) else (INK_MUTED if c == 3 else INK_BODY)
            set_cell(tbl6.cell(r, c), val, size=10.5, bold=(c in (0, 3) or r == 3), color=col, fill=BG_SUBTLE if r == 3 else None, align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    set_table_borders(tbl6)

    add_text(
        s6, Inches(0.65), Inches(5.76), Inches(5.80), Inches(1.10),
        "核心洞见：对早停系统最致命的不是画完答错，而是微扰诱骗模型盲目自信、更早抢答并猜错（提前误判）。随机扰动下提前误判率同样从 9.14% 降至 4.66%。",
        size=10.5, color=INK_BODY, line_spacing=1.32,
    )

    # 右侧：原生 PowerPoint 横向条形图（提前误判率腰斩）
    add_text(s6, Inches(6.82), Inches(1.40), Inches(5.85), Inches(0.30), "定向最难扰动下的「提前误判率」（越低越好 · 三笔参照）", size=11.5, color=RED, bold=True)
    cd6 = CategoryChartData()
    cd6.categories = [
        "双视角等待\n+ 局部扰动训练",
        "双视角等待\n(无局部扰动)",
        "置信度基线\n+ 局部扰动训练",
        "置信度基线\n(无局部扰动)",
    ]
    cd6.add_series("提前误判率 (%)", [7.91, 9.59, 12.75, 15.84])

    ch6_shp = s6.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Inches(6.72), Inches(1.74), Inches(5.98), Inches(3.55), cd6
    )
    ch6 = ch6_shp.chart
    style_chart_common(ch6, False)
    style_axis(ch6.category_axis, font_size=10, grid=False)
    style_axis(ch6.value_axis, font_size=9.5, num_format='0"%"', grid=True, min_v=0, max_v=20, major_unit=5)
    ch6.plots[0].gap_width = 55
    bar_colors6 = [TEAL, TEAL_MID, SAND, RED]
    for idx, col in enumerate(bar_colors6):
        pt = ch6.series[0].points[idx]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = col
    set_series_data_labels(ch6.series[0], fmt='0.00"%"', font_size=10, color=INK, pos=XL_LABEL_POSITION.OUTSIDE_END)

    # 右下：两条关键衍生数据
    add_line(s6, Inches(6.82), Inches(5.45), Inches(12.65), Inches(5.45), color=LINE_LIGHT, width_pt=0.8)
    add_text(s6, Inches(6.82), Inches(5.58), Inches(2.85), Inches(0.26), "定向扰动后实际准确率", size=10, color=INK_MUTED, bold=True)
    add_text(s6, Inches(6.82), Inches(5.86), Inches(2.85), Inches(0.46), "44.16% → 54.28%", size=20, color=TEAL, bold=True, font=FONT_NUM)
    add_text(s6, Inches(6.82), Inches(6.35), Inches(2.85), Inches(0.45), "两道防线叠加净涨 +10.12 pp", size=10, color=INK_BODY)

    add_text(s6, Inches(9.82), Inches(5.58), Inches(2.85), Inches(0.26), "8 候选至少 1 次提前误判", size=10, color=INK_MUTED, bold=True)
    add_text(s6, Inches(9.82), Inches(5.86), Inches(2.85), Inches(0.46), "31.17% → 15.71%", size=20, color=RED, bold=True, font=FONT_NUM)
    add_text(s6, Inches(9.82), Inches(6.35), Inches(2.85), Inches(0.45), "同分母共同答对集 15.17% → 7.53%", size=10, color=INK_BODY)

    # =========================================================================
    # SLIDE 7: 实验设置探索（一）——结构、分辨率与轮数消融（35%）
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(
        s7,
        "04  EXPERIMENTAL SETTINGS & ABLATIONS (1/2)  ·  结构、分辨率与轮数消融",
        "形状主导识别（−52.1 pp）；128px 助深视觉涨点却令浅 CNN 掉点",
        7,
    )

    # 左侧：SketchXAI Tiny 五组受控结构消融（原生矢量柱状图）
    add_text(s7, Inches(0.65), Inches(1.40), Inches(5.95), Inches(0.30), "A. 笔画级结构消融（SketchXAI Tiny, 20 轮 · 测试 103,500 张）", size=11.5, color=INK, bold=True)
    cd7a = CategoryChartData()
    cd7a.categories = ["仅全图\n基准", "去笔内形状\n(BiLSTM)", "去起点位置\n(Linear)", "去笔序嵌入\n(Embed)", "改混合前缀\n训练"]
    cd7a.add_series("完整图 Top-1 (%)", [74.26, 22.14, 66.75, 73.79, 75.59])
    cd7a.add_series("最多三笔 Top-1 (%)", [50.22, 10.68, 45.81, 49.95, 60.20])

    ch7a_shp = s7.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.55), Inches(1.74), Inches(6.05), Inches(4.15), cd7a
    )
    ch7a = ch7a_shp.chart
    style_chart_common(ch7a, True, XL_LEGEND_POSITION.TOP, 9.5)
    style_axis(ch7a.category_axis, font_size=9.5, grid=False)
    style_axis(ch7a.value_axis, font_size=9.5, num_format='0"%"', grid=True, min_v=0, max_v=90, major_unit=15)
    ch7a.series[0].format.fill.solid()
    ch7a.series[0].format.fill.fore_color.rgb = TEAL
    ch7a.series[1].format.fill.solid()
    ch7a.series[1].format.fill.fore_color.rgb = SAND
    set_series_data_labels(ch7a.series[0], fmt="0.0", font_size=8.5, color=TEAL, pos=XL_LABEL_POSITION.OUTSIDE_END)
    set_series_data_labels(ch7a.series[1], fmt="0.0", font_size=8.5, color=INK_BODY, pos=XL_LABEL_POSITION.OUTSIDE_END)

    add_text(
        s7, Inches(0.65), Inches(5.98), Inches(5.85), Inches(0.92),
        "结论：信息贡献排序为 笔内形状 (−52.1 pp) ≫ 起点位置 (−7.5 pp) ≫ 笔序 (−0.5 pp)；不改架构仅改用混合前缀训练，三笔准确率直接跃升 +10.0 pp（50.2% → 60.2%）。",
        size=10.5, color=INK_BODY, line_spacing=1.30,
    )

    # 右侧：输入分辨率消融（64/32px → 128px，含正反例并列！）
    add_text(s7, Inches(6.95), Inches(1.40), Inches(5.75), Inches(0.30), "B. 输入分辨率消融（17→50 轮切 128px 相对 16 轮原尺寸变化）", size=11.5, color=INK, bold=True)
    cd7b = CategoryChartData()
    cd7b.categories = [
        "8-Layer CNN\n(32→128 反例)",
        "ResNet-18\n(64→128)",
        "DenseNet-BC\n(64→128)",
        "ConvNeXt\n(64→128)",
        "ViT 6-Layer\n(64→128)",
    ]
    cd7b.add_series("完整图净变化 (pp)", [-6.23, 0.90, 1.20, 2.30, 2.87])

    ch7b_shp = s7.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Inches(6.85), Inches(1.74), Inches(5.85), Inches(3.75), cd7b
    )
    ch7b = ch7b_shp.chart
    style_chart_common(ch7b, False)
    style_axis(ch7b.category_axis, font_size=9.5, grid=False)
    ch7b.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    style_axis(ch7b.value_axis, font_size=9.5, num_format='+0;-0;0', grid=True, min_v=-8, max_v=4, major_unit=2)
    ch7b.plots[0].gap_width = 60
    for idx, val in enumerate([-6.23, 0.90, 1.20, 2.30, 2.87]):
        pt = ch7b.series[0].points[idx]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = RED if val < 0 else TEAL
    disable_invert_if_negative(ch7b.series[0])
    set_series_data_labels(ch7b.series[0], fmt='+0.00;-0.00', font_size=9.5, color=INK, pos=XL_LABEL_POSITION.OUTSIDE_END)

    add_rich_lines(
        s7, Inches(6.95), Inches(5.55), Inches(5.72), Inches(1.40),
        [
            [("轮数消融：", True, INK), ("同尺度 16→50 轮几乎饱和（8-Layer CNN 32px: 74.64% → 74.58%），证实涨点主因在 128px 轮廓而非多训轮数。", False, INK_BODY)],
            [("适应差异与反例：", True, RED), ("CNN 切 128px 第 17 轮先跌（ConvNeXt −15.6 pp）至 32 轮翻正，ViT 插值位置编码当轮即涨 +1.64 pp；8-Layer CNN 感受野失配反跌 −6.23 pp。", False, INK_BODY)],
        ],
        size=10.0, line_spacing=1.24, space_after=5,
    )

    # =========================================================================
    # SLIDE 8: 实验设置探索（二）——同起跑线在线增强与校准消融（35%）
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(
        s8,
        "04  EXPERIMENTAL SETTINGS & ABLATIONS (2/2)  ·  在线增强与校准权衡",
        "同起跑线在线增强消融（50→66 轮）：以 0.20 pp 干净三笔换 +5.45 pp 抗扰",
        8,
    )

    cd8 = CategoryChartData()
    cd8.categories = ["干净完整图\n(103.5k)", "干净最多三笔\n(103.5k)", "首笔随机扰动\n(三笔, 10.35k)", "首笔定向最难\n(三笔, 10.35k)"]
    cd8.add_series("① 仅基础旋转 (±8°)", [79.55, 62.97, 57.64, 41.81])
    cd8.add_series("② +几何形变与保角抽点", [79.72, 62.62, 57.87, 42.08])
    cd8.add_series("③ +局部笔迹扰动 (40%)", [79.70, 62.42, 59.84, 47.53])

    ch8_shp = s8.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.55), Inches(1.42), Inches(7.55), Inches(5.32), cd8
    )
    ch8 = ch8_shp.chart
    style_chart_common(ch8, True, XL_LEGEND_POSITION.TOP, 10)
    style_axis(ch8.category_axis, font_size=10, grid=False)
    style_axis(ch8.value_axis, font_size=9.5, num_format='0"%"', grid=True, min_v=30, max_v=90, major_unit=15)
    ch8.plots[0].gap_width = 75
    for idx, col in enumerate([GRAY, TEAL_MID, TEAL]):
        ch8.series[idx].format.fill.solid()
        ch8.series[idx].format.fill.fore_color.rgb = col
        set_series_data_labels(ch8.series[idx], fmt="0.0", font_size=8.5, color=INK, pos=XL_LABEL_POSITION.OUTSIDE_END)

    # 右侧：在线增强规模比例表 + 校准设置
    add_text(s8, Inches(8.38), Inches(1.46), Inches(4.30), Inches(0.30), "在线增强设置与相对原数据比例", size=12.5, color=INK, bold=True)
    tbl8_shp = s8.shapes.add_table(5, 3, Inches(8.38), Inches(1.86), Inches(4.30), Inches(2.55))
    tbl8 = tbl8_shp.table
    tbl8.columns[0].width = Inches(1.55)
    tbl8.columns[1].width = Inches(1.40)
    tbl8.columns[2].width = Inches(1.35)
    for c, h in enumerate(["增强策略", "触发比例", "相对原画倍数"]):
        set_cell(tbl8.cell(0, c), h, size=9.8, bold=True, color=TEAL, fill=BG_TINT_TEAL, align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    rows8 = [
        ("主训 50 轮在线视图", "40%全 + 60%前缀", "50× (2,415万)"),
        ("基础旋转 (50→66轮)", "100% (±8°)", "+16× (+32%)"),
        ("几何缩放/斜切+抽点", "75% / 抽 7.28%点", "≈ 12× 形变"),
        ("局部笔迹扰动", "40% (单笔≤8点)", "≈ 6.4× 扰动"),
    ]
    for r, row in enumerate(rows8, start=1):
        for c, val in enumerate(row):
            set_cell(tbl8.cell(r, c), val, size=9.8, bold=(c == 0), color=INK_BODY, fill=BG_SUBTLE if r % 2 == 0 else None, align=PP_ALIGN.RIGHT if c > 0 else PP_ALIGN.LEFT)
    set_table_borders(tbl8)

    add_rich_lines(
        s8, Inches(8.38), Inches(4.62), Inches(4.30), Inches(2.25),
        [
            [("拐角保护与物理守则：", True, INK), ("仅对相邻线段余弦 > 0.90 的平直点 18% 删点，严保转角；不翻转画布、不乱笔序，且不增加静态原画（始终 48.3 万张）。", False, INK_BODY)],
            [("定权与概率校准：", True, TEAL), ("验证集网格搜索定权 4∶4∶2（66 轮替入融合达 82.24%）；温度缩放 T = 1.087 将 15 箱 ECE 由 3.76% 降至 2.14%。", False, INK_BODY)],
        ],
        size=10.5, line_spacing=1.30, space_after=10,
    )

    # =========================================================================
    # SLIDE 9: 研究发现与机器学习启示（Findings · 20%）
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(
        s9,
        "05  KEY FINDINGS & ML TAKEAWAYS  ·  研究发现与机器学习启示",
        "从 345 类草图早停中提炼的规律：具体任务洞察与通用 ML 启示",
        9,
    )

    # 左栏：具体问题发现（Specific Problem Findings）
    add_rect(s9, Inches(0.65), Inches(1.48), Inches(5.80), Inches(0.42), fill=BG_TINT_TEAL)
    add_text(s9, Inches(0.80), Inches(1.55), Inches(5.50), Inches(0.30), "A. 具体问题发现（Quick, Draw! 早期笔画识别）", size=12.5, color=TEAL, bold=True)

    left_findings = [
        (
            "1. 类别早期可辨识度呈两极分化",
            "独特单笔轮廓极易早停：ear 首笔 75.3%、boomerang 71.0%、cloud 70.7%；而共享圆形/矩形框架的类早期高度混淆：basketball 在 3 笔时 127/300 张被判成 baseball，cake 有 81/300 张混作 birthday cake，直到后续细节笔才翻盘。",
        ),
        (
            "2. 草图识别的结构主次：形状 ≫ 布局 ≫ 笔序",
            "SketchXAI 受控消融证明笔内几何形状贡献绝对主导（−52.1 pp），空间起点布局次之（−7.5 pp），独立笔序仅 −0.5 pp；但对丢失坐标信息的纯 2D CNN，相对笔序灰阶通道仍提供 +1.10 pp 有效增量。",
        ),
        (
            "3. 早停系统的特有安全盲点是“过早自信”",
            "同等 ±8 微扰下，单模型置信度阈值易被诱骗提前抢答（提前误判率 15.84%）；结合局部扰动训练与双视角分歧制动可将风险压半至 7.91%。",
        ),
    ]
    for i, (h, desc) in enumerate(left_findings):
        yy = Inches(2.08 + i * 1.60)
        if i > 0:
            add_line(s9, Inches(0.65), yy - Inches(0.10), Inches(6.45), yy - Inches(0.10), color=LINE_LIGHT, width_pt=0.7)
        add_text(s9, Inches(0.65), yy, Inches(5.80), Inches(0.32), h, size=13, color=INK, bold=True)
        add_text(s9, Inches(0.65), yy + Inches(0.35), Inches(5.80), Inches(1.12), desc, size=11, color=INK_BODY, line_spacing=1.34)

    # 中间细竖分隔线
    add_line(s9, Inches(6.66), Inches(1.48), Inches(6.66), Inches(6.82), color=LINE_LIGHT, width_pt=1.0)

    # 右栏：机器学习通用启示（Broader ML Lessons）
    add_rect(s9, Inches(6.88), Inches(1.48), Inches(5.80), Inches(0.42), fill=BG_TINT_RED)
    add_text(s9, Inches(7.03), Inches(1.55), Inches(5.50), Inches(0.30), "B. 机器学习通用启示（Broader ML Takeaways）", size=12.5, color=RED, bold=True)

    right_findings = [
        (
            "4. 训练分布对齐与表征匹配 > 盲目增大模型",
            "不改模型仅用混合前缀对齐早猜分布，三笔准确率直涨 +10.0 pp；0.80M 点序列 Transformer 因契合草图矢量本质，击败 11.3M ResNet-18。反之，浅网络硬切 128px 因感受野失配反跌 −6.23 pp。",
        ),
        (
            "5. 「预测」与「决策」解耦 + 跨视角共识极其高效",
            "将何时作答拆为单步期望净收益预测，用极简 2 层 MLP 即可显著超越静态阈值；跨模态真正的决策红利不在堆概率数值，而在“不同表征视角是否达成类别共识”（+1.08 pp）。",
        ),
        (
            "6. 数据增强与鲁棒性存在真实 Trade-off，需同轮控变验证",
            "严格同起跑线对照表明，局部扰动增强在干净三笔微损 −0.20 pp，却换来 +5.45 pp 定向抗扰提升；分离“多训轮数”与“增强本身”才能避免错误归因。",
        ),
    ]
    for i, (h, desc) in enumerate(right_findings):
        yy = Inches(2.08 + i * 1.60)
        if i > 0:
            add_line(s9, Inches(6.88), yy - Inches(0.10), Inches(12.68), yy - Inches(0.10), color=LINE_LIGHT, width_pt=0.7)
        add_text(s9, Inches(6.88), yy, Inches(5.80), Inches(0.32), h, size=13, color=INK, bold=True)
        add_text(s9, Inches(6.88), yy + Inches(0.35), Inches(5.80), Inches(1.12), desc, size=11, color=INK_BODY, line_spacing=1.34)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved editable vector PPTX to {OUT_PPTX} ({OUT_PPTX.stat().st_size} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
