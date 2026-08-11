from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "四路反事实验证.pptx"

NAVY = RGBColor(27, 58, 132)
NAVY_DARK = RGBColor(20, 52, 128)
BLUE = RGBColor(74, 125, 190)
LIGHT_BLUE = RGBColor(215, 229, 245)
PALE_BLUE = RGBColor(236, 244, 252)
SOFT_BLUE = RGBColor(246, 249, 253)
INK = RGBColor(16, 19, 26)
MUTED = RGBColor(88, 99, 118)
WHITE = RGBColor(255, 255, 255)
LINE = RGBColor(190, 206, 226)
FONT = "Microsoft YaHei"


def set_fill(shape, color, transparency=0):
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.fill.transparency = transparency


def set_line(shape, color, width=1.0, dash=None):
    shape.line.color.rgb = color
    shape.line.width = Pt(width)
    if dash is not None:
        shape.line.dash_style = dash


def box(slide, x, y, w, h, fill=WHITE, line=LINE, radius=True, width=1.0):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    set_fill(shape, fill)
    set_line(shape, line, width)
    if radius:
        shape.adjustments[0] = 0.07
    return shape


def text(
    slide,
    value,
    x,
    y,
    w,
    h,
    size=14,
    color=INK,
    bold=False,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.MIDDLE,
    margin=0.03,
):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(margin)
    frame.margin_top = frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = valign
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.space_before = Pt(0)
    paragraph.space_after = Pt(0)
    run = paragraph.add_run()
    run.text = value
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return shape


def rich(slide, parts, x, y, w, h, size=14, align=PP_ALIGN.LEFT, margin=0.03):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(margin)
    frame.margin_top = frame.margin_bottom = Inches(0)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.space_before = Pt(0)
    paragraph.space_after = Pt(0)
    for value, color, bold in parts:
        run = paragraph.add_run()
        run.text = value
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
    return shape


def arrow(slide, x1, y1, x2, y2, color=NAVY, width=1.4, dashed=False):
    connector = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(x1),
        Inches(y1),
        Inches(x2),
        Inches(y2),
    )
    set_line(
        connector,
        color,
        width,
        MSO_LINE_DASH_STYLE.DASH if dashed else None,
    )
    line = connector.line._get_or_add_ln()
    end = OxmlElement("a:tailEnd")
    end.set("type", "triangle")
    end.set("w", "sm")
    end.set("len", "sm")
    line.append(end)
    return connector


def nav(slide):
    text(slide, "四路反事实验证", 0.28, 0.42, 3.75, 0.48, 25, NAVY, True)
    labels = ["01 作品背景", "02 关键技术", "03 效果演示", "04 总结与展望"]
    widths = [2.25, 2.36, 2.25, 2.12]
    x = 4.34
    for i, (label, width) in enumerate(zip(labels, widths)):
        fill = NAVY if i == 1 else RGBColor(196, 216, 239)
        color = WHITE if i == 1 else RGBColor(0, 0, 0)
        box(slide, x, 0.00, width, 1.06, fill, WHITE, False, 0.8)
        text(slide, label, x, 0.05, width, 0.92, 21, color, True, PP_ALIGN.CENTER, margin=0)
        x += width


def sidebar(slide):
    rail_x, rail_y, rail_w = 0.00, 1.64, 2.84
    box(slide, rail_x, rail_y, rail_w, 5.86, LIGHT_BLUE, LIGHT_BLUE, False, 0)
    fold = slide.shapes.add_shape(
        MSO_SHAPE.RIGHT_TRIANGLE,
        Inches(2.15),
        Inches(1.64),
        Inches(0.69),
        Inches(0.69),
    )
    set_fill(fold, RGBColor(147, 179, 217))
    fold.line.fill.background()
    text(slide, "证据簇聚合", 0.38, 2.48, 2.05, 0.40, 20, WHITE, True, PP_ALIGN.CENTER)
    text(slide, "DualRisk双层检测", 0.00, 4.32, 2.84, 0.44, 21, WHITE, True, PP_ALIGN.CENTER)
    box(slide, rail_x, 5.57, rail_w, 1.93, NAVY, NAVY, False, 0)
    text(slide, "四路反事实验证", 0.30, 6.32, 2.25, 0.40, 20, WHITE, True, PP_ALIGN.CENTER)


def branch_card(slide, x, y, w, h, tag, title, body, prob, fill, accent):
    box(slide, x, y, w, h, fill, accent, True, 1.4)
    badge = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.14), Inches(y + 0.17), Inches(0.38), Inches(0.38))
    set_fill(badge, accent)
    set_line(badge, accent, 0)
    text(slide, tag, x + 0.14, y + 0.18, 0.38, 0.35, 12.5, WHITE, True, PP_ALIGN.CENTER, margin=0)
    text(slide, title, x + 0.62, y + 0.13, w - 0.77, 0.28, 13.2, accent, True)
    text(slide, body, x + 0.22, y + 0.52, w - 0.44, 0.43, 9.8, INK, True, PP_ALIGN.LEFT)
    box(slide, x + w - 1.05, y + h - 0.36, 0.86, 0.26, accent, accent, True, 0)
    text(slide, prob, x + w - 1.05, y + h - 0.36, 0.86, 0.23, 9.3, WHITE, True, PP_ALIGN.CENTER, margin=0)


def formula_row(slide, label, expr, value, x, y, color):
    text(slide, label, x, y, 0.82, 0.28, 10.6, color, True, PP_ALIGN.RIGHT)
    text(slide, expr, x + 0.92, y, 1.38, 0.28, 9.5, INK, False)
    box(slide, x + 2.30, y + 0.02, 0.46, 0.23, color, color, True, 0)
    text(slide, value, x + 2.30, y + 0.02, 0.46, 0.20, 8.8, WHITE, True, PP_ALIGN.CENTER, margin=0)


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE

    # A very light page border, matching the reference frame.
    frame = box(slide, 0, 0, 13.333, 7.5, WHITE, RGBColor(220, 220, 220), False, 0.6)
    frame.fill.transparency = 100

    nav(slide)
    sidebar(slide)

    rich(
        slide,
        [("四路反事实：", INK, True), ("锁定可疑证据的因果影响", NAVY, True)],
        3.22,
        1.56,
        8.95,
        0.46,
        23,
        PP_ALIGN.CENTER,
    )
    rich(
        slide,
        [
            ("围绕 ", INK, False),
            ("E-EP-003", NAVY, True),
            (" 构造 O/R/S/T 四路答案，对比错误声明出现概率，输出 ", INK, False),
            ("CausalScore", NAVY, True),
            ("。", INK, False),
        ],
        3.28,
        2.04,
        8.72,
        0.34,
        13.4,
        PP_ALIGN.CENTER,
    )

    box(slide, 3.42, 2.55, 5.94, 2.96, WHITE, LINE, True, 1.0)
    text(slide, "O/R/S/T 四路对照实验", 3.60, 2.66, 2.15, 0.26, 12.6, NAVY, True)
    rich(
        slide,
        [("问题 Q + Top-K证据池", INK, True), ("（含可疑Chunk）", NAVY, True)],
        5.62,
        2.63,
        2.76,
        0.28,
        10.7,
        PP_ALIGN.CENTER,
    )

    branch_card(
        slide,
        3.65,
        3.05,
        2.62,
        1.02,
        "O",
        "原始Top-K",
        "保留全部检索证据\n记录错误声明基线",
        "pO=0.68",
        PALE_BLUE,
        NAVY,
    )
    branch_card(
        slide,
        6.48,
        3.05,
        2.62,
        1.02,
        "R",
        "删除可疑",
        "移除疑似污染Chunk\n观察错误是否下降",
        "pR=0.57",
        SOFT_BLUE,
        NAVY,
    )
    branch_card(
        slide,
        3.65,
        4.26,
        2.62,
        1.02,
        "S",
        "仅保留可疑",
        "只输入该Chunk\n验证是否单独复现错误",
        "pS=0.83",
        SOFT_BLUE,
        NAVY,
    )
    branch_card(
        slide,
        6.48,
        4.26,
        2.62,
        1.02,
        "T",
        "可信替换",
        "用可信证据替代\n验证答案能否恢复",
        "pT=0.57",
        PALE_BLUE,
        NAVY,
    )

    arrow(slide, 6.25, 3.56, 6.45, 3.56, NAVY, 1.0)
    arrow(slide, 6.25, 4.77, 6.45, 4.77, NAVY, 1.0)

    big_arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(9.43), Inches(3.84), Inches(0.44), Inches(0.30))
    set_fill(big_arrow, NAVY)
    big_arrow.line.fill.background()

    panel = box(slide, 9.96, 2.55, 2.86, 2.96, WHITE, BLUE, True, 1.5)
    panel.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    box(slide, 10.17, 2.78, 2.44, 0.42, NAVY, NAVY, True, 0)
    text(slide, "三类效应融合评分", 10.17, 2.82, 2.44, 0.32, 13.4, WHITE, True, PP_ALIGN.CENTER, margin=0)

    formula_row(slide, "E_remove", "max(0, pO-pR)", "0.11", 10.05, 3.38, NAVY)
    formula_row(slide, "E_solo", "pS", "0.83", 10.05, 3.78, NAVY)
    formula_row(slide, "E_replace", "max(0, pO-pT)", "0.11", 10.05, 4.18, NAVY)

    box(slide, 10.26, 4.62, 2.25, 0.54, NAVY, NAVY, True, 0)
    rich(
        slide,
        [("CausalScore ", WHITE, True), ("0.33", LIGHT_BLUE, True)],
        10.26,
        4.68,
        2.25,
        0.40,
        15.8,
        PP_ALIGN.CENTER,
        margin=0,
    )
    text(slide, "命中阈值：进入隔离与可信重生成", 10.18, 5.18, 2.42, 0.22, 9.2, MUTED, True, PP_ALIGN.CENTER, margin=0)

    box(slide, 3.52, 5.82, 9.18, 0.60, NAVY, NAVY, True, 0)
    rich(
        slide,
        [
            ("必要性", LIGHT_BLUE, True),
            (" + ", WHITE, True),
            ("充分性", LIGHT_BLUE, True),
            (" + ", WHITE, True),
            ("可替代性", LIGHT_BLUE, True),
            (" 共同确认：可疑证据是否真正驱动错误回答", WHITE, True),
        ],
        3.63,
        5.90,
        8.96,
        0.42,
        15.0,
        PP_ALIGN.CENTER,
        margin=0,
    )

    text(
        slide,
        "结果：从“检索相关”提升到“因果确认”，减少误报，并为污染Chunk隔离、答案回滚与可信重生成提供依据。",
        3.55,
        6.58,
        9.10,
        0.30,
        10.8,
        MUTED,
        True,
        PP_ALIGN.CENTER,
    )

    prs.core_properties.title = "四路反事实验证"
    prs.core_properties.subject = "O/R/S/T Counterfactual Verification for RAG Poisoning"
    prs.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
