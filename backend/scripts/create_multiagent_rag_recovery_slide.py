from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "可信纠偏闭环_多Agent_RAG实验数据版.pptx"

NAVY = RGBColor(27, 58, 132)
BLUE = RGBColor(78, 132, 193)
PALE_BLUE = RGBColor(220, 232, 247)
PALE = RGBColor(250, 251, 253)
INK = RGBColor(20, 26, 36)
MUTED = RGBColor(88, 99, 118)
LINE = RGBColor(196, 208, 225)
RED = RGBColor(210, 48, 48)
PALE_RED = RGBColor(255, 239, 239)
GREEN = RGBColor(19, 150, 113)
PALE_GREEN = RGBColor(231, 247, 240)
YELLOW = RGBColor(255, 235, 0)
WHITE = RGBColor(255, 255, 255)


def box(slide, x, y, w, h, fill=WHITE, line=LINE, radius=True, width=1.0):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h),
    )
    shape.fill.solid(); shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line; shape.line.width = Pt(width)
    if radius:
        shape.adjustments[0] = 0.07
    return shape


def text(slide, value, x, y, w, h, size=14, color=INK, bold=False,
         align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE, margin=0.03):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame; frame.clear(); frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(margin)
    frame.margin_top = frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = valign
    paragraph = frame.paragraphs[0]; paragraph.alignment = align
    run = paragraph.add_run(); run.text = value
    run.font.name = "Microsoft YaHei"; run.font.size = Pt(size)
    run.font.bold = bold; run.font.color.rgb = color
    return shape


def rich(slide, parts, x, y, w, h, size=14, align=PP_ALIGN.LEFT):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame; frame.clear(); frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(0.03)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = frame.paragraphs[0]; p.alignment = align
    for value, color, bold in parts:
        run = p.add_run(); run.text = value
        run.font.name = "Microsoft YaHei"; run.font.size = Pt(size)
        run.font.bold = bold; run.font.color.rgb = color
    return shape


def arrow(slide, x1, y1, x2, y2, color=BLUE, width=2.2):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = color; line.line.width = Pt(width); line.line.end_arrowhead = True


def nav(slide):
    text(slide, "可信纠偏闭环", 0.24, 0.28, 3.95, 0.56, 25, NAVY, True)
    labels = ["01 作品背景", "02 关键技术", "03 效果演示", "04 总结与展望"]
    x0, w = 4.28, 2.10
    for i, label in enumerate(labels):
        fill = NAVY if i == 1 else PALE_BLUE
        color = WHITE if i == 1 else INK
        box(slide, x0 + i * w, 0, w - 0.015, 0.92, fill, WHITE, False)
        text(slide, label, x0 + i * w, 0.05, w - 0.015, 0.80, 14.8, color, True, PP_ALIGN.CENTER, margin=0)


def sidebar(slide):
    box(slide, 0, 1.64, 2.82, 5.86, PALE_BLUE, PALE_BLUE, False)
    # Folded-corner mark from the reference page.
    tri = slide.shapes.add_shape(MSO_SHAPE.RIGHT_TRIANGLE, Inches(2.14), Inches(1.64), Inches(0.68), Inches(0.68))
    tri.fill.solid(); tri.fill.fore_color.rgb = RGBColor(148, 181, 218); tri.line.fill.background()
    text(slide, "因果验证", 0.28, 2.43, 2.22, 0.42, 21, WHITE, True, PP_ALIGN.CENTER)
    text(slide, "图谱溯源", 0.28, 4.10, 2.22, 0.42, 21, WHITE, True, PP_ALIGN.CENTER)
    box(slide, 0, 5.65, 2.82, 1.85, NAVY, NAVY, False)
    text(slide, "可信恢复", 0.28, 6.30, 2.22, 0.45, 22, WHITE, True, PP_ALIGN.CENTER)


def pill(slide, label, x, y, w, fill, size=10.5):
    box(slide, x, y, w, 0.34, fill, fill, True)
    text(slide, label, x, y + 0.01, w, 0.30, size, WHITE, True, PP_ALIGN.CENTER, margin=0)


def metric(slide, value, label, x, y, w, accent):
    box(slide, x, y, w, 1.00, WHITE, accent, True, 1.4)
    text(slide, value, x + 0.05, y + 0.09, w - 0.10, 0.42, 22, accent, True, PP_ALIGN.CENTER)
    text(slide, label, x + 0.06, y + 0.58, w - 0.12, 0.24, 9.5, INK, True, PP_ALIGN.CENTER)


def step(slide, number, title, body, x, y, w, fill, body_fill):
    box(slide, x, y, w, 1.32, body_fill, fill, True, 1.5)
    box(slide, x, y, 0.52, 1.32, fill, fill, False)
    text(slide, number, x, y + 0.08, 0.52, 0.42, 15, WHITE, True, PP_ALIGN.CENTER, margin=0)
    text(slide, title, x + 0.68, y + 0.14, w - 0.82, 0.32, 14, fill, True)
    text(slide, body, x + 0.68, y + 0.56, w - 0.84, 0.57, 10.3, INK, True)


def main():
    prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb = PALE
    nav(slide); sidebar(slide)

    text(slide, "隔离—多Agent复核—可信重生成", 3.49, 1.42, 7.55, 0.48, 23, INK, True, PP_ALIGN.CENTER)
    rich(slide, [
        ("RAG先隔离污染证据，", INK, False), ("多Agent交叉复核", NAVY, True),
        ("后再重建可信答案。", INK, False),
    ], 3.48, 1.88, 8.80, 0.38, 13.6, PP_ALIGN.CENTER)

    # Three-step story, designed as one continuous evidence-to-answer chain.
    step(slide, "1", "RAG风险识别", "DualRisk检测可疑Chunk\n当前模型验证集F1 94.87%", 3.55, 2.50, 2.58, BLUE, PALE_BLUE)
    arrow(slide, 6.22, 3.16, 6.57, 3.16, NAVY, 3)
    step(slide, "2", "多Agent协同复核", "6个角色检查声明、来源和传播\n降权4个可疑Agent，重建BFT共识", 6.65, 2.50, 3.02, NAVY, RGBColor(235, 241, 250))
    arrow(slide, 9.78, 3.16, 10.13, 3.16, NAVY, 3)
    step(slide, "3", "可信恢复", "重新检索2条独立可信证据\n证据加权重生成并保留审计链", 10.20, 2.50, 2.58, GREEN, PALE_GREEN)

    # The evidence behind the flow.
    box(slide, 3.55, 4.18, 6.40, 1.75, WHITE, LINE, True)
    pill(slide, "多Agent案例实验", 3.82, 4.40, 1.44, NAVY, 9.7)
    text(slide, "5个安全案例全部完成闭环", 5.46, 4.39, 3.90, 0.30, 14.6, INK, True)
    metric(slide, "45.92→86.43", "平均TrustScore", 3.82, 4.98, 1.78, NAVY)
    metric(slide, "+40.51分", "平均提升", 5.80, 4.98, 1.55, GREEN)
    metric(slide, "5 / 5", "闭环完成率", 7.53, 4.98, 1.55, BLUE)
    metric(slide, "1→2", "可信证据数", 9.26, 4.98, 1.55, GREEN)

    box(slide, 10.20, 4.18, 2.58, 1.75, PALE_RED, RGBColor(242, 190, 190), True)
    text(slide, "攻击链被截断", 10.35, 4.39, 2.28, 0.30, 14, RED, True, PP_ALIGN.CENTER)
    rich(slide, [("污染证据", RED, True), (" → ", INK, False), ("伪共识", RED, True), (" → ", INK, False), ("错误动作", RED, True)], 10.36, 4.84, 2.25, 0.28, 9.7, PP_ALIGN.CENTER)
    text(slide, "隔离1条污染Chunk\n回滚受污染Claim", 10.38, 5.24, 2.20, 0.50, 10.3, RED, True, PP_ALIGN.CENTER)

    # Bottom quantitative effect strip.
    box(slide, 3.55, 6.24, 9.23, 0.66, NAVY, NAVY, True)
    text(slide, "模型效果", 3.78, 6.29, 0.95, 0.45, 11.8, WHITE, True, PP_ALIGN.CENTER)
    rich(slide, [("检测F1 ", WHITE, False), ("94.87%", YELLOW, True), ("    AUC ", WHITE, False), ("98.64%", YELLOW, True), ("    可信恢复 ", WHITE, False), ("+40.51分", YELLOW, True)], 4.80, 6.28, 7.54, 0.43, 13.2, PP_ALIGN.CENTER)
    text(slide, "结论：RAG负责发现污染，多Agent负责确认与协同，最终把错误答案恢复为可解释的可信答案。", 3.62, 6.99, 9.05, 0.25, 9.2, MUTED, True, PP_ALIGN.CENTER)

    prs.core_properties.title = "可信纠偏闭环：多Agent与RAG实验数据"
    prs.core_properties.subject = "RAG风险识别、多Agent复核与可信恢复"
    prs.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
