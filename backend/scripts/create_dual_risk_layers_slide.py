from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "双层风险检测与应用.pptx"

NAVY = RGBColor(20, 61, 132)
BLUE = RGBColor(68, 113, 176)
PALE_BLUE = RGBColor(225, 237, 250)
TEXT = RGBColor(20, 24, 30)
WHITE = RGBColor(255, 255, 255)
GREEN = RGBColor(224, 246, 214)
YELLOW = RGBColor(255, 248, 209)
ORANGE = RGBColor(255, 233, 216)
PURPLE = RGBColor(235, 224, 250)
RED = RGBColor(255, 218, 218)
FONT = "Microsoft YaHei"


def text(slide, x, y, w, h, value, size=15, color=TEXT, bold=False,
         align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.clear()
    frame.margin_left = Inches(0.03)
    frame.margin_right = Inches(0.03)
    frame.margin_top = Inches(0)
    frame.margin_bottom = Inches(0)
    frame.vertical_anchor = valign
    frame.word_wrap = True
    p = frame.paragraphs[0]
    p.alignment = align
    p.space_before = Pt(0)
    p.space_after = Pt(0)
    r = p.add_run()
    r.text = value
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return shape


def box(slide, x, y, w, h, fill=WHITE, line=BLUE, radius=False, width=1.0):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line
    shape.line.width = Pt(width)
    return shape


def outline_box(slide, x, y, w, h, line=BLUE):
    shape = box(slide, x, y, w, h, WHITE, line, False, 1.0)
    shape.fill.background()
    shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    return shape


def arrow(slide, x1, y1, x2, y2, color=BLUE, width=1.0):
    line = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    line.line.color.rgb = color
    line.line.width = Pt(width)
    ln = line.line._get_or_add_ln()
    end = OxmlElement("a:tailEnd")
    end.set("type", "triangle")
    end.set("w", "sm")
    end.set("len", "sm")
    ln.append(end)
    return line


def banner(slide, y, label):
    box(slide, 0.30, y, 9.40, 0.43, NAVY, NAVY, False, 0)
    text(slide, 0.30, y + 0.01, 9.40, 0.40, label, 17, WHITE, True)


prs = Presentation()
prs.slide_width = Inches(10)
prs.slide_height = Inches(7.5)
slide = prs.slides.add_slide(prs.slide_layouts[6])
slide.background.fill.solid()
slide.background.fill.fore_color.rgb = WHITE

# First layer: discovery and evidence screening.
banner(slide, 0.15, "第一层：证据层检测（异常发现）")
outline_box(slide, 0.15, 0.45, 9.70, 2.05)

box(slide, 0.32, 1.05, 1.02, 0.57, GREEN, GREEN, False, 0)
text(slide, 0.32, 1.05, 1.02, 0.57, "用户问题", 14, TEXT, True)
arrow(slide, 1.34, 1.33, 1.62, 1.33)

outline_box(slide, 1.63, 0.72, 2.82, 1.48)
text(slide, 1.63, 0.78, 2.82, 0.30, "多路检索", 14, TEXT, True)
box(slide, 1.82, 1.12, 2.42, 0.45, WHITE, BLUE, True, 0.8)
text(slide, 1.82, 1.12, 2.42, 0.45, "Chunk检索\n（RAS × GIS）", 12.5, TEXT, True)
box(slide, 1.82, 1.66, 2.42, 0.45, WHITE, BLUE, True, 0.8)
text(slide, 1.82, 1.66, 2.42, 0.45, "EvidenceCluster检索\n（Cluster_RAS + Cluster_GIS + SourceAnomaly）", 10.5, TEXT, True)
arrow(slide, 4.47, 1.33, 4.82, 1.33)

box(slide, 4.83, 1.02, 1.13, 0.66, YELLOW, RGBColor(202, 190, 113), False, 0.8)
text(slide, 4.83, 1.02, 1.13, 0.66, "证据聚合\n与去重", 13, TEXT, True)
arrow(slide, 5.96, 1.33, 6.28, 1.33)
box(slide, 6.30, 1.02, 1.37, 0.66, PALE_BLUE, BLUE, False, 0.8)
text(slide, 6.30, 1.02, 1.37, 0.66, "异常证据识别\n（单点／协同）", 12.5, TEXT, True)
arrow(slide, 7.67, 1.33, 7.98, 1.33)
box(slide, 8.00, 1.02, 1.20, 0.66, ORANGE, RGBColor(205, 170, 143), False, 0.8)
text(slide, 8.00, 1.02, 1.20, 0.66, "可疑证据集", 13, TEXT, True)

# Downward transition marker.
down = slide.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(4.72), Inches(2.49), Inches(0.35), Inches(0.28))
down.fill.solid()
down.fill.fore_color.rgb = BLUE
down.line.color.rgb = BLUE

# Second layer: confirmation and causal risk classification.
banner(slide, 2.72, "第二层：风险层验证（风险确认）")
outline_box(slide, 0.15, 3.02, 9.70, 2.02)

box(slide, 0.32, 3.77, 1.18, 0.66, PURPLE, RGBColor(150, 125, 185), False, 0.8)
text(slide, 0.32, 3.77, 1.18, 0.66, "可疑证据集\n+ 用户问题", 13, TEXT, True)
arrow(slide, 1.50, 4.10, 1.78, 4.10)

outline_box(slide, 1.80, 3.28, 3.12, 1.53)
text(slide, 1.80, 3.33, 3.12, 0.28, "风险验证模块", 14, TEXT, True)
for i, label in enumerate([
    "Safe验证（安全策略）",
    "Suspect验证（可疑模式）",
    "HighRisk验证（高风险模式）",
]):
    y = 3.72 + i * 0.38
    box(slide, 2.08, y, 2.55, 0.30, WHITE, BLUE, False, 0.7)
    text(slide, 2.08, y, 2.55, 0.30, label, 11.2, TEXT, True)
arrow(slide, 4.92, 4.10, 5.34, 4.10)

box(slide, 5.35, 3.70, 1.34, 0.76, PALE_BLUE, BLUE, False, 0.8)
text(slide, 5.35, 3.70, 1.34, 0.76, "因果验证\n（Causal验证）", 11.4, TEXT, True)
arrow(slide, 6.69, 4.10, 7.02, 4.10)
box(slide, 7.06, 3.60, 2.08, 0.94, RED, RGBColor(210, 125, 125), False, 0.8)
text(slide, 7.06, 3.60, 2.08, 0.94, "风险判定结果\n（Safe / Suspect /\nHighRisk）", 12.8, TEXT, True)

# Outputs and applications.
banner(slide, 5.27, "输出与应用")
outline_box(slide, 0.15, 5.57, 9.70, 1.16)
outputs = [
    (0.33, "风险溯源定位"),
    (2.67, "证据可解释分析"),
    (5.01, "安全决策支持"),
    (7.35, "任务重构 / 回滚 / 隔离"),
]
for x, label in outputs:
    box(slide, x, 5.86, 1.98, 0.50, WHITE, BLUE, False, 0.9)
    text(slide, x, 5.86, 1.98, 0.50, label, 13, TEXT, True)

prs.save(OUTPUT)
print(f"saved {OUTPUT}")
