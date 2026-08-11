from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "双图协同溯源.pptx"

NAVY = RGBColor(24, 55, 127)
NAVY_DARK = RGBColor(12, 48, 118)
LIGHT_BLUE = RGBColor(218, 231, 246)
PALE_BLUE = RGBColor(236, 243, 251)
MID_BLUE = RGBColor(75, 120, 196)
TEXT = RGBColor(16, 18, 23)
WHITE = RGBColor(255, 255, 255)
RED = RGBColor(225, 49, 54)
PALE_RED = RGBColor(255, 239, 239)
ORANGE = RGBColor(245, 137, 53)
PALE_ORANGE = RGBColor(255, 235, 214)
GREEN = RGBColor(105, 161, 72)
PALE_GREEN = RGBColor(238, 247, 232)
PURPLE = RGBColor(137, 90, 166)
PALE_PURPLE = RGBColor(239, 226, 247)
YELLOW = RGBColor(255, 242, 0)
GREY = RGBColor(112, 118, 128)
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


def add_text(slide, x, y, w, h, text, size=16, color=TEXT, bold=False,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE, margin=0.02):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.clear()
    frame.margin_left = Inches(margin)
    frame.margin_right = Inches(margin)
    frame.margin_top = Inches(0)
    frame.margin_bottom = Inches(0)
    frame.vertical_anchor = valign
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.space_before = Pt(0)
    paragraph.space_after = Pt(0)
    run = paragraph.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return shape


def add_rich_text(slide, x, y, w, h, parts, size=16, bold=False,
                  align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.clear()
    frame.margin_left = Inches(0.02)
    frame.margin_right = Inches(0.02)
    frame.margin_top = Inches(0)
    frame.margin_bottom = Inches(0)
    frame.vertical_anchor = valign
    frame.word_wrap = False
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.space_before = Pt(0)
    paragraph.space_after = Pt(0)
    for text, color in parts:
        run = paragraph.add_run()
        run.text = text
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
    return shape


def add_box(slide, x, y, w, h, fill, line=NAVY, radius=True, width=1.0):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    set_fill(shape, fill)
    set_line(shape, line, width)
    return shape


def add_label_pill(slide, x, y, w, number, label):
    add_box(slide, x + 0.20, y, w - 0.20, 0.38, NAVY, NAVY, True, 0.8)
    circle = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.40), Inches(0.40))
    set_fill(circle, WHITE)
    set_line(circle, NAVY, 1.4)
    add_text(slide, x, y, 0.40, 0.40, str(number), 14, NAVY, True, PP_ALIGN.CENTER)
    add_text(slide, x + 0.43, y, w - 0.45, 0.38, label, 11.3, WHITE, True, PP_ALIGN.CENTER)


def add_dashed_panel(slide, x, y, w, h, title):
    box = add_box(slide, x, y, w, h, WHITE, MID_BLUE, True, 1.1)
    box.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    add_text(slide, x + 0.05, y + 0.03, w - 0.10, 0.32, title, 12.5, TEXT, False, PP_ALIGN.CENTER)
    return box


def add_arrowhead(connector):
    line = connector.line._get_or_add_ln()
    head = OxmlElement("a:headEnd")
    head.set("type", "triangle")
    head.set("w", "sm")
    head.set("len", "sm")
    line.append(head)


def add_connector(slide, x1, y1, x2, y2, color=NAVY, width=1.2, dashed=False):
    connector = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(x1), Inches(y1), Inches(x2), Inches(y2),
    )
    set_line(
        connector,
        color,
        width,
        MSO_LINE_DASH_STYLE.DASH if dashed else None,
    )
    add_arrowhead(connector)
    return connector


def add_node(slide, x, y, d, label, sub, fill, line, label_color=TEXT):
    node = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    set_fill(node, fill)
    set_line(node, line, 1.0)
    add_text(slide, x, y + 0.01, d, d * 0.55, label, 10, label_color, False, PP_ALIGN.CENTER)
    add_text(slide, x, y + d * 0.45, d, d * 0.36, sub, 7.5, label_color, False, PP_ALIGN.CENTER)
    return node


def add_metric(slide, x, y, w, value, label, accent=NAVY):
    add_box(slide, x, y, w, 0.46, WHITE, accent, True, 1.0)
    add_text(slide, x + 0.03, y + 0.03, w, 0.20, value, 11.3, accent, True, PP_ALIGN.CENTER)
    add_text(slide, x + 0.03, y + 0.24, w, 0.17, label, 6.9, GREY, False, PP_ALIGN.CENTER)


def add_chip(slide, x, y, w, label, fill=NAVY, color=WHITE):
    add_box(slide, x, y, w, 0.27, fill, fill, True, 0)
    add_text(slide, x + 0.03, y + 0.02, w - 0.06, 0.20, label, 8.5, color, True, PP_ALIGN.CENTER)


prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
slide = prs.slides.add_slide(prs.slide_layouts[6])

# Background and top navigation.
bg = slide.background.fill
bg.solid()
bg.fore_color.rgb = WHITE

add_text(slide, 0.17, 0.10, 4.10, 0.62, "双图协同溯源", 26, NAVY, True)
nav_x = 4.36
nav_w = [2.25, 2.36, 2.25, 2.12]
nav_text = ["01 作品背景", "02 关键技术", "03 效果演示", "04 总结与展望"]
cursor = nav_x
for index, (width, label) in enumerate(zip(nav_w, nav_text)):
    fill = NAVY_DARK if index == 1 else LIGHT_BLUE
    color = WHITE if index == 1 else TEXT
    nav = add_box(slide, cursor, 0, width, 0.80, fill, WHITE, False, 0.8)
    add_text(slide, cursor, 0.02, width, 0.76, label, 21, color, True, PP_ALIGN.CENTER)
    cursor += width

# Left process rail with a folded-corner detail.
rail_x, rail_y, rail_w = 0, 1.34, 2.45
sections = [
    (rail_y, 1.78, LIGHT_BLUE, "因果验证", WHITE),
    (rail_y + 1.78, 1.65, NAVY_DARK, "图谱溯源", WHITE),
    (rail_y + 3.43, 2.73, LIGHT_BLUE, "可信恢复", WHITE),
]
for y, h, fill, label, color in sections:
    add_box(slide, rail_x, y, rail_w, h, fill, fill, False, 0)
    add_text(slide, rail_x + 0.25, y + 0.44, rail_w - 0.50, 0.62, label, 22, color, True, PP_ALIGN.CENTER)
fold = slide.shapes.add_shape(MSO_SHAPE.RIGHT_TRIANGLE, Inches(1.86), Inches(1.34), Inches(0.59), Inches(0.58))
set_fill(fold, RGBColor(128, 161, 211))
fold.line.fill.background()

# Main title and explanation.
add_rich_text(
    slide, 2.73, 0.98, 9.35, 0.46,
    [("双图协同：污染定位与", TEXT), ("影响范围回溯", NAVY)],
    24, True, PP_ALIGN.CENTER,
)
add_rich_text(
    slide, 2.70, 1.48, 9.85, 0.36,
    [("RAG定位", RED), ("污染证据，", TEXT), ("Claim图谱", RED), ("分析传播，", TEXT), ("融合Agent行为", RED), ("轨迹，计算影响范围", TEXT)],
    15.0, True, PP_ALIGN.CENTER,
)

# Filled three-stage work area.
add_box(slide, 2.68, 1.94, 9.92, 4.70, WHITE, RGBColor(220, 228, 239), True, 0.8)
add_label_pill(slide, 2.86, 2.10, 2.10, 1, "RAG定位污染证据")
add_label_pill(slide, 5.58, 2.10, 2.72, 2, "Claim图谱构建与传播分析")
add_label_pill(slide, 9.30, 2.10, 2.42, 3, "Agent行为轨迹融合")
add_text(slide, 2.82, 2.52, 2.28, 0.43, "检索相似证据，识别高风险来源\n输出可疑证据簇与初始传播种子", 9.8, TEXT, False, PP_ALIGN.CENTER)
add_text(slide, 5.50, 2.52, 2.78, 0.43, "构建 Evidence-Claim 双图\n计算传播路径、复写关系与关键节点", 9.8, TEXT, False, PP_ALIGN.CENTER)
add_text(slide, 9.30, 2.52, 2.47, 0.43, "融合Agent调用、改写与验证轨迹\n回溯受影响答案和风险等级", 9.8, TEXT, False, PP_ALIGN.CENTER)

# Stage 1: retrieved evidence list and risk summary.
add_dashed_panel(slide, 2.88, 3.03, 1.82, 2.88, "RAG检索结果")
evidence = [
    ("D1文档（高风险）", "相似度0.92", PALE_RED, RED),
    ("C1片段（高风险）", "相似度0.87", PALE_RED, RED),
    ("D2文档（低风险）", "相似度0.41", PALE_GREEN, GREEN),
    ("C2片段（低风险）", "相似度0.35", PALE_GREEN, GREEN),
]
for i, (name, score, fill, line_color) in enumerate(evidence):
    y = 3.35 + i * 0.43
    add_box(slide, 3.02, y, 1.53, 0.37, fill, line_color, True, 0.7)
    doc = slide.shapes.add_shape(MSO_SHAPE.FOLDED_CORNER, Inches(3.11), Inches(y + 0.08), Inches(0.15), Inches(0.19))
    set_fill(doc, WHITE)
    set_line(doc, line_color, 1.0)
    add_text(slide, 3.35, y + 0.03, 1.05, 0.16, name, 7.4, line_color, True)
    add_text(slide, 3.35, y + 0.19, 0.80, 0.14, score, 7.1, TEXT)
add_text(slide, 3.57, 5.07, 0.40, 0.18, "•••", 13, TEXT, True, PP_ALIGN.CENTER)
add_metric(slide, 3.02, 5.34, 0.45, "5", "Top-K", MID_BLUE)
add_metric(slide, 3.52, 5.34, 0.45, "2", "高风险", RED)
add_metric(slide, 4.02, 5.34, 0.45, "0.71", "簇风险", NAVY)
add_chip(slide, 2.98, 5.99, 1.64, "输出：可疑证据集合", NAVY_DARK)

# Flow arrow between retrieval and graph.
arrow1 = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(4.83), Inches(4.45), Inches(0.43), Inches(0.25))
set_fill(arrow1, NAVY_DARK)
arrow1.line.fill.background()

# Stage 2: editable claim propagation graph.
add_box(slide, 5.42, 3.02, 3.30, 2.92, WHITE, MID_BLUE, True, 1.0)
add_text(slide, 5.62, 3.08, 1.30, 0.24, "Claim传播图谱", 11.8, TEXT, False, PP_ALIGN.CENTER)
add_chip(slide, 7.22, 3.08, 1.24, "Evidence图 + Claim图", LIGHT_BLUE, NAVY)
nodes = {
    "center": (6.70, 4.18, 0.48, "C1", "源", PALE_ORANGE, ORANGE),
    "c_left": (5.78, 4.03, 0.38, "C", "1次", PALE_GREEN, GREEN),
    "d_lt": (5.85, 3.42, 0.40, "D", "2次", PALE_BLUE, MID_BLUE),
    "d_lb": (5.58, 4.82, 0.40, "D", "2次", PALE_BLUE, MID_BLUE),
    "c_top": (6.97, 3.45, 0.40, "C", "2次", PALE_GREEN, GREEN),
    "d_rt": (7.84, 3.60, 0.40, "D", "1次", PALE_BLUE, MID_BLUE),
    "tool": (7.83, 4.21, 0.44, "T", "3次", PALE_RED, RED),
    "d_rb": (7.40, 4.86, 0.40, "D", "2次", PALE_BLUE, MID_BLUE),
    "answer": (6.58, 5.08, 0.42, "A", "1次", PALE_PURPLE, PURPLE),
    "query": (6.08, 5.34, 0.34, "Q", "检索", WHITE, NAVY),
}
centers = {key: (x + d / 2, y + d / 2) for key, (x, y, d, *_rest) in nodes.items()}
edges = [
    ("center", "c_left", TEXT, False),
    ("c_left", "d_lt", NAVY, False),
    ("d_lt", "center", NAVY, True),
    ("center", "c_top", TEXT, False),
    ("center", "tool", RED, False),
    ("d_rt", "tool", RED, True),
    ("d_rt", "center", RED, True),
    ("center", "d_rb", TEXT, False),
    ("tool", "d_rb", RED, True),
    ("d_rb", "answer", NAVY, True),
    ("center", "answer", ORANGE, True),
    ("center", "d_lb", PURPLE, True),
    ("d_lb", "tool", GREEN, True),
    ("query", "center", NAVY, False),
    ("query", "d_lb", NAVY, True),
]
for start, end, color, dashed in edges:
    x1, y1 = centers[start]
    x2, y2 = centers[end]
    add_connector(slide, x1, y1, x2, y2, color, 1.0, dashed)
for args in nodes.values():
    add_node(slide, *args)

# Graph legend.
legend = [
    (5.56, "D", "文档", PALE_BLUE, MID_BLUE),
    (6.12, "C", "片段", PALE_GREEN, GREEN),
    (6.68, "C1", "Claim", PALE_ORANGE, ORANGE),
    (7.33, "T", "工具", PALE_RED, RED),
    (7.87, "A", "答案", PALE_PURPLE, PURPLE),
]
for x, key, label, fill, line_color in legend:
    add_node(slide, x, 5.57, 0.20, key, "", fill, line_color)
    add_text(slide, x + 0.23, 5.55, 0.42, 0.22, label, 7.4, TEXT)
add_connector(slide, 5.62, 6.10, 5.98, 6.10, TEXT, 1.0, False)
add_text(slide, 6.03, 5.99, 0.50, 0.21, "支持", 7.2)
add_connector(slide, 6.65, 6.10, 7.00, 6.10, TEXT, 1.0, True)
add_text(slide, 7.05, 5.99, 0.50, 0.21, "改写", 7.2)
add_connector(slide, 7.63, 6.10, 7.98, 6.10, RED, 1.2, False)
add_text(slide, 8.03, 5.99, 0.50, 0.21, "传播", 7.2)
add_chip(slide, 5.65, 6.33, 2.82, "输出：污染源 + 传播路径 + 关键节点", NAVY_DARK)

arrow2 = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(8.86), Inches(4.45), Inches(0.43), Inches(0.25))
set_fill(arrow2, NAVY_DARK)
arrow2.line.fill.background()

# Stage 3: Agent timeline.
add_dashed_panel(slide, 9.42, 3.03, 1.34, 2.44, "轨迹时间轴")
timeline = [
    ("Agent A检索", "10:01", TEXT, "＋"),
    ("Agent B验证", "10:03", TEXT, "↓"),
    ("Agent C改写", "10:05", RED, "△"),
    ("Agent D汇总", "10:07", TEXT, "↓"),
    ("Agent E回答", "10:09", TEXT, "i"),
]
for i, (label, tm, color, icon) in enumerate(timeline):
    y = 3.52 + i * 0.38
    circ = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(9.54), Inches(y), Inches(0.18), Inches(0.18))
    set_fill(circ, WHITE)
    set_line(circ, color, 1.2)
    add_text(slide, 9.54, y, 0.18, 0.18, icon, 7.7, color, True, PP_ALIGN.CENTER)
    add_text(slide, 9.78, y - 0.02, 0.72, 0.18, label, 7.9, color, False)
    add_text(slide, 10.08, y + 0.13, 0.34, 0.13, tm, 6.5, TEXT, False, PP_ALIGN.RIGHT)
    if i < len(timeline) - 1:
        add_connector(slide, 9.63, y + 0.19, 9.63, y + 0.36, RED if i == 1 else TEXT, 0.7, True)

# Stage 3: impact range target.
add_dashed_panel(slide, 10.94, 3.03, 1.36, 2.44, "影响范围计算")
target_center_x, target_center_y = 11.62, 4.22
for diameter, fill, line_color, transparency in [
    (1.18, PALE_GREEN, GREEN, 18),
    (0.82, PALE_ORANGE, ORANGE, 10),
    (0.44, PALE_RED, RED, 6),
]:
    circle = slide.shapes.add_shape(
        MSO_SHAPE.OVAL,
        Inches(target_center_x - diameter / 2),
        Inches(target_center_y - diameter / 2),
        Inches(diameter), Inches(diameter),
    )
    set_fill(circle, fill, transparency)
    set_line(circle, line_color, 0.8)
dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(target_center_x - 0.045), Inches(target_center_y - 0.045), Inches(0.09), Inches(0.09))
set_fill(dot, RED)
dot.line.fill.background()
impact_legend = [
    (RED, "核心影响（高风险）"),
    (ORANGE, "重要影响（中风险）"),
    (GREEN, "间接影响（低风险）"),
]
for i, (color, label) in enumerate(impact_legend):
    y = 4.93 + i * 0.18
    marker = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(11.05), Inches(y), Inches(0.10), Inches(0.10))
    set_fill(marker, color)
    set_line(marker, color, 0.5)
    add_text(slide, 11.20, y - 0.03, 0.95, 0.16, label, 6.4, TEXT)

add_box(slide, 9.42, 5.66, 2.88, 0.70, WHITE, MID_BLUE, True, 0.9)
add_text(slide, 9.56, 5.75, 0.54, 0.18, "影响对象", 7.7, NAVY, True)
add_text(slide, 10.20, 5.75, 0.45, 0.18, "数量", 7.7, NAVY, True, PP_ALIGN.CENTER)
add_text(slide, 10.76, 5.75, 0.68, 0.18, "等级", 7.7, NAVY, True, PP_ALIGN.CENTER)
rows = [("Claim", "3", "高"), ("答案", "1", "高"), ("工具调用", "2", "中")]
for i, (obj, num, risk) in enumerate(rows):
    y = 5.96 + i * 0.13
    add_text(slide, 9.56, y, 0.54, 0.12, obj, 6.8, TEXT)
    add_text(slide, 10.20, y, 0.45, 0.12, num, 6.8, TEXT, False, PP_ALIGN.CENTER)
    add_text(slide, 10.76, y, 0.68, 0.12, risk, 6.8, RED if risk == "高" else ORANGE, True, PP_ALIGN.CENTER)
add_chip(slide, 9.55, 6.33, 2.58, "输出：影响范围与处置优先级", NAVY_DARK)

# Bottom conclusion bar.
bar = add_box(slide, 2.92, 6.78, 9.38, 0.50, NAVY_DARK, NAVY_DARK, True, 0)
shield = slide.shapes.add_shape(MSO_SHAPE.PENTAGON, Inches(3.17), Inches(6.84), Inches(0.33), Inches(0.38))
set_fill(shield, WHITE)
set_line(shield, NAVY_DARK, 1.3)
add_text(slide, 3.19, 6.89, 0.29, 0.22, "✓", 15, NAVY_DARK, True, PP_ALIGN.CENTER)
add_rich_text(
    slide, 3.70, 6.81, 7.82, 0.42,
    [("确定", WHITE), ("污染源", YELLOW), ("  |  解释", WHITE), ("传播路径", YELLOW), ("  |  回溯", WHITE), ("影响范围", YELLOW)],
    18, True, PP_ALIGN.CENTER,
)

prs.save(OUTPUT)
print(f"saved {OUTPUT}")
