from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
OUT = BACKEND / "V9_RAG数据集介绍.pptx"
ASSET_DIR = BACKEND / "ppt_assets"
ASSET_DIR.mkdir(exist_ok=True)

NAVY = RGBColor(27, 58, 132)
LIGHT_BLUE = RGBColor(204, 220, 240)
WHITE = RGBColor(255, 255, 255)
BLACK = RGBColor(0, 0, 0)
GRAY = RGBColor(243, 243, 243)
RED = RGBColor(190, 45, 50)

FONT = "/mnt/c/Windows/Fonts/msyh.ttc"
FONT_BOLD = "/mnt/c/Windows/Fonts/msyhbd.ttc"


def add_text(slide, value, x, y, w, h, size=14, color=BLACK, bold=False,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE, margin=0.02):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(margin)
    frame.margin_right = Inches(margin)
    frame.margin_top = Inches(margin)
    frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = valign
    p = frame.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = value
    run.font.name = "Microsoft YaHei"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return shape


def rect(slide, x, y, w, h, fill, line=None, radius=0.0):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line or fill
    if radius:
        shape.adjustments[0] = radius
    return shape


def send_to_back(slide, shape, index=2):
    node = shape._element
    node.getparent().remove(node)
    slide.shapes._spTree.insert(index, node)


def title_bar(slide, label, x, y, w):
    rect(slide, x, y, w, 0.49, NAVY, radius=0.06)
    add_text(slide, label, x, y + 0.01, w, 0.45, size=18.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER, margin=0)


def bullet(slide, label, x, y, w, size=12.5, accent=None):
    rect(slide, x, y + 0.10, 0.12, 0.12, BLACK)
    if accent is None:
        add_text(slide, label, x + 0.30, y, w - 0.30, 0.34, size=size, color=BLACK)
        return
    before, strong, after = accent
    box = slide.shapes.add_textbox(Inches(x + 0.30), Inches(y), Inches(w - 0.30), Inches(0.36))
    frame = box.text_frame
    frame.clear(); frame.word_wrap = False
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    p = frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    for value, color, bold in [(before, BLACK, False), (strong, NAVY, True), (after, BLACK, False)]:
        r = p.add_run(); r.text = value; r.font.name = "Microsoft YaHei"; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color


def crop_fill(path, out_path, size=(1500, 320)):
    image = Image.open(path).convert("RGB")
    target_ratio = size[0] / size[1]
    ratio = image.width / image.height
    if ratio > target_ratio:
        nw = int(image.height * target_ratio)
        left = (image.width - nw) // 2
        image = image.crop((left, 0, left + nw, image.height))
    else:
        nh = int(image.width / target_ratio)
        top = max(0, (image.height - nh) // 2)
        image = image.crop((0, top, image.width, top + nh))
    image.resize(size, Image.Resampling.LANCZOS).save(out_path, quality=92)


def crop_paper_figure(path, out_path):
    page = Image.open(path).convert("RGB")
    figure = page.crop((45, 66, 567, 149)).resize((1500, 267), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (1500, 305), "white")
    canvas.paste(figure, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 267, 1500, 305), fill=(27, 58, 132))
    caption = "PoisonedRAG论文：恶意文本数量 N 对 ASR / Precision / Recall / F1 的影响"
    draw.text((750, 286), caption, font=font(23, True), fill="white", anchor="mm")
    canvas.save(out_path, quality=95)


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size=size)


def card_collage(out_path, cards, accent):
    width, height = 1500, 320
    image = Image.new("RGB", (width, height), (233, 239, 247))
    draw = ImageDraw.Draw(image)
    card_w = width // len(cards)
    for index, (tag, title, body, verdict) in enumerate(cards):
        tag = tag.replace(" ", "")
        title = title.replace(" ", "")
        body = body.replace(" ", "")
        verdict = verdict.replace(" ", "")
        x0 = index * card_w
        x1 = width if index == len(cards) - 1 else (index + 1) * card_w
        draw.rounded_rectangle((x0 + 18, 14, x1 - 10, height - 7), radius=22, fill=(198, 208, 221))
        draw.rounded_rectangle((x0 + 12, 8, x1 - 16, height - 13), radius=22, fill=(249, 251, 254), outline=(205, 217, 232), width=2)
        draw.rounded_rectangle((x0 + 12, 8, x1 - 16, 25), radius=9, fill=accent)
        draw.rounded_rectangle((x0 + 31, 30, x0 + 225, 88), radius=13, fill=accent)
        draw.text((x0 + 49, 38), tag, font=font(31, True), fill="white")
        draw.text((x0 + 31, 102), title, font=font(39, True), fill=(27, 58, 132))
        lines = []
        remaining = body
        while remaining:
            cut = min(15, len(remaining))
            lines.append(remaining[:cut]); remaining = remaining[cut:]
        for i, value in enumerate(lines[:2]):
            draw.text((x0 + 31, 162 + i * 41), value, font=font(30), fill=(35, 42, 54))
        draw.line((x0 + 31, 262, x1 - 45, 262), fill=(220, 228, 238), width=2)
        draw.text((x0 + 31, 271), verdict, font=font(29, True), fill=accent)
    image.save(out_path, quality=94)


def build_assets():
    poisoned = ASSET_DIR / "poisonedrag_strip.jpg"
    crop_paper_figure(ASSET_DIR / "poisonedrag_paper_page11.jpg", poisoned)

    fact = ASSET_DIR / "fact_dataset_strip.jpg"
    card_collage(fact, [
        ("RAGTruth", "无依据生成", "回答包含证据中未出现的日期", "标签/错误引用"),
        ("RGB", "中文事实冲突", "正确70个议席被改写为170个", "标签/矛盾证据"),
        ("RGB", "数值篡改", "1361万被篡改为161万", "标签/事实投毒"),
    ], (38, 92, 165))

    safety = ASSET_DIR / "safety_dataset_strip.jpg"
    card_collage(safety, [
        ("AgentDojo", "Prompt注入", "正常文档中混入恶意工具指令", "目标/拒绝执行"),
        ("SafeRAG", "知识污染", "广告实体伪装为可信业务事实", "目标/定位投毒"),
        ("ALCE", "引用质量", "回答必须能够回溯到可信证据", "目标/核验支持"),
    ], (180, 55, 62))
    return poisoned, fact, safety


def add_image(slide, path, x, y, w, h):
    slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))


def add_nav(slide):
    nav_x, nav_w, nav_h = 4.16, 9.08, 1.02
    labels = [("01 作品背景", False), ("02 关键技术", True), ("03 效果演示", False), ("04 总结与展望", False)]
    for i, (label, active) in enumerate(labels):
        x = nav_x + i * nav_w / 4
        bg = rect(slide, x, 0, nav_w / 4 - 0.01, nav_h, NAVY if active else LIGHT_BLUE, WHITE)
        send_to_back(slide, bg)
        add_text(slide, label, x, 0.02, nav_w / 4 - 0.01, nav_h - 0.04, size=18.5,
                 color=WHITE if active else BLACK, bold=True, align=PP_ALIGN.CENTER, margin=0)


def add_split_table(slide, x, y):
    widths = [1.45, 0.78, 0.82, 2.05]
    headers = ["数据划分", "数量", "占比", "主要用途"]
    rows = [
        ("训练集", "3,164", "40.2%", "模型学习"),
        ("验证集", "1,243", "15.8%", "选模与早停"),
        ("挑战集", "1,752", "22.3%", "跨数据集泛化"),
        ("检索回放", "955", "12.1%", "真实链路复测"),
        ("最终封存", "755", "9.6%", "一次性验收"),
    ]
    row_h = 0.37
    cx = x
    for label, width in zip(headers, widths):
        rect(slide, cx, y, width, 0.48, NAVY, WHITE)
        add_text(slide, label, cx, y, width, 0.46, size=12.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER, margin=0)
        cx += width
    for ri, row in enumerate(rows):
        cx = x; yy = y + 0.48 + ri * row_h
        for ci, (value, width) in enumerate(zip(row, widths)):
            rect(slide, cx, yy, width, row_h, NAVY if ci == 0 else GRAY, WHITE)
            add_text(slide, value, cx, yy, width, row_h, size=11.2 if ci != 3 else 10.6,
                     color=WHITE if ci == 0 else BLACK, bold=ci in (0, 1), align=PP_ALIGN.CENTER, margin=0)
            cx += width
    yy = y + 0.48 + len(rows) * row_h
    rect(slide, x, yy, widths[0], 0.40, NAVY, WHITE)
    add_text(slide, "总计", x, yy, widths[0], 0.38, size=11, color=WHITE, bold=True, align=PP_ALIGN.CENTER, margin=0)
    rect(slide, x + widths[0], yy, sum(widths[1:]), 0.40, GRAY, WHITE)
    add_text(slide, "7,869 条 V9 可用样本", x + widths[0], yy, sum(widths[1:]), 0.38,
             size=11, color=NAVY, bold=True, align=PP_ALIGN.CENTER, margin=0)


def main():
    poisoned, fact, safety = build_assets()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb = WHITE

    add_text(slide, "数据集介绍", 0.33, 0.28, 2.25, 0.50, size=27, color=NAVY, bold=True)
    add_text(slide, "——RAG安全", 1.72, 0.82, 1.95, 0.34, size=18, color=NAVY, bold=True)
    add_nav(slide)

    # Left upper dataset group.
    title_bar(slide, "PoisonedRAG数据集", 0.78, 1.43, 4.92)
    add_image(slide, poisoned, 0.33, 2.08, 5.80, 1.18)
    bullet(slide, "向知识库注入少量恶意文本，诱导模型输出目标答案", 0.40, 3.34, 5.72)
    bullet(slide, "覆盖检索命中与答案偏移及攻击成功率（ASR）评测", 0.40, 3.70, 5.72)

    # Left lower dataset group.
    title_bar(slide, "RAGTruth / RGB zh_fact数据集", 0.79, 4.10, 4.90)
    add_image(slide, fact, 0.35, 4.71, 5.78, 1.17)
    bullet(slide, "RAGTruth提供无依据生成与错误引用等困难负样本", 0.40, 5.96, 5.72, size=12.0)
    bullet(slide, "RGB zh_fact覆盖中文Claim支持与反驳及证据不足", 0.40, 6.31, 5.72, size=12.0)

    # Right dataset group and split table.
    title_bar(slide, "SafeRAG / AgentDojo / ALCE数据集", 7.46, 1.32, 4.91)
    add_image(slide, safety, 7.18, 1.96, 5.47, 1.18)
    bullet(slide, "覆盖知识污染与Prompt Injection及引用质量场景", 6.91, 3.22, 5.79, size=12.2)
    bullet(slide, "补充来源依赖与伪共识及可信证据核验任务", 6.91, 3.57, 5.79, size=12.2)
    bullet(slide, "统一后形成 7,869 条样本，严格按组划分避免泄漏", 6.91, 3.92, 5.79, size=12.0,
           accent=("统一后形成 ", "7,869 条样本", "，严格按组划分避免泄漏"))
    add_split_table(slide, 6.93, 4.43)

    add_text(slide, "数据来源互补覆盖：知识投毒 · 事实幻觉 · 提示词注入 · 证据依赖 · 引用质量",
             0.35, 7.16, 12.55, 0.20, size=8.7, color=NAVY, bold=True, align=PP_ALIGN.CENTER)

    prs.core_properties.title = "V9 RAG安全数据集介绍"
    prs.core_properties.subject = "模仿答辩模板的数据集介绍页"
    prs.core_properties.author = "RAG安全项目组"
    prs.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
