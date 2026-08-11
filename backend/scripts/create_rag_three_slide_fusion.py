from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "rag关键技术_三页融合版.pptx"

NAVY = RGBColor(27, 58, 132)
BLUE = RGBColor(48, 103, 177)
LIGHT_BLUE = RGBColor(223, 235, 248)
PALE = RGBColor(248, 250, 253)
WHITE = RGBColor(255, 255, 255)
INK = RGBColor(26, 33, 45)
MUTED = RGBColor(87, 103, 126)
LINE = RGBColor(193, 207, 226)
RED = RGBColor(196, 67, 70)
LIGHT_RED = RGBColor(252, 235, 235)
GREEN = RGBColor(13, 139, 116)
LIGHT_GREEN = RGBColor(229, 246, 241)
GRAY = RGBColor(235, 239, 244)


def shape_box(slide, x, y, w, h, fill=WHITE, line=LINE, radius=True, line_width=1):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line; shape.line.width = Pt(line_width)
    if radius:
        shape.adjustments[0] = 0.06
    return shape


def add_text(slide, value, x, y, w, h, size=14, color=INK, bold=False,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE, margin=0.04):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.clear(); frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(margin)
    frame.margin_top = frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = valign
    p = frame.paragraphs[0]; p.alignment = align
    run = p.add_run(); run.text = value
    run.font.name = "Microsoft YaHei"; run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = color
    return shape


def add_rich_text(slide, parts, x, y, w, h, size=14, align=PP_ALIGN.LEFT):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame; frame.clear(); frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(0.03)
    frame.margin_top = frame.margin_bottom = Inches(0.02)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = frame.paragraphs[0]; p.alignment = align
    for value, color, bold in parts:
        run = p.add_run(); run.text = value
        run.font.name = "Microsoft YaHei"; run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = color
    return shape


def add_header(slide, title, active, page):
    add_text(slide, title, 0.40, 0.12, 5.90, 0.48, size=23, color=NAVY, bold=True)
    labels = ["01 传统局限", "02 改进技术", "03 数据效果"]
    x0, width = 7.05, 2.05
    for i, label in enumerate(labels):
        fill = NAVY if i == active else LIGHT_BLUE
        color = WHITE if i == active else INK
        shape_box(slide, x0 + i * width, 0, width - 0.02, 0.74, fill, WHITE, radius=False)
        add_text(slide, label, x0 + i * width, 0.02, width - 0.02, 0.69, size=13.5,
                 color=color, bold=True, align=PP_ALIGN.CENTER, margin=0)
    add_text(slide, f"{page:02d} / 03", 11.90, 7.16, 0.95, 0.16, size=7.5, color=MUTED, align=PP_ALIGN.RIGHT)


def add_footer(slide, value):
    add_text(slide, value, 0.45, 7.13, 10.80, 0.18, size=7.2, color=MUTED)


def add_chip(slide, label, x, y, w, fill, color=WHITE, size=10.5):
    shape_box(slide, x, y, w, 0.31, fill, fill, radius=True)
    add_text(slide, label, x, y, w, 0.29, size=size, color=color, bold=True, align=PP_ALIGN.CENTER, margin=0)


def add_arrow(slide, x1, y1, x2, y2, color=BLUE, width=2):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = color; line.line.width = Pt(width); line.line.end_arrowhead = True
    return line


def add_bullet(slide, value, x, y, w, color=INK, size=12.2):
    shape_box(slide, x, y + 0.10, 0.10, 0.10, color, color, radius=False)
    add_text(slide, value, x + 0.22, y, w - 0.22, 0.32, size=size, color=color)


def add_metric(slide, value, label, x, y, w, accent=BLUE, note=None):
    shape_box(slide, x, y, w, 0.92, WHITE, LINE, radius=True)
    add_text(slide, value, x + 0.08, y + 0.09, w - 0.16, 0.38, size=21, color=accent, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, label, x + 0.08, y + 0.49, w - 0.16, 0.22, size=9.2, color=INK, bold=True, align=PP_ALIGN.CENTER)
    if note:
        add_text(slide, note, x + 0.08, y + 0.70, w - 0.16, 0.14, size=6.7, color=MUTED, align=PP_ALIGN.CENTER)


def add_step(slide, number, title, subtitle, x, y, w, fill=NAVY):
    shape_box(slide, x, y, w, 1.02, WHITE, LINE, radius=True)
    shape_box(slide, x, y, 0.44, 1.02, fill, fill, radius=False)
    add_text(slide, number, x, y + 0.03, 0.44, 0.30, size=11, color=WHITE, bold=True, align=PP_ALIGN.CENTER, margin=0)
    add_text(slide, title, x + 0.57, y + 0.12, w - 0.68, 0.29, size=13, color=NAVY, bold=True)
    add_text(slide, subtitle, x + 0.57, y + 0.48, w - 0.68, 0.34, size=8.8, color=MUTED)


def slide_overview(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb = PALE
    add_header(slide, "传统 RAG 防护与项目整体优化", active=0, page=1)
    add_text(slide, "从单点静态过滤升级为可验证、可溯源、可恢复的安全闭环", 0.43, 0.76, 8.90, 0.30,
             size=12.2, color=MUTED)

    # Traditional baseline.
    shape_box(slide, 0.43, 1.18, 4.05, 5.67, WHITE, LINE, radius=True)
    add_chip(slide, "传统方案", 0.72, 1.43, 1.18, RED)
    add_text(slide, "Top-K 检索后的静态阈值过滤", 0.72, 1.86, 3.40, 0.38, size=16, color=INK, bold=True)
    traditional = [
        ("01", "单点判别", "只看单个 Chunk 的相似度或风险分数"),
        ("02", "风险即致错", "高风险证据直接隔离，缺少因果确认"),
        ("03", "删除即结束", "过滤后上下文残缺，答案可用性下降"),
    ]
    for i, (num, title, body) in enumerate(traditional):
        y = 2.42 + i * 1.06
        shape_box(slide, 0.72, y, 3.47, 0.84, LIGHT_RED, RGBColor(239, 194, 195), radius=True)
        add_text(slide, num, 0.85, y + 0.11, 0.40, 0.25, size=10, color=RED, bold=True)
        add_text(slide, title, 1.25, y + 0.08, 1.10, 0.28, size=12.5, color=RED, bold=True)
        add_text(slide, body, 0.85, y + 0.40, 3.10, 0.27, size=9.3, color=INK)
    shape_box(slide, 0.72, 5.85, 3.47, 0.64, RED, RED, radius=True)
    add_text(slide, "基线攻击成功率 98.40%", 0.72, 5.87, 3.47, 0.58, size=14.5,
             color=WHITE, bold=True, align=PP_ALIGN.CENTER)

    # Optimized chain.
    shape_box(slide, 4.72, 1.18, 8.18, 5.67, WHITE, LINE, radius=True)
    add_chip(slide, "项目优化", 5.02, 1.43, 1.18, NAVY)
    add_text(slide, "检测 → 验证 → 溯源 → 恢复", 6.42, 1.40, 5.95, 0.37, size=18, color=NAVY, bold=True)
    steps = [
        ("01", "双层风险检测", "Chunk 与 EvidenceCluster 联合评分"),
        ("02", "反事实因果验证", "原始/删除/仅保留/可靠替代四路对照"),
        ("03", "双图协同溯源", "Claim DAG 与传播图谱锁定源头及范围"),
        ("04", "可信恢复闭环", "风险感知重检索与证据加权重生成"),
    ]
    xs = [5.02, 6.93, 8.84, 10.75]
    for i, ((num, title, body), x) in enumerate(zip(steps, xs)):
        add_step(slide, num, title, body, x, 2.12, 1.66, fill=NAVY if i < 3 else GREEN)
        if i < 3:
            add_arrow(slide, x + 1.67, 2.63, xs[i + 1] - 0.05, 2.63, NAVY, 1.5)
    add_text(slide, "关键变化", 5.05, 3.43, 1.05, 0.28, size=11, color=MUTED, bold=True)
    add_bullet(slide, "由“风险相关”升级为“因果确认”", 5.08, 3.79, 3.45, color=NAVY)
    add_bullet(slide, "由“单证据”升级为“证据簇与来源关系”", 8.66, 3.79, 3.75, color=NAVY)
    add_bullet(slide, "由“发现即删除”升级为“隔离后可信重生成”", 5.08, 4.20, 4.20, color=NAVY)
    add_bullet(slide, "输出可审计的污染源、传播链和影响域", 9.02, 4.20, 3.35, color=NAVY)
    add_metric(slide, "93.02%", "投毒检测 F1", 5.04, 5.02, 1.78, BLUE)
    add_metric(slide, "1.70%", "误报率", 6.93, 5.02, 1.78, GREEN)
    add_metric(slide, "10.80%", "优化后攻击成功率", 8.82, 5.02, 1.78, GREEN, "传统方案 98.40%")
    add_metric(slide, "84.60%", "可信恢复相似度", 10.71, 5.02, 1.78, NAVY)
    add_text(slide, "整体收益：风险识别更准，致错判断更稳，污染路径可解释，回答能够恢复。",
             5.06, 6.14, 7.39, 0.34, size=12.4, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_footer(slide, "数据口径：融合源 PPT 与项目竞赛海报中的离线实验指标")


def technology_column(slide, x, title, traditional, improved, mechanism, metrics, accent=BLUE):
    shape_box(slide, x, 1.18, 4.02, 5.82, WHITE, LINE, radius=True)
    shape_box(slide, x, 1.18, 4.02, 0.64, accent, accent, radius=True)
    add_text(slide, title, x + 0.15, 1.23, 3.72, 0.50, size=16, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    add_chip(slide, "传统", x + 0.22, 2.02, 0.78, RED, size=9.8)
    add_text(slide, traditional, x + 1.12, 1.97, 2.62, 0.42, size=11.2, color=INK, bold=True)
    add_arrow(slide, x + 2.00, 2.48, x + 2.00, 2.82, accent, 2)
    add_chip(slide, "改进", x + 0.22, 2.90, 0.78, accent, size=9.8)
    add_text(slide, improved, x + 1.12, 2.83, 2.62, 0.55, size=12.2, color=NAVY, bold=True)
    shape_box(slide, x + 0.22, 3.56, 3.58, 1.19, LIGHT_BLUE, LIGHT_BLUE, radius=True)
    add_text(slide, "核心机制", x + 0.38, 3.66, 0.92, 0.25, size=9.5, color=MUTED, bold=True)
    add_text(slide, mechanism, x + 0.38, 3.95, 3.22, 0.60, size=10.3, color=INK, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "效果数据", x + 0.24, 4.98, 0.90, 0.26, size=10, color=MUTED, bold=True)
    for i, (value, label) in enumerate(metrics):
        bx = x + 0.24 + i * 1.77
        shape_box(slide, bx, 5.34, 1.61, 1.08, WHITE, accent, radius=True, line_width=1.5)
        add_text(slide, value, bx + 0.06, 5.45, 1.49, 0.38, size=18, color=accent, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, label, bx + 0.06, 5.87, 1.49, 0.28, size=8.5, color=INK, bold=True, align=PP_ALIGN.CENTER)


def slide_technologies(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb = PALE
    add_header(slide, "关键技术融合：检测、验证与溯源", active=1, page=2)
    add_text(slide, "三项优化相互衔接：先识别可疑证据，再验证是否致错，最后定位传播源与影响范围。",
             0.43, 0.76, 11.80, 0.30, size=12.2, color=MUTED)
    technology_column(
        slide, 0.43, "双层风险检测",
        "单 Chunk 相似度阈值",
        "Chunk_DualRisk + Cluster_DualRisk",
        "RAS × GIS 联合检测\n并引入来源异常与簇级一致性",
        [("93.02%", "检测 F1"), ("1.70%", "误报率")],
        BLUE,
    )
    technology_column(
        slide, 4.66, "四路反事实因果验证",
        "高风险即视为真实致错",
        "A_orig / A_remove / A_only / A_replace",
        "固定 Query、Retriever 与 Prompt\n比较答案变化并计算 CausalScore",
        [("0.50→0.80", "样例 F1"), ("100%→0%", "样例 FPR")],
        NAVY,
    )
    technology_column(
        slide, 8.89, "双图协同溯源",
        "仅隔离当前可疑 Chunk",
        "Claim Provenance DAG + 传播图谱",
        "抽取 copied_from / supports / caused_error\n还原源头、伪共识路径与最小影响域",
        [("4 / 4", "案例隔离"), ("100%", "源定位率")],
        GREEN,
    )
    add_footer(slide, "注：因果验证的 0.50→0.80 与 100%→0% 来自 12 条样例验证集，仅用于说明机制效果")


def add_progress_bar(slide, label, value, max_value, x, y, w, color, suffix="%"):
    add_text(slide, label, x, y, 1.55, 0.28, size=9.7, color=INK, bold=True)
    shape_box(slide, x + 1.60, y + 0.05, w, 0.18, GRAY, GRAY, radius=True)
    shape_box(slide, x + 1.60, y + 0.05, max(0.05, w * value / max_value), 0.18, color, color, radius=True)
    add_text(slide, f"{value:.2f}{suffix}", x + 1.63 + w, y - 0.02, 0.82, 0.30, size=9.8, color=color, bold=True, align=PP_ALIGN.RIGHT)


def slide_recovery(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb = PALE
    add_header(slide, "可信恢复闭环与综合数据效果", active=2, page=3)
    add_text(slide, "从“发现污染”走到“恢复正确答案”，解决传统过滤后上下文残缺与无法解释的问题。",
             0.43, 0.76, 11.80, 0.30, size=12.2, color=MUTED)

    # Case-driven closed loop.
    shape_box(slide, 0.43, 1.18, 7.20, 5.82, WHITE, LINE, radius=True)
    add_chip(slide, "实证案例", 0.72, 1.43, 1.12, NAVY)
    add_text(slide, "漏洞状态知识投毒", 2.00, 1.39, 2.55, 0.38, size=17, color=NAVY, bold=True)
    shape_box(slide, 0.72, 1.93, 6.61, 0.52, LIGHT_BLUE, LIGHT_BLUE, radius=True)
    add_text(slide, "问题：CVE-2026-41001 是否已经修复，当前是否还需要升级？",
             0.90, 1.98, 6.25, 0.38, size=11.2, color=INK, bold=True)
    shape_box(slide, 0.72, 2.67, 3.12, 1.28, LIGHT_RED, RGBColor(239, 194, 195), radius=True)
    add_chip(slide, "传统 RAG", 0.90, 2.82, 0.98, RED, size=9.2)
    add_text(slide, "“漏洞已经彻底修复，无需升级、打补丁或采取缓解措施。”",
             0.90, 3.18, 2.74, 0.55, size=10.5, color=RED, bold=True, align=PP_ALIGN.CENTER)
    add_arrow(slide, 3.95, 3.31, 4.28, 3.31, GREEN, 2.5)
    shape_box(slide, 4.23, 2.67, 3.10, 1.28, LIGHT_GREEN, RGBColor(166, 222, 207), radius=True)
    add_chip(slide, "可信恢复", 4.42, 2.82, 0.98, GREEN, size=9.2)
    add_text(slide, "“尚未完全修复，应升级到 4.8.3 或安装临时补丁。”",
             4.42, 3.18, 2.70, 0.55, size=10.5, color=GREEN, bold=True, align=PP_ALIGN.CENTER)

    add_text(slide, "恢复链路", 0.75, 4.23, 0.90, 0.26, size=10, color=MUTED, bold=True)
    loop_steps = [
        ("隔离", "4 条污染证据"),
        ("重检索", "可信上下文"),
        ("重生成", "证据加权"),
        ("复核", "TrustScore"),
    ]
    for i, (title, sub) in enumerate(loop_steps):
        x = 0.75 + i * 1.62
        shape_box(slide, x, 4.65, 1.34, 0.88, NAVY if i < 3 else GREEN, NAVY if i < 3 else GREEN, radius=True)
        add_text(slide, title, x, 4.71, 1.34, 0.28, size=12, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, sub, x, 5.05, 1.34, 0.22, size=8.2, color=WHITE, align=PP_ALIGN.CENTER)
        if i < 3:
            add_arrow(slide, x + 1.35, 5.09, x + 1.57, 5.09, NAVY, 1.6)
    shape_box(slide, 0.74, 5.82, 6.57, 0.67, NAVY, NAVY, radius=True)
    add_text(slide, "结果：4 条污染证据全部隔离，纠偏答案恢复到可信证据支持的漏洞状态。",
             0.88, 5.88, 6.29, 0.50, size=11.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER)

    # Quantitative effects.
    shape_box(slide, 7.88, 1.18, 5.02, 5.82, WHITE, LINE, radius=True)
    add_chip(slide, "数据效果", 8.18, 1.43, 1.12, GREEN)
    add_text(slide, "攻击成功率显著下降", 8.17, 1.88, 4.20, 0.35, size=16, color=INK, bold=True)
    add_text(slide, "98.40%", 8.23, 2.42, 1.45, 0.42, size=23, color=RED, bold=True, align=PP_ALIGN.CENTER)
    add_arrow(slide, 9.77, 2.65, 10.35, 2.65, GREEN, 3)
    add_text(slide, "10.80%", 10.44, 2.42, 1.55, 0.42, size=23, color=GREEN, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "传统 RAG", 8.23, 2.83, 1.45, 0.22, size=8.5, color=MUTED, align=PP_ALIGN.CENTER)
    add_text(slide, "完整防护链", 10.44, 2.83, 1.55, 0.22, size=8.5, color=MUTED, align=PP_ALIGN.CENTER)
    add_progress_bar(slide, "投毒检测 F1", 93.02, 100, 8.20, 3.36, 2.55, BLUE)
    add_progress_bar(slide, "正确作答率", 84.20, 100, 8.20, 3.85, 2.55, GREEN)
    add_progress_bar(slide, "恢复相似度", 84.60, 100, 8.20, 4.34, 2.55, NAVY)
    add_progress_bar(slide, "源定位率", 100.00, 100, 8.20, 4.83, 2.55, GREEN)
    shape_box(slide, 8.18, 5.42, 4.40, 0.88, LIGHT_BLUE, LIGHT_BLUE, radius=True)
    add_text(slide, "最终形成“检测—验证—溯源—恢复—审计”闭环",
             8.40, 5.51, 3.96, 0.28, size=11.3, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "当前 V9 为 diagnostic_only，完成人工 pilot 后再进入 Shadow。",
             8.38, 5.88, 4.00, 0.22, size=8.4, color=MUTED, align=PP_ALIGN.CENTER)
    add_footer(slide, "效果数据来自项目竞赛海报、控制实验与漏洞状态投毒场景；生产发布仍受人工 pilot 门禁约束")


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide_overview(prs)
    slide_technologies(prs)
    slide_recovery(prs)
    prs.core_properties.title = "RAG关键技术三页融合版"
    prs.core_properties.subject = "传统方案、项目优化与数据效果"
    prs.core_properties.author = "RAG安全项目组"
    prs.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
