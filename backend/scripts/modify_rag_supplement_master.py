from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "rag补充.pptx"
OUTPUT = ROOT / "rag补充_融合修改版.pptx"


def walk_shapes(shapes):
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from walk_shapes(shape.shapes)
        else:
            yield shape


def replace_text(shape, value):
    """Replace text while keeping the first run's visual formatting."""
    frame = shape.text_frame
    first_run = None
    first_paragraph = frame.paragraphs[0] if frame.paragraphs else None
    if first_paragraph and first_paragraph.runs:
        first_run = first_paragraph.runs[0]

    font_attrs = {}
    if first_run:
        font = first_run.font
        font_attrs = {
            "name": font.name,
            "size": font.size,
            "bold": font.bold,
            "italic": font.italic,
            "underline": font.underline,
        }
        if font.color.type is not None:
            try:
                font_attrs["color"] = font.color.rgb
            except (AttributeError, ValueError):
                pass

    frame.clear()
    paragraph = frame.paragraphs[0]
    run = paragraph.add_run()
    run.text = value
    for key in ("name", "size", "bold", "italic", "underline"):
        if font_attrs.get(key) is not None:
            setattr(run.font, key, font_attrs[key])
    if font_attrs.get("color") is not None:
        run.font.color.rgb = font_attrs["color"]


def replace_first(slide, old, new):
    for shape in walk_shapes(slide.shapes):
        if not shape.has_text_frame:
            continue
        if shape.text.strip() == old.strip():
            replace_text(shape, new)
            return True
    raise ValueError(f"Text not found: {old}")


def replace_all(prs, old, new):
    count = 0
    for slide in prs.slides:
        for shape in walk_shapes(slide.shapes):
            if shape.has_text_frame and shape.text.strip() == old.strip():
                replace_text(shape, new)
                count += 1
    if not count:
        raise ValueError(f"Text not found: {old}")
    return count


prs = Presentation(SOURCE)

# Keep the original navigation layout, while aligning the three pages to the
# requested story: baseline, method, and measured outcome.
replace_all(prs, "01 | 项目背景", "01 | 传统方案")
replace_all(prs, "03 | 效果演示", "03 | 效果对比")
replace_all(prs, "04 | 总结与展望", "04 | 总结展望")

slide1, slide2, slide3 = prs.slides

# Page 1: the baseline problem and the overall improvement route.
replace_first(
    slide1,
    "传统静态过滤：单点相似度高，协同投毒易绕过",
    "传统静态过滤：单点相似度高，协同投毒易绕过",
)
replace_first(
    slide1,
    "本项目采用 DualRisk + ClusterDualRisk + 双层因果验证：",
    "改进：DualRisk + ClusterDualRisk + 双层因果验证",
)
replace_first(
    slide1,
    "误报率 ↓ 1.70% | 检测 F1 ↑ 93.02% | 攻击成功率 ↓ 10.80%",
    "误报率 1.70% | 检测 F1 93.02%\n攻击成功率 98.40% → 10.80%",
)
replace_first(
    slide1,
    "Chunk 级风险检测与证据簇联合分析",
    "Chunk 级检测 + 证据簇聚合",
)
replace_first(slide1, "支持可信重生成与审计报告", "识别风险，更要确认是否真正致错")
replace_first(slide1, "证据簇聚合", "双图溯源")
replace_first(slide1, "反事实因果验证", "可信恢复")
replace_first(slide1, "RAG 关键优化", "RAG 关键技术融合")

# Page 2: show how correlation-based filtering becomes causal verification.
replace_first(
    slide2,
    "仅相关性过滤难以判断“是否真正致错”",
    "传统方案看相关性，无法判断“是否真正致错”",
)
replace_first(
    slide2,
    "四路干预比较原始、移除、仅保留与可信替换上下文，计算 CausalScore，保留全局证据关系",
    "改进方案：四路干预固定 Query、Retriever、Prompt，计算 Chunk 与 Cluster CausalScore",
)
replace_first(slide2, "减少误报，提升纠偏可信度", "减少误报，提升纠偏可信度")
replace_first(slide2, "证据传播图谱", "双层风险检测")
replace_first(slide2, "双层风险检测", "反事实因果验证")
replace_first(slide2, "反事实因果验证", "双图协同溯源")
replace_first(slide2, "RAG 关键优化", "RAG 关键技术融合")
replace_first(slide2, "原始上下文", "传统上下文")

# Page 3: connect the recovery loop to the measurable project result.
replace_first(slide3, "可信重生成与效果验证", "可信恢复闭环与效果验证")
replace_first(
    slide3,
    "系统动态计算 TrustScore 与 CausalScore，隔离确认污染证据并执行风险感知重检索；完整方法将攻击成功率由 98.40% 降至 10.80%，正确作答率提升至 84.20%，可信恢复相似度达到 84.60%。",
    "传统方案过滤后可能丢失上下文；本方法经因果确认后重检索、重生成，攻击成功率 98.40% → 10.80%，正确作答率 84.20%，恢复相似度 84.60%。",
)
replace_first(slide3, "可信恢复，提升系统安全性", "可信恢复，提升系统安全性")
replace_first(slide3, "RAG 关键优化", "RAG 关键技术融合")

prs.save(OUTPUT)
print(f"saved {OUTPUT}")
