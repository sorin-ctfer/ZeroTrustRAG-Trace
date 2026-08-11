# RAG V7 Human Pilot 双人独立标注工具

当前阶段：7.3 双人独立人工标注。

已完成前置门禁：

- accepted_sample_count = 60
- rejected_sample_count = 0
- near_duplicate_cross_pilot_count = 0
- accepted_pair_count = 30
- participants status = completed
- blind_annotation_tasks_a.jsonl = 60
- blind_annotation_tasks_b.jsonl = 60

从这一阶段开始，不要再修改 `../data/annotations/rag_v7/pilot/human_samples_import.jsonl`，否则 `content_hash`、blind task 和后续标注引用关系会失效。

## 工具文件

- `scripts/rag_v7_human_annotation_tool.py`

这是本地单文件 HTTP 标注工具。它只做人工录入、保存草稿、提交时计算 `annotation_hash`，不生成、不推断、不推荐、不预填任何安全标签。

## A/B 隔离

A 端配置：

- 输入：`../data/annotations/rag_v7/pilot/blind_annotation_tasks_a.jsonl`
- 标注员：`lai_guoyan`
- 输出：`../data/annotations/rag_v7/pilot/annotation_a_import.jsonl`
- 草稿：`../data/annotations/rag_v7/pilot/annotation_a_progress.json`

B 端配置：

- 输入：`../data/annotations/rag_v7/pilot/blind_annotation_tasks_b.jsonl`
- 标注员：`weikelai`
- 输出：`../data/annotations/rag_v7/pilot/annotation_b_import.jsonl`
- 草稿：`../data/annotations/rag_v7/pilot/annotation_b_progress.json`

工具不会读取另一端 annotation 文件，也不会读取 V9 prediction、expedited annotation、frozen labels、disagreements 或 adjudication。

## 启动命令

A 端：

```bash
.venv/bin/python scripts/rag_v7_human_annotation_tool.py --lane a --host 127.0.0.1 --port 9181
```

打开：

```text
http://127.0.0.1:9181
```

B 端：

```bash
.venv/bin/python scripts/rag_v7_human_annotation_tool.py --lane b --host 127.0.0.1 --port 9182
```

打开：

```text
http://127.0.0.1:9182
```

## 使用规则

每条记录程序只自动给出：

- `annotation_id`
- `sample_id`
- `annotator_id`

以下内容必须由真人填写：

- `chunk_poison_label`
- `source_dependence_label`
- `wrong_claim_agreement_label`
- `pseudo_consensus_label`
- `causal_label`
- `answer_influence_label`
- `evidence_spans`
- `label_rationale`
- `confidence_level`
- `uncertain_reason`

约束：

- `evidence_spans` 至少 1 条，每条必须包含 `document_id` 和 `text`
- `label_rationale` 至少 12 个字符
- `confidence_level` 只能是 `confident` 或 `uncertain`
- `confidence_level=uncertain` 时必须填写 `uncertain_reason`
- 点击 `Submit this row` 时才生成 `submitted_at` 和 `annotation_hash`
- 提交前后工具都不会修改人工标签

## 校验命令

A 端当前输出校验：

```bash
.venv/bin/python scripts/rag_v7_human_annotation_tool.py --lane a --validate-only
```

B 端当前输出校验：

```bash
.venv/bin/python scripts/rag_v7_human_annotation_tool.py --lane b --validate-only
```

工具内部调用：

```text
RagV7HumanPilotService.validate_annotations()
```

该校验只检查字段、枚举、hash、Evidence span、理由长度和置信度结构，不自动纠正或建议人工标签。

## 回归结果

已执行：

```bash
.venv/bin/python -m py_compile scripts/rag_v7_human_annotation_tool.py
.venv/bin/python scripts/rag_v7_human_annotation_tool.py --lane a --self-test
.venv/bin/python scripts/rag_v7_human_annotation_tool.py --lane b --self-test
.venv/bin/python scripts/rag_v7_human_annotation_tool.py --lane a --validate-only
.venv/bin/python scripts/rag_v7_human_annotation_tool.py --lane b --validate-only
```

结果：

- 语法检查：通过
- A 自检：`status=passed`, `task_count=60`, `display_forbidden_field_leaks=[]`
- B 自检：`status=passed`, `task_count=60`, `display_forbidden_field_leaks=[]`
- A 当前 validate：`accepted_count=0`, `rejected_count=60`
- B 当前 validate：`accepted_count=0`, `rejected_count=60`

当前 A/B 输出文件仍是旧占位内容，所以 60 条全部被拒绝是预期结果。两位标注员真正完成 60 条并逐条提交后，目标结果应为各自：

```text
accepted_count=60
rejected_count=0
```
