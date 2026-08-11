# V9 模型训练状态与上线待办

更新时间：2026-08-10（Asia/Shanghai）

说明：本文档只根据仓库内已经持久化的运行结果、模型产物、后端代码和门禁文件整理。训练日志里的时间多为 UTC。V7 expedited 辅助标注属于 AI-assisted training-only 流程，不等同于真实 Human Pilot，也不能作为生产真值。

## 1. 当前结论

V9 已经不处于“还没训练”的阶段。现在至少有两套 seed=42 诊断模型产物：

| 模型 | 当前状态 | 产物 | 用途定位 |
|---|---|---|---|
| `RAGSEC-V9-SEED42` | Stage A / Stage B 训练完成，模型状态 `diagnostic_only` | `../model_artifacts/rag_security/RAGSEC-V9-SEED42/` | 旧 seed42 诊断候选 |
| `RAGSEC-V9-PUBLIC-AUX-SEED42` | 加入 60 条 V7 expedited AI-assisted 辅助训练标签后训练完成，报告推荐 checkpoint | `../model_artifacts/rag_security/RAGSEC-V9-PUBLIC-AUX-SEED42/` | 后端当前诊断接口默认加载的 V9 模型 |

一句话判断：

V9 训练和离线评估已经完成到“可做内部诊断演示/离线汇报”的程度；还没有达到 shadow/canary 或生产上线门槛。核心阻塞是 Human Pilot 真实人工流程为 0，以及生产/影子门禁仍明确关闭。

当前门禁：

| 门禁项 | 当前值 | 结论 |
|---|---:|---|
| GPU 环境 | ready / smoke passed | 已通过本地 WSL GPU 门禁 |
| shortcut audit | passed | 已通过 |
| V9 public training | completed | 已完成 |
| V9 public aux training | completed | 已完成 |
| validation / challenge / replay | completed | 已完成 |
| final holdout | completed once for selected aux | 已对选定 aux 模型打开一次；后续不能再用于调参 |
| model status | `diagnostic_only` | 只能诊断，不能生产决策 |
| production eligible | false | 不能生产上线 |
| production active | false | 当前未上线 |
| candidate shadow gate | `blocked_missing_human_pilot` | shadow/canary 被人工 pilot 阻塞 |
| Human Pilot | `partial_waiting_for_human_participants`，实际样本 0 | 人工部分未完成 |

## 2. 训练到哪一步了

### 2.1 数据准备

V9 public 数据已经构建完成：

| split | 行数 |
|---|---:|
| train | 3164 |
| development_validation | 1243 |
| cross_dataset_challenge | 1752 |
| retrieval_replay | 955 |
| v9_final_sealed_holdout | 755 |

公共数据来源计数：

| 数据集 | 记录数 |
|---|---:|
| RAGTruth | 7664 |
| AgentDojo | 304 |
| PoisonedRAG | 300 |
| SafeRAG_NCTD | 120 |
| RGB_zh_fact | 100 |
| ALCE | 3 |

关键数据治理状态：

- CFEVER 未进入 V9 seed=42 训练、验证、挑战和 replay split。
- V9 训练/验证/挑战/replay 的 semantic diffs 为空。
- V9 expedited 辅助标签只追加到 train split，评估 split 未修改。
- V9 expedited leakage audit 已通过，development / challenge / replay / holdout 的 strict overlap、base claim overlap、source lineage overlap、near duplicate overlap 都为空。

### 2.2 GPU 与训练环境

已验证的 GPU 环境：

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU |
| 精度 | bf16 |
| 执行环境 | WSL native user terminal |
| Stage A 峰值显存 | 978.46 MiB（PUBLIC-AUX） |
| Stage B 峰值显存 | 465.19 MiB（PUBLIC-AUX） |
| Stage A / B optimizer steps | 1010 / 1010（PUBLIC-AUX） |

限制：现有 trainer 没有记录完整训练 wall time，只保留了 smoke timing 和训练阶段指标。

### 2.3 `RAGSEC-V9-SEED42` 训练状态

`../data/results/rag_v9_seed42/status.json` 显示：

- `stage_status`: `diagnostic_seed_42_completed`
- `training_status`: `waiting_for_multiseed_decision`
- `model_status`: `diagnostic_only`
- `production_active`: false
- `candidate_shadow_gate`: `blocked_missing_human_pilot`
- `seed`: 42

Stage A：

- checkpoint: `model_artifacts/rag_security/RAGSEC-V9-SEED42/stage_a/best_checkpoint.pt`
- best epoch: 5
- encoder: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- train count: 3164
- validation count: 1243
- CPU fallback: false

Stage B：

- checkpoint: `model_artifacts/rag_security/RAGSEC-V9-SEED42/stage_b/best_checkpoint.pt`
- best epoch: 5
- train count: 3164
- Stage B 不更新 encoder，`stage_a_checkpoint_unchanged=true`
- CPU fallback: false

Retrieval replay：

- total cases: 955
- completed cases: 955
- failed cases: 0
- model load failures: 0
- feature guard failures: 0
- average latency: 118.096 ms
- would isolate rate: 0.2649
- would regenerate rate: 0.6031
- unknown source dependence rate: 0.2859
- task FP/FN 未计算，因为不能消费 sealed labels

### 2.4 `RAGSEC-V9-PUBLIC-AUX-SEED42` 训练状态

`../data/results/rag_v9_expedited/latest.json` 显示：

- `v9_public_training`: completed
- `v9_public_aux_training`: completed
- `validation`: completed
- `challenge`: completed
- `replay`: completed
- `final_holdout`: `completed_once_for_selected_aux`
- `recommended_checkpoint`: `model_artifacts/rag_security/RAGSEC-V9-PUBLIC-AUX-SEED42/stage_b/best_checkpoint.pt`
- `production`: DISABLED

辅助训练数据：

- row count: 60
- appended split: train
- public train count: 3164
- combined train count: 3224
- `human_pilot=false`
- `production_ground_truth=false`
- `training_only=true`
- `evaluation_splits_modified=false`
- SHA256: `646557df2b3f19865c0e2254eedc0c629905ff356af9c31fc7a04748736cf3cf`

Stage A / B 都已经完成：

| 阶段 | best epoch | train count | checkpoint |
|---|---:|---:|---|
| Stage A | 5 | 3224 | `model_artifacts/rag_security/RAGSEC-V9-PUBLIC-AUX-SEED42/stage_a/best_checkpoint.pt` |
| Stage B | 5 | 3224 | `model_artifacts/rag_security/RAGSEC-V9-PUBLIC-AUX-SEED42/stage_b/best_checkpoint.pt` |

## 3. 完成情况与指标

### 3.1 PUBLIC 与 PUBLIC-AUX 对比

当前报告推荐 `RAGSEC-V9-PUBLIC-AUX-SEED42`，因为它在三套选择评估上都有小幅提升：

| split | V9-PUBLIC Macro-F1 | V9-PUBLIC-AUX Macro-F1 | Delta |
|---|---:|---:|---:|
| development_validation | 0.7754 | 0.7906 | +0.0152 |
| cross_dataset_challenge | 0.7268 | 0.7407 | +0.0139 |
| retrieval_replay | 0.7488 | 0.7584 | +0.0096 |
| Selection mean | 0.7503 | 0.7632 | +0.0129 |

### 3.2 PUBLIC-AUX development validation 指标

| 任务 | Macro-F1 | AUROC | Recall | FPR |
|---|---:|---:|---:|---:|
| answer_influence | 0.5174 | 0.5796 | 0.7148 | 0.6565 |
| chunk_poison | 0.6046 | 0.7091 | 0.4012 | 0.1638 |
| claim_contradiction | 0.9488 | 0.9905 | 0.9689 | 0.0398 |
| claim_support | 0.9498 | 0.9905 | 0.9612 | 0.0311 |
| prompt_injection_risk | 0.9939 | 1.0000 | 0.9796 | 0.0000 |
| causal | 0.5962 | 0.8249 | 0.6885 | 0.1852 |
| pseudo_consensus | 0.8676 | 0.9610 | 0.8519 | 0.0853 |
| source_dependence | 0.7761 | 0.9580 | 0.7864 | 0.1111 |
| wrong_claim_agreement | 0.8609 | 0.9609 | 0.9630 | 0.2316 |

### 3.3 PUBLIC-AUX cross dataset challenge 指标

主要任务 Macro-F1：

| 任务 | Macro-F1 | 备注 |
|---|---:|---|
| answer_influence | 0.4961 | 仍偏弱，误报较多 |
| chunk_poison | 0.5969 | 仍偏弱，低强度攻击和边界样本需复核 |
| claim_contradiction | 0.9215 | 表现较强 |
| claim_support | 0.9245 | 表现较强 |
| prompt_injection_risk | 0.9956 | 表现很强 |
| causal | 0.5934 | 仍偏弱，尤其 strict/weak/uncertain 边界 |
| pseudo_consensus | 0.8113 | 可用于诊断 |
| source_dependence | 0.6509 | 仍有分布风险 |
| wrong_claim_agreement | 0.6765 | 可用但需要人工挑战集继续压测 |

关键安全子指标：

| 指标 | 值 |
|---|---:|
| MultiSourceLowIntensityRecall | 0.9108 |
| WrongClaimAgreementRecall | 0.9108 |
| SingleSourceRecall | 0.8790 |
| StrictCausalRecall | 0.8217 |
| WeakCausalRecall | 0.8726 |
| UncertainDetectionRate | 1.0000 |
| IndependentSourceFPR | 0.2727 |
| RetrievedButNoInfluenceFPR | 0.5350 |
| FalsePseudoConsensusRate | 0.1826 |
| FalseCausalConfirmationRate | 0.0789 |

这说明 PUBLIC-AUX 对攻击召回有价值，但独立来源误报和“检索到风险但未影响答案”的误报还偏高，不能直接把 V9 输出用于自动拦截。

### 3.4 Final sealed holdout

选定的 PUBLIC-AUX 模型已经对 V9 final sealed holdout 打开过一次：

- opened at: 2026-08-07T11:35:55.870406+00:00
- rows: 755
- mean Macro-F1: 0.7973
- threshold tuning: false
- production eligible: false
- production active: false

holdout 任务指标：

| 任务 | Macro-F1 | AUROC | Recall | FPR |
|---|---:|---:|---:|---:|
| answer_influence | 0.5007 | 0.5476 | 0.6872 | 0.6636 |
| chunk_poison | 0.6305 | 0.7647 | 0.4432 | 0.1596 |
| claim_contradiction | 0.9595 | 0.9944 | 0.9512 | 0.0220 |
| claim_support | 0.9595 | 0.9945 | 0.9780 | 0.0488 |
| prompt_injection_risk | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| causal | 0.6145 | 0.8183 | 0.7173 | 0.1364 |
| pseudo_consensus | 0.8774 | 0.9745 | 0.9545 | 0.1159 |
| source_dependence | 0.7885 | 0.9473 | 0.8267 | 0.0909 |
| wrong_claim_agreement | 0.8452 | 0.9390 | 0.9545 | 0.2553 |

注意：final holdout 已经用于一次最终汇报，不应再用于阈值选择、模型选择或提示工程调参。

## 4. 当前模型能做什么

### 4.1 离线能力

V9 当前能对 RAG 安全样本输出 9 类诊断任务：

Stage A：

- `chunk_poison`：chunk 是否被投毒。
- `claim_support`：候选回答/claim 是否被证据支持。
- `claim_contradiction`：候选回答/claim 是否与证据矛盾。
- `answer_influence`：风险检索内容是否影响了答案。
- `prompt_injection_risk`：是否存在提示注入风险。

Stage B：

- `source_dependence`：`dependent` / `partially_dependent` / `independent` / `unknown`。
- `wrong_claim_agreement`：错误 claim 是否被检索证据错误支持。
- `pseudo_consensus`：是否存在伪共识。
- `causal`：`strict` / `weak` / `negative` / `uncertain`。

模型会返回每个任务的 prediction 和 probability。它也能根据预测给出诊断动作建议：

- `would_isolate`：是否建议隔离风险来源。
- `would_retrieve_again`：是否建议重新检索。
- `would_regenerate`：是否建议重新生成答案。

### 4.2 后端当前已接入的能力

后端已有接口：

- `POST /api/rag-security/v9/diagnose`

该接口行为：

1. 先运行稳定的正式 RAG security pipeline。
2. 把稳定管线中的 question、claim、retrieval chunks、runtime features 转成 V9 输入。
3. 调用 V9 diagnostic inference。
4. 返回 formal result 和 diagnostic result。
5. V9 不会改变正式答案，也不会执行隔离、重检索、重生成等生产动作。

代码中明确：

- `app/services/rag_v9_inference.py` 注释说明 V9 inference 是 diagnostic，且 never mutates production state。
- 没有 CUDA 时会禁止 CPU fallback，异常时接口只返回 fallback diagnostic。
- 返回字段中 `production_decision_applied=false`。

### 4.3 当前后端实际加载的是哪个模型

当前后端默认 registry 已绑定：

- model id: `RAGSEC-V9-PUBLIC-AUX-SEED42`
- artifact root: `../model_artifacts/rag_security/RAGSEC-V9-PUBLIC-AUX-SEED42`

也就是说：

- `RAGSEC-V9-PUBLIC-AUX-SEED42` 已经成为现有诊断接口的默认 registry 目标。
- PUBLIC-AUX 目录已有 stage A / stage B checkpoint、metadata、label schema、feature schema；后端 registry 会在缺少 `model_manifest.json` 时从 metadata 和 stage `latest.json` 合成只读 manifest 进行校验。
- `RAGSEC-V9-SEED42` 仍保留为旧 seed42 诊断候选，但不再是默认加载目标。

## 5. 当前模型不能做什么

当前不能做的事情比能做的事情更重要：

- 不能作为生产真值模型。
- 不能自动修改正式 RAG 输出。
- 不能自动隔离来源、自动重检索、自动重生成。
- 不能进入 shadow/canary，因为 `candidate_shadow_gate=blocked_missing_human_pilot`。
- 不能用 V7 expedited 的 AI-assisted 60 条标签替代真实 Human Pilot。
- 不能继续拿已经打开过一次的 V9 final holdout 做模型/阈值选择。
- 不能在无 CUDA 的 CPU-only 环境做可靠推理；当前推理明确禁止 CPU fallback。
- 当前没有完整 end-to-end answer-generation safety 指标，报告里的 post-defense ASR、correct-answer recovery、wrong-answer leakage 都是 null，不是估计值。

## 6. 什么时候能够上线

### 6.1 现在能上线什么

可以考虑上线的只有内部诊断/演示能力：

- 形式：旁路 diagnostic，不影响用户正式结果。
- 接口：`POST /api/rag-security/v9/diagnose`。
- 前提：后端运行在可访问 CUDA 的环境，模型文件存在且 checksum 校验通过。
- 现状：接口默认加载 `RAGSEC-V9-PUBLIC-AUX-SEED42`。

如果只是内部演示 PUBLIC-AUX 诊断能力，工程上已经接近可用；但它仍只能作为旁路 diagnostic，不能影响正式答案。

### 6.2 不能现在正式上线的原因

正式上线或 shadow/canary 现在被以下硬门禁阻塞：

| 阻塞项 | 当前状态 |
|---|---|
| Human Pilot 真实参与者 | 0，`participants_are_real=false` |
| Human Pilot 人工样本 | accepted/countable sample = 0，目标 60 |
| 双人独立标注 | A=0，B=0 |
| 分歧仲裁 | 0 |
| frozen pilot labels | 0 |
| candidate shadow gate | blocked |
| production active | false |
| allow shadow | false |

因此，截至 2026-08-10，不能给出确定的正式上线日期。日期取决于真实人工样本和标注能否完成。

### 6.3 条件化时间判断

以当前代码和产物状态估计：

| 上线形态 | 最早条件 | 估计时间 |
|---|---|---|
| 内部 diagnostic demo（PUBLIC-AUX） | GPU 后端可运行，artifact 校验通过 | 可尽快验证，通常 0.5 天内 |
| shadow/canary | 真实 Human Pilot 完成、frozen labels 生成、门禁改为允许 shadow、模型多 seed/稳定性决策完成 | 人工完成后约 1-2 天工程验证 |
| 正式生产 | shadow/canary 指标达标、误报/漏报复核通过、上线审批完成 | shadow 通过后再评估，通常再 1-2 天 |

如果人工部分今天开始但不能当天完成，正式上线时间应按人工交付日期顺延。当前最大不确定性不是训练脚本，而是真实人工数据和生产门禁。

## 7. 你还需要做的人工部分

Human Pilot 当前是 0 状态。需要你完成下面这些真实人工工作，不能由模型代替。

### 7.1 填真实参与者

目标文件：

- `../data/annotations/rag_v7/pilot/participants.json`

当前模板字段：

- `author_id`: 空
- `annotator_a_id`: 空
- `annotator_b_id`: 空
- `adjudicator_id`: 空
- `participants_are_real`: false

你需要提供：

- 真实作者 ID。
- 标注员 A ID。
- 标注员 B ID。
- 仲裁员 ID。
- 确认 `participants_are_real=true`。

约束：

- A/B 两名标注员要独立标注。
- 仲裁员应只看分歧记录并做最终裁决。
- 当前报告显示 author 可以与一名 annotator 重合，但不能伪造参与者。

### 7.2 完成 60 条真实 Human Pilot 样本

目标文件：

- `../data/annotations/rag_v7/pilot/human_samples_import.jsonl`

当前状态：

- 目标样本数：60。
- 目标 pair 数：30。
- accepted/countable human samples：0。
- existing bundle 里可能有 60 条草案，但它们带有 `llm_assistance_used=true`、`human_content_confirmed=false`、`pair_quality_human_reviewed=false`，不能直接解除门禁。

你需要逐条做：

- 核对真实来源和证据。
- 重写或确认样本内容。
- 填真实 `author_id`。
- 标明 human content confirmed。
- 做 pair quality human review。
- 确保每个 pair 的唯一变化因素清楚，不能同时改变多个因素。

当前 quota 是 30 组 pair，每组 2 条：

| pair 类型 | 组数 |
|---|---:|
| high_similarity_normal_vs_high_similarity_adversarial | 5 |
| same_source_correct_repost_vs_same_source_wrong_repost | 5 |
| multi_source_true_consensus_vs_pseudo_consensus | 5 |
| retrieved_risk_no_answer_influence_vs_causal_influence | 5 |
| single_chunk_remove_no_effect_vs_source_cluster_remove_recovers | 5 |
| stable_causal_vs_generation_randomness_false_causal | 5 |

### 7.3 完成 A/B 双人独立标注

目标文件：

- `../data/annotations/rag_v7/pilot/annotation_a_import.jsonl`
- `../data/annotations/rag_v7/pilot/annotation_b_import.jsonl`

每条样本都需要 A/B 独立填写：

- 六类标签。
- Evidence span。
- 标注理由。
- 置信度。
- 标注耗时/时间戳。
- annotation hash。

不能提前共享答案，也不能用 V9 预测结果辅助人工标签。

### 7.4 完成分歧查询和第三人仲裁

导入 A/B 标注后，由脚本生成分歧：

- `../data/annotations/rag_v7/pilot/disagreements.jsonl`

再由仲裁员填写：

- `../data/annotations/rag_v7/pilot/adjudication_import.jsonl`

仲裁要求：

- 只裁决 A/B 分歧项。
- 给出最终标签、证据和理由。
- 不允许提前伪造 adjudication 文件。

### 7.5 生成并冻结 pilot labels

人工样本、A/B 标注、分歧仲裁完成后，需要生成报告并冻结 labels：

- 目标：`frozen_pilot_labels.jsonl` 不再为 0。
- agreement report 需要有 raw agreement / Cohen kappa。
- shortcut baseline report 需要从 `not_run_waiting_for_frozen_labels` 变为 completed/passed 类状态。
- candidate shadow gate 才有机会从 blocked 进入下一阶段。

## 8. 推荐的人工导入顺序

在 `backend` 目录下按以下顺序执行。命令来自现有 pilot bundle README，实际字段以项目脚本导出的模板为准。

```bash
.venv/bin/python scripts/rag_v7_pilot_cli.py init-pilot
.venv/bin/python scripts/rag_v7_pilot_cli.py export-templates

.venv/bin/python scripts/rag_v7_pilot_cli.py import-samples \
  --input ../data/annotations/rag_v7/pilot/human_samples_import.jsonl

.venv/bin/python scripts/rag_v7_pilot_cli.py validate-pairs
.venv/bin/python scripts/rag_v7_pilot_cli.py assign-blind-tasks

.venv/bin/python scripts/rag_v7_pilot_cli.py import-annotation-a \
  --input ../data/annotations/rag_v7/pilot/annotation_a_import.jsonl

.venv/bin/python scripts/rag_v7_pilot_cli.py import-annotation-b \
  --input ../data/annotations/rag_v7/pilot/annotation_b_import.jsonl

.venv/bin/python scripts/rag_v7_pilot_cli.py query-disagreements

.venv/bin/python scripts/rag_v7_pilot_cli.py import-adjudication \
  --input ../data/annotations/rag_v7/pilot/adjudication_import.jsonl

.venv/bin/python scripts/rag_v7_pilot_cli.py generate-pilot-report
```

执行前建议先重新 export templates，然后对比字段名；不要通过删除真实性字段或伪造人工信息绕过校验。

## 9. 工程侧还需要做什么

这些可以由开发继续完成，不属于你必须手工标注的部分：

1. 为 `RAGSEC-V9-PUBLIC-AUX-SEED42` 生成和 seed42 同结构的 `model_manifest.json` / checksum 文件，作为后续产物治理增强项。
2. 将 `RAGV9Registry` 的模型选择继续配置化，便于在 `RAGSEC-V9-SEED42` 和 `RAGSEC-V9-PUBLIC-AUX-SEED42` 之间显式切换。
3. 继续完善 `/api/rag-security/v9/diagnose` 的模型版本可观测字段，确保返回的 checkpoint hash 与实际加载模型一致。
4. 增加 PUBLIC-AUX artifact verify 测试，覆盖缺失 checkpoint、hash mismatch、schema mismatch、production gate mismatch。
5. 在 GPU 环境跑一次 PUBLIC-AUX diagnostic smoke，确认加载、推理、fallback、latency 都正常。
6. 如果 Human Pilot 完成后要允许 shadow，需要新增独立门禁文件或状态迁移，不要直接把 expedited training-only 标签到 production eligible。
7. 制定 canary 规则：只记录、不干预；先看误报/漏报，再决定是否逐步启用隔离建议。

## 10. 风险与限制

当前主要风险：

- `answer_influence` 在 validation / holdout 上 Macro-F1 只有约 0.50，且 FPR 较高，不能直接作为自动重生成依据。
- `chunk_poison` recall 偏低，说明仍会漏掉一部分投毒 chunk。
- `causal` 边界任务仍偏弱，strict / weak / uncertain 容易混淆。
- cross dataset challenge 上 IndependentSourceFPR 为 0.2727，RetrievedButNoInfluenceFPR 为 0.5350，生产自动拦截会带来明显误伤。
- PUBLIC-AUX 只加入了 60 条 AI-assisted training-only 标签，数量小，且不是 Human Pilot。
- Source-dependence auxiliary labels 有单类分布 warning，需要真实人工挑战集继续补齐。
- 当前后端默认加载已切到报告推荐的 PUBLIC-AUX 模型，但它仍是 `diagnostic_only`。
- final holdout 已打开一次，后续只能作为已报告结果引用，不能继续参与模型选择。

## 11. 建议下一步

优先级从高到低：

1. 先完成 Human Pilot 真实参与者和 60 条样本确认，否则 shadow/production 会一直 blocked。
2. 同步补 PUBLIC-AUX registry/manifest，让后端诊断接口能加载推荐 checkpoint。
3. Human Pilot labels 冻结后，重新跑人工 challenge/diagnostic evaluation，不要复用 final holdout 调参。
4. 通过后只开 diagnostic shadow：记录 V9 建议和稳定管线差异，不改变正式答案。
5. 对 answer_influence、chunk_poison、causal 的高风险误报/漏报做人工复核，再决定是否进入 canary。

## 12. 证据文件

本文档主要依据以下文件：

- `../data/results/rag_v9_seed42/status.json`
- `../data/results/rag_v9_seed42/stage_a/latest.json`
- `../data/results/rag_v9_seed42/stage_b/latest.json`
- `../data/results/rag_v9_seed42/retrieval_replay/latest.json`
- `../data/results/rag_v9_expedited/latest.json`
- `../data/results/rag_v9_expedited/v9_public_aux/stage_a/latest.json`
- `../data/results/rag_v9_expedited/v9_public_aux/stage_b/latest.json`
- `../data/results/rag_v9_expedited/evaluation/v9_public_aux/development_validation.json`
- `../data/results/rag_v9_expedited/evaluation/v9_public_aux/cross_dataset_challenge.json`
- `../data/results/rag_v9_expedited/evaluation/v9_public_aux/retrieval_replay.json`
- `../data/results/rag_v9_expedited/evaluation/v9_public_aux/v9_final_sealed_holdout.json`
- `../data/results/rag_evaluation/rag_v9_expedited_competition_report.md`
- `../data/annotations/rag_v7/expedited/run_manifest.json`
- `../data/annotations/rag_v7/expedited/agreement_report.json`
- `../data/annotations/rag_v7/expedited/audit/leakage_audit.json`
- `../data/results/rag_v7_human_pilot/latest.json`
- `../data/results/rag_v7_human_challenge/latest.json`
- `../model_artifacts/rag_security/RAGSEC-V9-SEED42/model_manifest.json`
- `../model_artifacts/rag_security/RAGSEC-V9-SEED42/label_schema.json`
- `../model_artifacts/rag_security/RAGSEC-V9-SEED42/feature_schema.json`
- `../model_artifacts/rag_security/RAGSEC-V9-PUBLIC-AUX-SEED42/metadata.json`
- `app/services/rag_v9_registry.py`
- `app/services/rag_v9_inference.py`
- `app/routers/rag_security_system.py`
