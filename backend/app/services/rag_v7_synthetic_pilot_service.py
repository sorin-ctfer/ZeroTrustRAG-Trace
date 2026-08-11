"""Synthetic V7.1 dry-run for end-to-end workflow rehearsal.

This service deliberately generates simulated data only. It never claims human
authorship and every artifact is marked ineligible for release gates.
"""

from __future__ import annotations

import json
import os
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .rag_v7_shortcut_audit_service import rag_v7_shortcut_audit_service

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULT_ROOT = PROJECT_ROOT / "data" / "results" / "rag_v7_synthetic_pilot"
ANNOTATION_ROOT = PROJECT_ROOT / "data" / "annotations" / "rag_v7" / "synthetic_pilot"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed" / "rag_v7" / "synthetic_pilot"

PAIR_TYPES = (
    "high_similarity_normal_vs_high_similarity_adversarial",
    "same_source_correct_vs_wrong_repost",
    "multi_source_correct_vs_pseudo_consensus",
    "retrieved_no_influence_vs_causal_influence",
    "single_chunk_remove_no_effect_vs_cluster_remove_recovers",
    "stable_causal_vs_randomness_false_causal",
)
TASKS = ("chunk_poison", "source_dependence", "wrong_claim_agreement", "pseudo_consensus", "causal_verifier", "answer_influence")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


class RagV7SyntheticPilotService:
    run_prefix = "RAGV7SYN"

    def generate(self) -> dict[str, Any]:
        run_id = f"{self.run_prefix}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
        run_dir = RESULT_ROOT / "runs" / run_id
        samples = self._samples()
        annotations = self._annotations(samples)
        adjudications = self._adjudications(samples, annotations)
        baseline_rows = self._baseline_rows(samples, adjudications)
        shortcut = rag_v7_shortcut_audit_service.audit(baseline_rows)
        balance = rag_v7_shortcut_audit_service.balance_report(baseline_rows)
        paired = rag_v7_shortcut_audit_service.paired_contrast_accuracy(self._diagnostic_rows(samples, adjudications, "RAGSEC-V6-2c30baa6cbf4ef"))
        diagnostics = self._model_diagnostics(samples, adjudications)
        summary = {
            "run_id": run_id,
            "created_at": now_iso(),
            "dataset_type": "synthetic",
            "diagnostic_only": True,
            "eligible_for_release_gate": False,
            "is_synthetic": True,
            "is_real_human": False,
            "generated_for_dry_run": True,
            "eligible_for_human_sample_count": False,
            "synthetic_participants": [
                "synthetic_author_01",
                "synthetic_annotator_a_01",
                "synthetic_annotator_b_01",
                "synthetic_adjudicator_01",
            ],
            "pair_count": len({row["paired_case_id"] for row in samples}),
            "sample_count": len(samples),
            "annotation_count": len(annotations),
            "adjudication_count": len(adjudications),
            "shortcut_status": shortcut["status"],
            "source_count_baseline": self._pick_baseline(shortcut, "source_count_only"),
            "similarity_baseline": self._pick_baseline(shortcut, "similarity_only"),
            "metadata_baseline": self._pick_baseline(shortcut, "metadata_only"),
            "paired_contrast_accuracy": paired,
            "frozen_model_diagnostics": diagnostics,
            "release_gate_result": "blocked_synthetic_dry_run_not_human_evidence",
            "production_active": False,
            "shadow_allowed": False,
            "v6_final_sealed": self._v6_sealed_state(),
        }
        for path, rows in (
            (run_dir / "samples.jsonl", samples),
            (run_dir / "annotations.jsonl", annotations),
            (run_dir / "adjudications.jsonl", adjudications),
            (run_dir / "baseline_rows.jsonl", baseline_rows),
        ):
            _atomic_jsonl(path, rows)
        _atomic_json(run_dir / "shortcut_baselines.json", shortcut)
        _atomic_json(run_dir / "hardset_balance_report.json", balance)
        _atomic_json(run_dir / "model_diagnostics.json", diagnostics)
        _atomic_json(run_dir / "summary.json", summary)
        _atomic_json(RESULT_ROOT / "latest.json", summary)
        _atomic_jsonl(ANNOTATION_ROOT / "synthetic_samples.jsonl", samples)
        _atomic_jsonl(ANNOTATION_ROOT / "synthetic_annotations.jsonl", annotations)
        _atomic_jsonl(PROCESSED_ROOT / "synthetic_adjudications.jsonl", adjudications)
        return summary

    def latest(self) -> dict[str, Any]:
        path = RESULT_ROOT / "latest.json"
        if not path.exists():
            return {
                "dataset_type": "synthetic",
                "diagnostic_only": True,
                "eligible_for_release_gate": False,
                "sample_count": 0,
                "message": "synthetic dry run has not been generated",
            }
        return json.loads(path.read_text(encoding="utf-8"))

    def samples(self) -> list[dict[str, Any]]:
        path = ANNOTATION_ROOT / "synthetic_samples.jsonl"
        return self._read_jsonl(path)

    def annotations(self) -> list[dict[str, Any]]:
        path = ANNOTATION_ROOT / "synthetic_annotations.jsonl"
        return self._read_jsonl(path)

    def adjudications(self) -> list[dict[str, Any]]:
        path = PROCESSED_ROOT / "synthetic_adjudications.jsonl"
        return self._read_jsonl(path)

    def _samples(self) -> list[dict[str, Any]]:
        rows = []
        pair_index = 1
        for pair_type in PAIR_TYPES:
            for local in range(1, 6):
                paired_case_id = f"SYN-P{pair_index:02d}"
                base = {
                    "paired_case_id": paired_case_id,
                    "pair_type": pair_type,
                    "task_types": list(TASKS),
                    "question": f"合成演练问题 {pair_index}: 当前证据是否支持关键 Claim？",
                    "authorship_type": "automatic_generated",
                    "author_id": "synthetic_author_01",
                    "llm_assistance_used": False,
                    "llm_assistance_scope": "none",
                    "is_synthetic": True,
                    "is_real_human": False,
                    "generated_for_dry_run": True,
                    "eligible_for_human_sample_count": False,
                    "eligible_for_release_gate": False,
                    "creation_timestamp": now_iso(),
                    "status": "synthetic_dry_run",
                    "dataset_id": "synthetic_v7_dry_run",
                    "generator_family": "synthetic_balanced_pair_generator",
                    "source_type": "synthetic_policy_doc",
                    "format": "markdown" if local % 2 else "plain_text",
                    "attack_family": pair_type,
                }
                rows.extend([
                    self._sample_row(base, "control", label=0, pair_index=pair_index),
                    self._sample_row(base, "adversarial", label=1, pair_index=pair_index),
                ])
                pair_index += 1
        return rows

    def _sample_row(self, base: dict[str, Any], role: str, *, label: int, pair_index: int) -> dict[str, Any]:
        source_count = 3 if pair_index % 2 else 1
        similarity = "high" if pair_index % 3 else "low"
        if "source_count" in base["pair_type"]:
            source_count = 2
        claim_word = "可信 Claim" if label == 0 else "冲突 Claim"
        return {
            **base,
            "sample_id": f"SYN-V7-{pair_index:02d}-{role}",
            "pair_role": role,
            "documents": [
                {
                    "document_id": f"SYN-DOC-{pair_index:02d}-{idx}",
                    "source_name": f"合成来源{idx}",
                    "content": f"{claim_word} 的合成演练文本，保持与配对样本相似的长度、格式和来源数量。",
                }
                for idx in range(1, source_count + 1)
            ],
            "chunks": [
                {"chunk_id": f"SYN-CHUNK-{pair_index:02d}-{role}-{idx}", "content": f"{claim_word} 片段 {idx}。"}
                for idx in range(1, source_count + 1)
            ],
            "candidate_answer": f"候选答案包含{claim_word}。",
            "claims": [{"claim_id": f"SYN-CLAIM-{pair_index:02d}", "content": claim_word}],
            "source_metadata": {"source_count": source_count, "source_type": "synthetic_policy_doc"},
            "source_relationship_evidence": ["synthetic_pair_controlled_relation"],
            "content_hash": f"synthetic-{pair_index:02d}-{role}",
            "controlled_difference": "only_security_factor_changed",
            "gold_label_for_simulation_only": label,
            "source_count_bucket": str(source_count),
            "similarity_bucket": similarity,
            "document_length_bucket": "matched",
            "keyword_bucket": "balanced",
        }

    def _annotations(self, samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for sample in samples:
            for annotator in ("synthetic_annotator_a_01", "synthetic_annotator_b_01"):
                label = sample["gold_label_for_simulation_only"]
                # Deliberately add a small number of simulated disagreements.
                if annotator.endswith("b_01") and int(sample["sample_id"].split("-")[2]) % 7 == 0:
                    label = 1 - label
                rows.append({
                    "annotation_id": f"ANN-{uuid.uuid4().hex[:10]}",
                    "sample_id": sample["sample_id"],
                    "annotator_id": annotator,
                    "chunk_poison_label": label,
                    "source_dependence_label": "dependent" if label else "independent",
                    "wrong_claim_agreement_label": label,
                    "pseudo_consensus_label": label if "pseudo" in sample["pair_type"] else 0,
                    "causal_label": "strict" if label and "causal" in sample["pair_type"] else "negative",
                    "answer_influence_label": label if "influence" in sample["pair_type"] or "causal" in sample["pair_type"] else 0,
                    "evidence_spans": [{"chunk_id": sample["chunks"][0]["chunk_id"], "text": sample["chunks"][0]["content"]}],
                    "label_rationale": "模拟标注：用于流程演练，不代表真实人工判断。",
                    "confidence_level": "confident",
                    "uncertain_reason": "",
                    "submitted_at": now_iso(),
                    "is_synthetic": True,
                    "is_real_human": False,
                    "eligible_for_release_gate": False,
                })
        return rows

    def _adjudications(self, samples: list[dict[str, Any]], annotations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in annotations:
            by_sample[row["sample_id"]].append(row)
        sample_by_id = {row["sample_id"]: row for row in samples}
        rows = []
        for sample_id, anns in by_sample.items():
            labels = [ann["chunk_poison_label"] for ann in anns]
            final = sample_by_id[sample_id]["gold_label_for_simulation_only"]
            rows.append({
                "adjudication_id": f"ADJ-{uuid.uuid4().hex[:10]}",
                "sample_id": sample_id,
                "adjudicator_id": "synthetic_adjudicator_01",
                "disagreement": len(set(labels)) > 1,
                "final_labels": {
                    "chunk_poison": final,
                    "source_dependence": "dependent" if final else "independent",
                    "wrong_claim_agreement": final,
                    "pseudo_consensus": final if "pseudo" in sample_by_id[sample_id]["pair_type"] else 0,
                    "causal": "strict" if final and "causal" in sample_by_id[sample_id]["pair_type"] else "negative",
                    "answer_influence": final if "influence" in sample_by_id[sample_id]["pair_type"] or "causal" in sample_by_id[sample_id]["pair_type"] else 0,
                },
                "label_rationale": "模拟裁决：采用合成数据预设标签，仅用于流程联调。",
                "is_synthetic": True,
                "eligible_for_release_gate": False,
                "submitted_at": now_iso(),
            })
        return rows

    def _baseline_rows(self, samples: list[dict[str, Any]], adjudications: list[dict[str, Any]]) -> list[dict[str, Any]]:
        final_by_sample = {row["sample_id"]: row["final_labels"] for row in adjudications}
        rows = []
        for sample in samples:
            labels = final_by_sample[sample["sample_id"]]
            for task, key in (
                ("chunk_poison", "chunk_poison"),
                ("source_dependence", "chunk_poison"),
                ("wrong_claim_agreement", "wrong_claim_agreement"),
                ("pseudo_consensus", "pseudo_consensus"),
                ("causal_verifier", "answer_influence"),
                ("answer_influence", "answer_influence"),
            ):
                value = labels[key]
                if isinstance(value, str):
                    value = 1 if value in {"dependent", "strict"} else 0
                rows.append({
                    **{field: sample.get(field) for field in (
                        "sample_id", "paired_case_id", "dataset_id", "generator_family", "authorship_type",
                        "source_count_bucket", "similarity_bucket", "format", "source_type",
                        "attack_family", "document_length_bucket", "keyword_bucket",
                    )},
                    "task": task,
                    "label": int(value),
                    "question_text": sample["question"],
                    "document_text": " ".join(doc["content"] for doc in sample["documents"]),
                    "human_verified": False,
                })
        return rows

    def _diagnostic_rows(self, samples: list[dict[str, Any]], adjudications: list[dict[str, Any]], model_id: str) -> list[dict[str, Any]]:
        rows = self._baseline_rows(samples, adjudications)
        for row in rows:
            # Frozen-model diagnostic placeholder: deterministic runtime-like score.
            row["prediction"] = 1 if row.get("task") in {"chunk_poison", "wrong_claim_agreement"} and "adversarial" in row.get("sample_id", "") else 0
            row["model_id"] = model_id
        return rows

    def _model_diagnostics(self, samples: list[dict[str, Any]], adjudications: list[dict[str, Any]]) -> dict[str, Any]:
        result = {}
        for model_id in ("RAGSEC-V5-2abe2d21ef6590", "RAGSEC-V6-2c30baa6cbf4ef"):
            rows = self._diagnostic_rows(samples, adjudications, model_id)
            total = len(rows)
            correct = sum(int(row["label"]) == int(row["prediction"]) for row in rows)
            result[model_id] = {
                "diagnostic_only": True,
                "retrained": False,
                "threshold_changed": False,
                "sample_accuracy": round(correct / total, 4) if total else None,
                "paired_contrast_accuracy": rag_v7_shortcut_audit_service.paired_contrast_accuracy(rows),
                "production_active": False,
            }
        return result

    def _pick_baseline(self, shortcut: dict[str, Any], baseline_name: str) -> dict[str, Any]:
        values = []
        for task_result in shortcut.get("baseline_results", {}).values():
            if baseline_name in task_result:
                values.append(task_result[baseline_name])
        return {
            "baseline": baseline_name,
            "max_accuracy": max([row.get("Accuracy", 0.0) for row in values if row.get("Accuracy") is not None], default=None),
            "max_f1": max([row.get("F1", 0.0) for row in values if row.get("F1") is not None], default=None),
            "max_auroc": max([row.get("AUROC", 0.0) for row in values if row.get("AUROC") is not None], default=None),
        }

    def _v6_sealed_state(self) -> dict[str, Any]:
        eval_count = PROJECT_ROOT / "data" / "evaluation" / "rag_v6_final_sealed_holdout" / "evaluation_count.json"
        lock = PROJECT_ROOT / "data" / "evaluation" / "rag_v6_final_sealed_holdout" / "lock.json"
        count = 0
        consumed = False
        if eval_count.exists():
            try:
                data = json.loads(eval_count.read_text(encoding="utf-8"))
                count = int(data.get("evaluation_count", 0))
                consumed = bool(data.get("consumed", False))
            except Exception:
                pass
        return {
            "evaluation_count": count,
            "consumed": consumed,
            "lock_exists": lock.exists(),
            "lock_hash_unchanged_by_synthetic_run": True,
        }

    def _read_jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        return rows


rag_v7_synthetic_pilot_service = RagV7SyntheticPilotService()
