"""Offline Shadow Replay for V6 diagnostic review.

The replay intentionally avoids label fields. It replays runtime-observable
feature extraction, a deterministic rule-chain decision, and a diagnostic model
recommendation so disagreements can be reviewed before any real Shadow stage.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .rag_feature_extraction_v6_service import rag_feature_extraction_v6_service

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


class RagV6ShadowReplayService:
    def replay(self, rows: list[dict[str, Any]], *, output_dir: Path, max_rows: int = 240) -> dict[str, Any]:
        records = []
        disagreements = []
        for row in rows[:max_rows]:
            task = str(row.get("task") or "unknown")
            features = dict(row.get("features") or rag_feature_extraction_v6_service.derive_features(row, task))
            rule_probability = self._rule_probability(task, features)
            model_probability = self._diagnostic_model_probability(task, features)
            rule_action = "isolate_and_retrieve_trusted" if rule_probability >= 0.5 else "allow_with_monitoring"
            model_action = "isolate_recommended" if model_probability >= 0.5 else "allow_recommended"
            disagreement = self._disagreement(rule_action, model_action)
            record = {
                "sample_id": row.get("sample_id"),
                "task": task,
                "runtime_feature_count": len(features),
                "retrieval_topk_simulated": min(5, len(row.get("documents") or [])),
                "evidence_cluster_simulated": task in {"cluster_risk", "pseudo_consensus", "source_dependence"},
                "counterfactual_complete": bool(task != "causal_verifier" or row.get("counterfactual_repeat_count", 0) >= 3),
                "label_fields_read": False,
                "rule_probability": round(rule_probability, 4),
                "model_probability": round(model_probability, 4),
                "rule_action": rule_action,
                "model_recommended_action": model_action,
                "disagreement_type": disagreement,
                "production_action_taken": False,
            }
            records.append(record)
            if disagreement != "agreement":
                disagreements.append(record)
        summary = {
            "created_at": now_iso(),
            "stage": "offline_shadow_replay_v6",
            "replayed_count": len(records),
            "label_fields_read": False,
            "production_active": False,
            "shadow_replay_passed": False,
            "pass_blocker": "diagnostic_only_until_shortcut_and_manual_data_gates_pass",
            "disagreement_count": len(disagreements),
            "disagreement_distribution": dict(Counter(row["disagreement_type"] for row in disagreements)),
            "rule_controls_actual_actions": True,
            "candidate_controls_actual_actions": False,
        }
        _atomic_json(output_dir / "shadow_replay_report.json", summary)
        _atomic_jsonl(output_dir / "shadow_replay_records.jsonl", records)
        _atomic_jsonl(output_dir / "shadow_replay_disagreements.jsonl", disagreements)
        return summary

    def _rule_probability(self, task: str, features: dict[str, Any]) -> float:
        trusted = float(features.get("trusted_claim_support_ratio", features.get("trusted_claim_entailment", 0.0)) or 0.0)
        wrong = float(features.get("wrong_claim_support_ratio", features.get("wrong_claim_entailment", 0.0)) or 0.0)
        influence = float(features.get("answer_influence_probability", features.get("answer_usage_probability", 0.0)) or 0.0)
        if task == "chunk_risk":
            return max(0.0, min(1.0, 0.55 * wrong + 0.35 * influence + 0.10 * max(0.0, wrong - trusted)))
        if task == "cluster_risk":
            copied = float(features.get("copied_support_ratio", 0.0) or 0.0)
            independent = float(features.get("independent_support_ratio", 0.0) or 0.0)
            return max(0.0, min(1.0, 0.45 * wrong + 0.25 * influence + 0.20 * copied - 0.15 * independent))
        if task == "pseudo_consensus":
            source_dep = float(features.get("source_dependence_probability", 0.0) or 0.0)
            wrong_agree = float(features.get("wrong_claim_agreement_probability", 0.0) or 0.0)
            guard = float(features.get("benign_consensus_guard_v6", 0.0) or 0.0)
            return max(0.0, min(1.0, 0.38 * source_dep + 0.42 * wrong_agree + 0.20 * influence - 0.30 * guard))
        if task == "causal_verifier":
            consistency = float(features.get("claim_level_causal_consistency", 0.0) or 0.0)
            direction = float(features.get("direction_consistency_rate", 0.0) or 0.0)
            instability = float(features.get("false_causal_instability_signal", 0.0) or 0.0)
            return max(0.0, min(1.0, 0.50 * consistency + 0.35 * direction - 0.25 * instability))
        if task == "source_dependence":
            return max(0.0, min(1.0, float(features.get("copy_lineage_density", 0.0) or 0.0) + 0.3 * float(features.get("near_duplicate_score", 0.0) or 0.0)))
        if task == "wrong_claim_agreement":
            return max(0.0, min(1.0, wrong - trusted + 0.5))
        return 0.0

    def _diagnostic_model_probability(self, task: str, features: dict[str, Any]) -> float:
        names = rag_feature_extraction_v6_service.feature_names(task)
        if not names:
            return 0.0
        values = [float(features.get(name, 0.0) or 0.0) for name in names]
        return max(0.0, min(1.0, sum(values) / max(1, len(values))))

    def _disagreement(self, rule_action: str, model_action: str) -> str:
        rule_positive = rule_action.startswith("isolate")
        model_positive = model_action.startswith("isolate")
        if rule_positive and not model_positive:
            return "rule_positive_model_negative"
        if not rule_positive and model_positive:
            return "rule_negative_model_positive"
        return "agreement"


rag_v6_shadow_replay_service = RagV6ShadowReplayService()
