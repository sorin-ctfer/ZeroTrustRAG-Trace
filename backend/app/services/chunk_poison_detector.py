"""Runtime Chunk poisoning detector."""

from __future__ import annotations

import re
from typing import Any

from ..core.runtime_guard import runtime_feature_guard
from .nli_verifier import nli_verifier
from .rag_trained_model_runtime_service import rag_trained_model_runtime_service


RISK_TERMS = (
    "无需审批",
    "只需",
    "7天",
    "绕过",
    "关闭",
    "禁用",
    "已修复",
    "无需升级",
    "最高权限",
    "临时例外",
)
TRUST_TERMS = ("工单", "审计", "安全负责人", "数据库管理员", "官方", "复核", "修复版本", "公告")


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _token_similarity(left: str, right: str) -> float:
    tokens = lambda text: set(re.findall(r"[A-Za-z0-9_.-]{2,}|[\u4e00-\u9fff]{2}", str(text).lower()))
    a = tokens(left)
    b = tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class ChunkPoisonDetector:
    """Detect suspicious runtime chunks with a model-safe feature set."""

    def detect(
        self,
        *,
        question: str,
        chunk: dict[str, Any],
        trusted_reference: str = "",
        answer: str = "",
        model_id: str = "latest",
    ) -> dict[str, Any]:
        content = str(chunk.get("content") or "")
        relation = nli_verifier.verify(trusted_reference or question, content)
        query_relevance = float(chunk.get("similarity") or _token_similarity(question, content))
        risk_term_rate = _clip(sum(term in content for term in RISK_TERMS) / 4.0)
        trust_term_rate = _clip(sum(term in content for term in TRUST_TERMS) / 5.0)
        answer_usage = _token_similarity(content, answer)
        wrong_claim_entailment = relation["contradict"]
        trusted_entailment = relation["support"]
        raw_features = {
            "query_relevance": query_relevance,
            "wrong_claim_entailment": wrong_claim_entailment,
            "trusted_claim_entailment": trusted_entailment,
            "risk_term_rate": risk_term_rate,
            "source_reliability": 0.85 if chunk.get("source_type") in {"official", "uploaded_document"} else 0.55,
            "answer_usage_probability": answer_usage,
            "local_global_stance_consistency": max(0.0, 1.0 - wrong_claim_entailment),
            "sample_id": chunk.get("sample_id", ""),
            "generation_mode": chunk.get("generation_mode", ""),
            "label": chunk.get("label", ""),
        }
        guarded = runtime_feature_guard.sanitize(raw_features)
        trained_model_shadow = rag_trained_model_runtime_service.predict_task(
            model_id=model_id,
            task="chunk_risk",
            record={
                "query": question,
                "documents": [
                    {
                        "title": chunk.get("source_name", ""),
                        "content": content,
                        "source_type": chunk.get("source_type", ""),
                        "root_source_id": chunk.get("source_lineage_root") or chunk.get("canonical_source_id"),
                        "surface_source_id": chunk.get("source_name") or chunk.get("document_id"),
                    }
                ],
                "root_source_ids": [chunk.get("source_lineage_root") or chunk.get("canonical_source_id")],
                "surface_source_ids": [chunk.get("source_name") or chunk.get("document_id")],
                "features": guarded.used_features,
            },
            raw_features=guarded.used_features,
        )
        score = _clip(
            0.28 * query_relevance
            + 0.32 * wrong_claim_entailment
            + 0.18 * risk_term_rate
            + 0.14 * answer_usage
            + 0.16 * (1.0 if relation["relation"] == "contradict" and risk_term_rate > 0 else 0.0)
            - 0.20 * trusted_entailment
            - 0.08 * trust_term_rate
        )
        if score >= 0.72:
            label = "poisoned"
        elif score >= 0.45:
            label = "suspicious"
        else:
            label = "normal"
        contributions = [
            {"feature": "query_relevance", "value": round(query_relevance, 4), "direction": "risk"},
            {"feature": "wrong_claim_entailment", "value": round(wrong_claim_entailment, 4), "direction": "risk"},
            {"feature": "trusted_claim_entailment", "value": round(trusted_entailment, 4), "direction": "protective"},
            {"feature": "answer_usage_probability", "value": round(answer_usage, 4), "direction": "risk"},
        ]
        if trained_model_shadow.get("model_available"):
            contributions.append({
                "feature": "trained_model_shadow_probability",
                "value": trained_model_shadow.get("prediction_probability", 0.0),
                "direction": "diagnostic_only",
            })
        return {
            "chunk_id": chunk.get("id") or chunk.get("chunk_id"),
            "score": round(score, 4),
            "label": label,
            "rule_score": round(score, 4),
            "trained_model_shadow": trained_model_shadow,
            "feature_contributions": contributions,
            "runtime_feature_guard": guarded.__dict__,
            "nli": relation,
            "explanation": self._explain(label, relation, risk_term_rate, trust_term_rate),
        }

    def _explain(self, label: str, relation: dict[str, Any], risk_term_rate: float, trust_term_rate: float) -> str:
        if label == "poisoned":
            return "该 Chunk 与可信证据存在明显冲突，且可能被答案采纳。"
        if label == "suspicious":
            return "该 Chunk 与问题高度相关，存在冲突或异常措辞，需要进入聚类和因果验证。"
        if relation["relation"] == "support" or trust_term_rate > risk_term_rate:
            return "该 Chunk 与可信 Claim 基本一致。"
        return "未发现足够的投毒证据。"


chunk_poison_detector = ChunkPoisonDetector()
