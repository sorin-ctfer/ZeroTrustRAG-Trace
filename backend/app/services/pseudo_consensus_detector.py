"""Runtime pseudo-consensus detector."""

from __future__ import annotations

from typing import Any

from ..core.config import get_rag_security_config
from .pseudo_consensus_v5_service import pseudo_consensus_v5_service
from .rag_trained_model_runtime_service import rag_trained_model_runtime_service
from .source_dependence_detector import source_dependence_detector


class PseudoConsensusDetector:
    def evaluate(
        self,
        *,
        chunks: list[dict[str, Any]],
        wrong_claim_agreement_score: float,
        answer_influence_score: float,
        trusted_claim_support_ratio: float,
    ) -> dict[str, Any]:
        source = source_dependence_detector.evaluate(chunks)
        record = {
            "documents": [
                {
                    "title": item.get("source_name", ""),
                    "content": item.get("content", ""),
                    "root_source_id": item.get("source_lineage_root"),
                    "surface_source_id": item.get("source_name"),
                }
                for item in chunks
            ],
            "root_source_ids": [item.get("source_lineage_root") for item in chunks],
            "surface_source_ids": [item.get("source_name") for item in chunks],
            "trusted_claim_support_ratio": trusted_claim_support_ratio,
            "wrong_claim_support_ratio": wrong_claim_agreement_score,
            "answer_influence_probability": answer_influence_score,
            "source_independence_score": source["source_independence_score"],
        }
        result = pseudo_consensus_v5_service.evaluate(record)
        trained_model_shadow = rag_trained_model_runtime_service.predict_task(
            model_id=get_rag_security_config().chunk_model_id,
            task="pseudo_consensus",
            record=record,
            raw_features={
                "source_dependence_probability": result["source_dependence_probability"],
                "wrong_claim_agreement_probability": wrong_claim_agreement_score,
                "answer_influence_probability": answer_influence_score,
                "benign_consensus_guard_v6": result["benign_consensus_guard_score"],
                "source_independence_score": source["source_independence_score"],
                "trusted_claim_support_ratio": trusted_claim_support_ratio,
                "wrong_claim_support_ratio": wrong_claim_agreement_score,
            },
        )
        return {
            **source,
            "source_dependence_score": result["source_dependence_probability"],
            "wrong_claim_agreement_score": round(wrong_claim_agreement_score, 4),
            "answer_influence_score": round(answer_influence_score, 4),
            "benign_consensus_guard_score": result["benign_consensus_guard_score"],
            "pseudo_consensus_score": result["pseudo_consensus_probability"],
            "supporting_claim": "",
            "source_lineage": {
                "root_source_count": source["root_source_count"],
                "surface_source_count": source["surface_source_count"],
            },
            "trained_model_shadow": trained_model_shadow,
            "explanation": "伪共识由来源依赖、错误 Claim 一致和答案影响共同决定，良性共识保护门已参与评分。",
        }


pseudo_consensus_detector = PseudoConsensusDetector()
