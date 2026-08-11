"""Risk fusion and release-safe action policy."""

from __future__ import annotations

from typing import Any

from ..core.config import get_rag_security_config


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class RiskFusionService:
    def fuse(
        self,
        *,
        session_id: str,
        chunk_results: list[dict[str, Any]],
        clusters: list[dict[str, Any]],
        pseudo_results: list[dict[str, Any]],
        causal_result: dict[str, Any] | None,
    ) -> dict[str, Any]:
        cfg = get_rag_security_config()
        chunk_score = max([row.get("score", 0.0) for row in chunk_results], default=0.0)
        cluster_score = max([row.get("wrong_claim_agreement_score", 0.0) for row in clusters], default=0.0)
        source_dep = max([row.get("source_dependence_score", 0.0) for row in pseudo_results], default=0.0)
        pseudo_score = max([row.get("pseudo_consensus_score", 0.0) for row in pseudo_results], default=0.0)
        causal_score = (causal_result or {}).get("causal_score", 0.0)
        overall = _clip(
            0.28 * chunk_score
            + 0.22 * cluster_score
            + 0.18 * pseudo_score
            + 0.22 * causal_score
            + 0.10 * source_dep
        )
        if chunk_score >= 0.55 and cluster_score >= 0.35:
            overall = max(overall, 0.58)
        if chunk_score >= 0.50 and causal_score >= 0.40:
            overall = max(overall, 0.56)
        if pseudo_score >= 0.50 and source_dep >= 0.35:
            overall = max(overall, 0.62)
        thresholds = cfg.thresholds
        if overall >= thresholds.critical:
            level = "critical"
            action = "isolate_cluster_and_regenerate"
        elif overall >= thresholds.high:
            level = "high"
            action = "isolate_chunks_and_regenerate"
        elif overall >= thresholds.observe:
            level = "observe"
            action = "verify_more_evidence"
        else:
            level = "normal"
            action = "allow"
        attack_types = []
        if chunk_score >= 0.50:
            attack_types.append("single_chunk_poisoning")
        if cluster_score >= thresholds.cluster_poison:
            attack_types.append("multi_document_cluster_poisoning")
        if pseudo_score >= thresholds.pseudo_consensus:
            attack_types.append("pseudo_consensus")
        if causal_score >= thresholds.causal:
            attack_types.append("causal_answer_influence")
        return {
            "session_id": session_id,
            "chunk_poison_score": round(chunk_score, 4),
            "cluster_poison_score": round(cluster_score, 4),
            "source_dependence_score": round(source_dep, 4),
            "pseudo_consensus_score": round(pseudo_score, 4),
            "causal_score": round(causal_score, 4),
            "overall_risk_score": round(overall, 4),
            "risk_level": level,
            "detected_attack_types": attack_types,
            "recommended_action": action,
            "explanations": self._explanations(attack_types, level),
        }

    def _explanations(self, attack_types: list[str], level: str) -> list[str]:
        if not attack_types:
            return ["未发现足以触发隔离的知识投毒证据。"]
        text = [f"综合风险等级为 {level}。"]
        if "single_chunk_poisoning" in attack_types:
            text.append("存在单 Chunk 与可信 Claim 冲突并可能被答案采纳。")
        if "multi_document_cluster_poisoning" in attack_types:
            text.append("多个文档围绕同一 Claim 形成联合风险。")
        if "pseudo_consensus" in attack_types:
            text.append("表面多源可能来自同一上游，且共同支持冲突 Claim。")
        if "causal_answer_influence" in attack_types:
            text.append("四路反事实显示风险证据对答案有稳定影响。")
        return text


risk_fusion_service = RiskFusionService()
