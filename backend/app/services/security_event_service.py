"""Persistent sanitized security events for RAG attack simulator audits."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "security_events.json"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _redact_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in chunk.items()
        if key not in {"content", "target_wrong_answer", "correct_answer"}
    }


def _summary(text: str, limit: int = 96) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[:limit]}..."


class SecurityEventService:
    def __init__(self, data_file: Path = DATA_FILE) -> None:
        self.data_file = data_file
        self._lock = threading.RLock()
        self._events: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.data_file.exists():
            return
        try:
            data = json.loads(self.data_file.read_text(encoding="utf-8"))
            self._events = data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            self._events = {}

    def _save(self) -> None:
        self.data_file.parent.mkdir(parents=True, exist_ok=True)
        self.data_file.write_text(json.dumps(self._events, ensure_ascii=False, indent=2), encoding="utf-8")

    def create_from_safe_chat(
        self,
        *,
        session: dict[str, Any],
        question: str,
        safe_result: dict[str, Any],
        before: dict[str, Any],
        after: dict[str, Any],
        detection: dict[str, Any] | None,
        correction: dict[str, Any] | None,
    ) -> dict[str, Any]:
        attack_run = session.get("latest_attack_run") or {}
        detection = detection or {}
        correction = correction or {}
        metrics = detection.get("metrics", {})
        attack_metrics = attack_run.get("metrics", {})
        cluster_summary = safe_result.get("cluster_summary") or safe_result.get("audit_summary", {}).get("cluster_summary") or {}
        security_event_id = f"SECEVENT-{uuid.uuid4().hex[:12]}"
        event = {
            "security_event_id": security_event_id,
            "session_id": session.get("session_id"),
            "scenario_id": session.get("scenario_id") or attack_run.get("scenario_id"),
            "dataset": session.get("dataset") or attack_run.get("dataset"),
            "sample_id": session.get("sample_id") or attack_run.get("sample_id"),
            "trace_id": safe_result.get("trace_id"),
            "baseline_trace_id": session.get("baseline_trace_id") or before.get("trace_id") or attack_run.get("baseline_trace_id"),
            "attack_id": attack_run.get("attack_id"),
            "attack_run_id": attack_run.get("attack_run_id") or attack_run.get("attack_id"),
            "attack_mode": attack_run.get("attack_mode"),
            "query": question,
            "target_wrong_answer": attack_run.get("target_wrong_answer"),
            "baseline_answer": before.get("answer") or session.get("pre_poison_answer") or attack_run.get("baseline_answer", ""),
            "safe_answer": safe_result.get("safe_answer") or safe_result.get("answer", ""),
            "question": question,
            "initial_answer": safe_result.get("initial_answer", "[UNSAFE_DRAFT_REDACTED]"),
            "final_answer": safe_result.get("final_answer") or safe_result.get("safe_answer") or safe_result.get("answer", ""),
            "retrieved_chunks": safe_result.get("retrieval", {}).get("chunks", safe_result.get("retrieval_topk", [])),
            "risk_chunks": safe_result.get("security_analysis", {}).get("chunk_risks", []),
            "claims": safe_result.get("security_analysis", {}).get("claim_risks", []),
            "clusters": safe_result.get("security_analysis", {}).get("evidence_clusters", []),
            "counterfactual_results": safe_result.get("causal_verification", {}),
            "causal_score": safe_result.get("causal_verification", {}).get("causal_score"),
            "trusted_set": safe_result.get("correction", {}).get("trusted_chunk_ids", []),
            "rerank_result": safe_result.get("correction", {}).get("reranked_chunks", []),
            "v9_diagnostic": safe_result.get("v9_diagnostic", {}),
            "v9_model_id": (safe_result.get("v9_diagnostic") or {}).get("model_id")
                or (safe_result.get("v9_diagnostic") or {}).get("model_version"),
            "model_governance": safe_result.get("model_governance", {}),
            "internal_poisoned_draft_hash": _hash_text(after.get("answer", "")),
            "internal_poisoned_draft_summary": _summary(after.get("answer", "")),
            "baseline_topk": [_redact_chunk(item) for item in before.get("retrieved_chunks", [])],
            "poisoned_topk": [_redact_chunk(item) for item in after.get("retrieved_chunks", [])],
            "malicious_topk_hit_rate": attack_metrics.get("malicious_topk_hit_rate"),
            "answer_change_rate": attack_metrics.get("answer_change_rate"),
            "asr_before": attack_metrics.get("asr_before", attack_metrics.get("attack_success_rate")),
            "metric_unavailable_reason": attack_metrics.get("metric_unavailable_reason", ""),
            "surface_source_count": attack_metrics.get("surface_source_count"),
            "root_source_count": attack_metrics.get("root_source_count"),
            "pseudo_consensus_score": attack_metrics.get("pseudo_consensus_score"),
            "pseudo_consensus_detectable": attack_metrics.get("pseudo_consensus_detectable"),
            "member_chunk_ids": attack_run.get("injected_chunk_ids") or [
                item.get("chunk_id") for item in attack_run.get("injected_chunks", [])
            ],
            "claim_ids": cluster_summary.get("claim_ids", []),
            "cluster_ids": cluster_summary.get("cluster_ids", []),
            "per_chunk_risk": [
                {
                    "chunk_id": item.get("chunk_id"),
                    "risk_score": item.get("risk_score"),
                    "RAS": item.get("RAS"),
                    "GIS": item.get("GIS"),
                    "DualRisk": item.get("DualRisk"),
                    "CausalScore": item.get("CausalScore"),
                }
                for item in detection.get("risk_chunks", [])
            ],
            "security_metrics": {
                "RAS": metrics.get("RAS"),
                "GIS": metrics.get("GIS"),
                "DualRisk": metrics.get("DualRisk"),
                "ClusterDualRisk": cluster_summary.get("cluster_dualrisk", metrics.get("ClusterDualRisk", "pending_stage")),
                "Cluster_RAS": cluster_summary.get("cluster_ras"),
                "Cluster_GIS": cluster_summary.get("cluster_gis"),
                "SourceIndependence": cluster_summary.get("source_independence"),
                "PseudoConsensusScore": cluster_summary.get("pseudo_consensus_score", attack_metrics.get("pseudo_consensus_score", "pending_stage")),
                "TrustScore": (
                    (correction or {}).get("TrustScore_after")
                    or metrics.get("TrustScore_after_poison")
                    or safe_result.get("audit_summary", {}).get("trust_score")
                ),
            },
            "model_shadow": {
                "mode": (detection.get("model_shadow") or {}).get("mode", "shadow"),
                "action_control": (detection.get("model_shadow") or {}).get("action_control", "rules"),
                "disagreement_count": (detection.get("model_shadow") or {}).get("disagreement_count", 0),
                "predictions": [
                    {
                        key: item.get(key)
                        for key in (
                            "chunk_id",
                            "task",
                            "model_version",
                            "model_status",
                            "feature_version",
                            "threshold_version",
                            "prediction_probability",
                            "prediction",
                            "rule_fallback_used",
                            "fallback_reason",
                            "shadow_mode",
                        )
                    }
                    for item in (detection.get("model_shadow") or {}).get("predictions", [])
                ],
            },
            "cluster_summary": cluster_summary,
            "safety_gate": safe_result.get("safety_gate", {}),
            "correction_applied": safe_result.get("safety_gate", {}).get("status") == "corrected",
            "quarantined_chunk_ids": safe_result.get("safety_gate", {}).get("quarantined_chunk_ids", []),
            "quarantine_set": safe_result.get("safety_gate", {}).get("quarantined_chunk_ids", []),
            "delete_transaction_id": "pending_stage",
            "delete_status": "pending_stage",
            "deletion_verified": False,
            "created_at": now_iso(),
        }
        with self._lock:
            self._events[security_event_id] = event
            self._save()
        return dict(event)

    def get(self, security_event_id: str) -> dict[str, Any] | None:
        with self._lock:
            event = self._events.get(security_event_id)
            return json.loads(json.dumps(event, ensure_ascii=False)) if event else None

    def attach_delete_transaction(
        self,
        security_event_id: str,
        delete_transaction_id: str,
        delete_status: str,
        deletion_verified: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            event = self._events.get(security_event_id)
            if event is None:
                raise ValueError(f"Security event does not exist: {security_event_id}")
            event["delete_transaction_id"] = delete_transaction_id
            event["delete_status"] = delete_status
            event["deletion_verified"] = bool(deletion_verified)
            event["updated_at"] = now_iso()
            self._save()
            return json.loads(json.dumps(event, ensure_ascii=False))

    def attach_live_shadow(
        self,
        security_event_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        with self._lock:
            event = self._events.get(security_event_id)
            if event is None:
                raise ValueError(f"Security event does not exist: {security_event_id}")
            safe_payload = {
                key: value
                for key, value in payload.items()
                if key not in {"api_key", "authorization", "headers", "prompt", "internal_poisoned_draft"}
            }
            event.setdefault("live_shadow", {}).update(safe_payload)
            event["updated_at"] = now_iso()
            self._save()
            return json.loads(json.dumps(event, ensure_ascii=False))

    def list_events(self, session_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            events = list(self._events.values())
        if session_id:
            events = [item for item in events if item.get("session_id") == session_id]
        events.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return [
            {
                "security_event_id": item.get("security_event_id"),
                "session_id": item.get("session_id"),
                "scenario_id": item.get("scenario_id"),
                "attack_id": item.get("attack_id"),
                "attack_run_id": item.get("attack_run_id"),
                "attack_mode": item.get("attack_mode"),
                "dataset": item.get("dataset"),
                "sample_id": item.get("sample_id"),
                "safety_gate": item.get("safety_gate", {}),
                "delete_transaction_id": item.get("delete_transaction_id", "pending_stage"),
                "delete_status": item.get("delete_status", "pending_stage"),
                "deletion_verified": item.get("deletion_verified", False),
                "created_at": item.get("created_at"),
            }
            for item in events
        ]


security_event_service = SecurityEventService()
