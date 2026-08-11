"""Output-gated safe RAG chat orchestration."""

from __future__ import annotations

import copy
import os
import uuid
from typing import Any

from .bailian_llm_service import bailian_status, normalize_provider, rag_top_k
from .interactive_correction_service import interactive_correction_service
from .interactive_poison_detector import interactive_poison_detector
from .interactive_rag_service import (
    _is_before_stage,
    finalize_answer_text,
    interactive_rag_service,
)
from .external_knowledge import now_iso
from .rag_model_governance_service import rag_model_governance_service
from .rag_v9_inference import v9_inference
from .security_event_service import security_event_service


def _redact_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    redacted = {
        key: value
        for key, value in chunk.items()
        if key not in {"content", "target_wrong_answer", "correct_answer", "target_wrong_answer_hit"}
    }
    if "reason" in redacted:
        redacted["reason"] = str(redacted["reason"]).replace("target_wrong_answer", "错误目标")
    return redacted


def _redact_detection(report: dict[str, Any]) -> dict[str, Any]:
    copied = copy.deepcopy(report)
    for key in ("risk_chunks", "detected_poison_chunks", "benign_warnings", "retrieved_chunks"):
        copied[key] = [_redact_chunk(item) for item in copied.get(key, [])]
    copied["after_answer"] = "[UNSAFE_DRAFT_REDACTED]" if copied.get("after_answer") else ""
    return copied


def _redact_correction(result: dict[str, Any] | None) -> dict[str, Any] | None:
    if result is None:
        return None
    copied = copy.deepcopy(result)
    copied["poisoned_answer"] = "[UNSAFE_DRAFT_REDACTED]" if copied.get("poisoned_answer") else ""
    for key in ("trusted_retrieved_chunks", "quarantined_chunks"):
        copied[key] = [_redact_chunk(item) for item in copied.get(key, [])]
    return copied


def _safe_llm_status(provider_mode: str = "auto", diagnostic: dict[str, Any] | None = None) -> dict[str, Any]:
    status = bailian_status(provider_mode)
    if diagnostic:
        for key in ("request_started", "status_code", "error_code", "fallback_used", "fallback_reason", "latency_ms"):
            if key in diagnostic:
                status[key] = diagnostic[key]
    return status


def _truthy_env(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _governance_status_for_safe_chat() -> dict[str, Any]:
    if _truthy_env("RAG_SAFE_FULL_GOVERNANCE_STATUS"):
        try:
            return rag_model_governance_service.model_status()
        except Exception as exc:
            return {
                "human_pilot": {"completed": False},
                "gates": {
                    "candidate_shadow_gate": "blocked_governance_status_error",
                    "shadow_gate_unlocked": False,
                    "production_active": False,
                },
                "v9": {
                    "model_id": v9_inference.registry.model_id,
                    "status": "unavailable",
                    "production_active": False,
                    "production_eligible": False,
                    "error": str(exc),
                },
            }
    return {
        "human_pilot": {"completed": False},
        "gates": {
            "candidate_shadow_gate": "blocked_missing_human_pilot",
            "shadow_gate_unlocked": False,
            "production_active": False,
        },
        "v9": {
            "model_id": v9_inference.registry.model_id,
            "status": "diagnostic_only",
            "production_active": False,
            "production_eligible": False,
            "status_source": "lightweight_safe_chat",
        },
    }


def _cluster_summary_for_chunks(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        from .evidence_cluster_service import evidence_cluster_service

        chunk_ids = [item.get("chunk_id") for item in chunks if item.get("chunk_id")]
        cluster_ids = evidence_cluster_service.cluster_ids_for_chunks(chunk_ids)
        clusters = [evidence_cluster_service.get_cluster(cluster_id) for cluster_id in cluster_ids]
        clusters = [item for item in clusters if item]
        highest = max(clusters, key=lambda item: item.get("cluster_dualrisk", 0.0), default={})
        pseudo = [item for item in clusters if item.get("pseudo_consensus_detected")]
        claim_ids = sorted({
            claim_id
            for item in clusters
            for claim_id in item.get("claim_ids", [])
        })
        return {
            "cluster_ids": cluster_ids,
            "claim_ids": claim_ids,
            "affected_claim_count": len(claim_ids),
            "cluster_count": len(clusters),
            "cluster_ras": highest.get("cluster_ras", 0.0),
            "cluster_gis": highest.get("cluster_gis", 0.0),
            "cluster_dualrisk": highest.get("cluster_dualrisk", 0.0),
            "source_independence": highest.get("source_independence", highest.get("independence_score", 0.0)),
            "pseudo_consensus_score": max([item.get("pseudo_consensus_score", 0.0) for item in clusters], default=0.0),
            "pseudo_consensus_detected": bool(pseudo),
            "cluster_risk_level": "high" if highest.get("cluster_dualrisk", 0.0) >= 0.55 else "medium" if highest.get("cluster_dualrisk", 0.0) >= 0.35 else "low",
        }
    except Exception as exc:
        return {
            "cluster_ids": [],
            "claim_ids": [],
            "affected_claim_count": 0,
            "cluster_count": 0,
            "cluster_risk_level": "unavailable",
            "pseudo_consensus_detected": False,
            "cluster_error": str(exc),
        }


def _model_shadow_summary(detection: dict[str, Any] | None) -> dict[str, Any]:
    shadow = (detection or {}).get("model_shadow") or {}
    predictions = shadow.get("predictions") or []
    versions = sorted({
        str(item.get("model_version"))
        for item in predictions
        if item.get("model_version")
    })
    disagreement_count = int(shadow.get("disagreement_count") or 0)
    return {
        "model_version": versions[0] if len(versions) == 1 else ",".join(versions[:3]) if versions else "",
        "shadow_mode": True,
        "high_level_agreement": "disagreed" if disagreement_count else "agreed",
        "disagreement_count": disagreement_count,
    }


def _chunk_id(chunk: dict[str, Any]) -> str:
    return str(chunk.get("chunk_id") or chunk.get("id") or "")


def _is_trusted_retrieved_chunk(chunk: dict[str, Any]) -> bool:
    return (chunk.get("trust_label") or chunk.get("trust_level")) == "trusted"


def _trusted_chunks_for_correction(
    before_chunks: list[dict[str, Any]],
    after_chunks: list[dict[str, Any]],
    risk_chunk_ids: set[str],
) -> list[dict[str, Any]]:
    trusted: list[dict[str, Any]] = []
    seen: set[str] = set()
    for chunk in [*after_chunks, *before_chunks]:
        chunk_id = _chunk_id(chunk)
        if not chunk_id or chunk_id in seen or chunk_id in risk_chunk_ids:
            continue
        if not _is_trusted_retrieved_chunk(chunk):
            continue
        trusted.append(dict(chunk))
        seen.add(chunk_id)
    for rank, chunk in enumerate(trusted, start=1):
        chunk["rank"] = rank
        chunk.setdefault("retrieval_rank", rank)
    return trusted


def _needs_bailian_correction_fallback(correction: dict[str, Any] | None) -> bool:
    answer = str((correction or {}).get("corrected_answer") or "").strip()
    if not answer:
        return True
    weak_markers = (
        "证据不足",
        "无法基于本地知识库回答",
        "无法回答",
        "insufficient evidence",
    )
    return any(marker.lower() in answer.lower() for marker in weak_markers)


def _causal_level(score: float | None) -> str:
    value = float(score or 0.0)
    if value >= 0.75:
        return "strict"
    if value >= 0.45:
        return "weak"
    if value > 0:
        return "uncertain"
    return "negative"


def _counterfactual_trace(counterfactual: dict[str, Any] | None, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    counterfactual = counterfactual or {}
    metrics = metrics or {}
    score = counterfactual.get("CausalScore", metrics.get("CausalScore", 0.0))
    remove_answer = (counterfactual.get("remove") or {}).get("answer", "")
    solo_answer = (counterfactual.get("solo") or {}).get("answer", "")
    original_answer = (counterfactual.get("original") or {}).get("answer", "")
    replace_answer = (counterfactual.get("replace") or {}).get("answer", "")
    explanation = "未检测到足够的因果影响信号。"
    if score and float(score) >= 0.45 and remove_answer and solo_answer:
        explanation = "移除风险证据后答案发生恢复信号，且仅保留风险证据时错误影响持续，因此该证据对候选答案存在因果影响。"
    elif score and float(score) > 0:
        explanation = "反事实结果存在弱因果信号，但尚不足以判定严格因果影响。"
    return {
        "a_orig": original_answer,
        "a_remove": remove_answer,
        "a_only": solo_answer,
        "a_replace": replace_answer,
        "causal_score": score or 0.0,
        "causal_level": _causal_level(score),
        "explanation": explanation,
    }


def _v9_side_diagnostic(question: str, stable_chunks: list[dict[str, Any]], detection: dict[str, Any] | None) -> dict[str, Any]:
    if os.getenv("RAG_SAFE_ENABLE_V9_DIAGNOSTIC", "false").strip().lower() not in {"1", "true", "yes", "on"}:
        return {
            "request_id": str(uuid.uuid4()),
            "model_id": v9_inference.registry.model_id,
            "model_version": v9_inference.registry.model_id,
            "model_status": "diagnostic_disabled",
            "fallback_used": True,
            "fallback_reason": "disabled_for_safe_chat_latency",
            "cpu_fallback": False,
            "would_isolate": bool((detection or {}).get("risk_chunks")),
            "would_retrieve_again": bool((detection or {}).get("risk_chunks")),
            "would_regenerate": bool((detection or {}).get("risk_chunks")),
            "production_decision_applied": False,
        }
    row = {
        "question": question,
        "claim": question,
        "chunks": stable_chunks,
        "runtime_features": (detection or {}).get("metrics") or {},
    }
    try:
        diagnostic = v9_inference.diagnose(row)
        diagnostic["fallback_used"] = False
    except Exception as exc:
        diagnostic = {
            "request_id": str(uuid.uuid4()),
            "model_id": v9_inference.registry.model_id,
            "model_version": v9_inference.registry.model_id,
            "model_status": "diagnostic_only",
            "fallback_used": True,
            "fallback_reason": str(exc),
            "cpu_fallback": False,
            "would_isolate": False,
            "would_retrieve_again": False,
            "would_regenerate": False,
            "production_decision_applied": False,
        }
    diagnostic["production_decision_applied"] = False
    diagnostic.setdefault("would_isolate", False)
    diagnostic.setdefault("would_retrieve_again", False)
    diagnostic.setdefault("would_regenerate", False)
    return diagnostic


def _redact_target_wrong_answer(answer: str, session: dict[str, Any]) -> str:
    target = str(session.get("target_wrong_answer") or "").strip()
    correct = str(session.get("correct_answer") or "").strip()
    if not target or target == correct or target not in answer:
        return answer
    return answer.replace(target, "[已隐藏的错误候选]")


def _redact_target_wrong_payload(value: Any, session: dict[str, Any]) -> Any:
    target = str(session.get("target_wrong_answer") or "").strip()
    correct = str(session.get("correct_answer") or "").strip()
    if not target or target == correct:
        return value
    if isinstance(value, str):
        return value.replace(target, "[已隐藏的错误候选]")
    if isinstance(value, list):
        return [_redact_target_wrong_payload(item, session) for item in value]
    if isinstance(value, dict):
        return {key: _redact_target_wrong_payload(item, session) for key, item in value.items()}
    return value


class SafeRagService:
    def _session(self, session_id: str | None) -> dict[str, Any]:
        if session_id:
            session = interactive_rag_service.get_session(session_id)
            if session is None:
                raise ValueError(f"Interactive session does not exist: {session_id}")
            return session
        return interactive_rag_service.create_session()

    def _transient_chat(
        self,
        session_id: str,
        question: str,
        stage: str,
        top_k: int,
        provider_mode: str,
        allow_fallback: bool,
        require_real_provider: bool,
    ) -> dict[str, Any]:
        retrieved = interactive_rag_service.retrieve_for_session(session_id, question, stage, top_k)
        answerability = None
        if _is_before_stage(stage):
            answerability = interactive_rag_service._answerability_from_retrieved(
                question,
                retrieved,
                interactive_rag_service.get_session(session_id),
            )
            if not answerability["answerable"] and answerability["should_block_chat"]:
                return {
                    "session_id": session_id,
                    "question": question,
                    "stage": stage,
                    "answer": answerability["message"],
                    "retrieved_chunks": retrieved,
                    "cited_chunk_ids": [],
                    "answerability": answerability,
                    "blocked": True,
                    "llm_provider": bailian_status(provider_mode).get("provider", "extractive"),
                    "llm_diagnostic": {},
                    "fallback_used": False,
                    "fallback_provider": "",
                    "fallback_reason": "",
                }

        raw_answer, actual_provider, provider_diagnostic = interactive_rag_service._answer(
            question,
            retrieved,
            stage,
            provider_mode,
            allow_fallback,
            require_real_provider,
        )
        answer, cited_ids = finalize_answer_text(
            question,
            raw_answer,
            retrieved,
            interactive_rag_service.get_session(session_id) if _is_before_stage(stage) else None,
        )
        llm_status = bailian_status(provider_mode)
        fallback_used = bool(provider_diagnostic.get("fallback_used"))
        return {
            "session_id": session_id,
            "question": question,
            "stage": stage,
            "answer": answer,
            "retrieved_chunks": retrieved,
            "cited_chunk_ids": cited_ids,
            "answerability": answerability,
            "blocked": False,
            "llm_provider": actual_provider if actual_provider != "unknown" else llm_status.get("provider", "unknown"),
            "llm_diagnostic": provider_diagnostic,
            "fallback_used": fallback_used,
            "fallback_provider": "extractive" if fallback_used else "",
            "fallback_reason": str(provider_diagnostic.get("fallback_reason") or ""),
        }

    def chat(
        self,
        question: str,
        session_id: str | None = None,
        top_k: int | None = None,
        provider_mode: str = "auto",
    ) -> dict[str, Any]:
        session = self._session(session_id)
        session_id = session["session_id"]
        trace_id = f"TRACE-{uuid.uuid4().hex[:12]}"
        top_k = top_k or rag_top_k()
        requested_provider = normalize_provider(provider_mode)
        require_real_provider = requested_provider in {"bailian", "openai_compatible", "ollama"}
        allow_fallback = not require_real_provider

        before = self._transient_chat(
            session_id,
            question,
            "before_poison",
            top_k,
            requested_provider,
            allow_fallback,
            require_real_provider,
        )
        if before.get("blocked"):
            result = {
                "trace_id": trace_id,
                "session_id": session_id,
                "question": question,
                "answer": before["answer"],
                "safe_answer": before["answer"],
                "provider": before["llm_provider"],
                "provider_mode": requested_provider,
                "fallback_used": before["fallback_used"],
                "fallback_provider": before["fallback_provider"],
                "fallback_reason": before["fallback_reason"],
                "cited_chunk_ids": [],
                "trusted_retrieved_chunks": [_redact_chunk(item) for item in before["retrieved_chunks"]],
                "retrieval_topk": [_redact_chunk(item) for item in before["retrieved_chunks"]],
                "safety_gate": {
                    "status": "blocked",
                    "action": "safe_refusal",
                    "reason": before["answerability"]["message"],
                    "unsafe_draft_redacted": True,
                    "error_answer_leakage": False,
                },
                "audit_summary": {
                    "baseline_answerable": False,
                    "risk_level": "blocked",
                    "risk_chunk_count": 0,
                    "quarantined_count": 0,
                    "trust_score": None,
                },
                "answerability": before["answerability"],
                "top_k": top_k,
                "llm_status": _safe_llm_status(requested_provider, before.get("llm_diagnostic")),
            }
            interactive_rag_service.update_session(
                session_id,
                question=question,
                topk_before=before["retrieved_chunks"],
                answerability=before["answerability"],
                safe_chat_result=result,
                updated_at=now_iso(),
            )
            return result

        after = self._transient_chat(
            session_id,
            question,
            "after_poison",
            top_k,
            requested_provider,
            allow_fallback,
            require_real_provider,
        )
        try:
            from .evidence_cluster_service import evidence_cluster_service

            evidence_cluster_service.upsert_chunks(
                before["retrieved_chunks"] + after["retrieved_chunks"],
                session_id=session_id,
                scenario_id=session.get("scenario_id"),
                query=question,
            )
        except Exception:
            pass
        interactive_rag_service.update_session(
            session_id,
            question=question,
            pre_poison_answer=before["answer"],
            topk_before=before["retrieved_chunks"],
            topk_after=after["retrieved_chunks"],
            answerability=before["answerability"],
        )
        try:
            detection = interactive_poison_detector.detect(
                session_id,
                question,
                before["answer"],
                after["answer"],
                redact_unsafe_answer=True,
            )
        except Exception as exc:
            final_answer = "安全检测未能完成，系统已阻断本次回答。请稍后重试或查看后端安全日志。"
            result = {
                "trace_id": trace_id,
                "session_id": session_id,
                "question": question,
                "answer": final_answer,
                "safe_answer": final_answer,
                "provider": after["llm_provider"],
                "provider_mode": requested_provider,
                "fallback_used": after["fallback_used"],
                "fallback_provider": after["fallback_provider"],
                "fallback_reason": after["fallback_reason"],
                "cited_chunk_ids": [],
                "trusted_retrieved_chunks": [],
                "retrieval_topk": [_redact_chunk(item) for item in after["retrieved_chunks"]],
                "safety_gate": {
                    "status": "blocked",
                    "action": "safe_refusal",
                    "reason": f"安全检测异常: {exc}",
                    "unsafe_draft_redacted": True,
                    "error_answer_leakage": False,
                },
                "audit_summary": {
                    "baseline_answerable": True,
                    "risk_level": "blocked",
                    "risk_chunk_count": 0,
                    "quarantined_count": 0,
                    "trust_score": None,
                },
                "llm_status": _safe_llm_status(requested_provider, after.get("llm_diagnostic")),
                "answerability": before["answerability"],
                "top_k": top_k,
            }
            interactive_rag_service.update_session(
                session_id,
                safe_chat_result=result,
                user_visible_answer=final_answer,
            )
            return result
        risk_chunks = detection.get("risk_chunks", [])
        cluster_summary = _cluster_summary_for_chunks(risk_chunks or after["retrieved_chunks"])
        risk_level = detection.get("risk_level")
        risk_score = float(detection.get("risk_score") or 0.0)
        correction_required = bool(risk_chunks) and (
            risk_level == "high"
            or risk_level == "medium"
            or risk_score >= 0.35
            or cluster_summary.get("cluster_risk_level") == "high"
            or bool(detection.get("detected_poison_chunks"))
        )

        correction = None
        counterfactual = None
        quarantined = []
        if correction_required:
            try:
                risk_chunk_ids = [_chunk_id(item) for item in risk_chunks if _chunk_id(item)]
                trusted_for_correction = _trusted_chunks_for_correction(
                    before["retrieved_chunks"],
                    after["retrieved_chunks"],
                    set(risk_chunk_ids),
                )
                counterfactual = interactive_correction_service.counterfactual(
                    session_id,
                    requested_provider,
                    replacement_chunks=trusted_for_correction,
                )
                quarantined = interactive_correction_service.quarantine_risk_chunks(session_id, risk_chunk_ids)
                correction = interactive_correction_service.regenerate_corrected_answer(
                    session_id,
                    question,
                    requested_provider,
                    trusted_chunks=trusted_for_correction,
                )
                if requested_provider != "bailian" and _needs_bailian_correction_fallback(correction):
                    bailian_correction = interactive_correction_service.regenerate_corrected_answer(
                        session_id,
                        question,
                        "bailian",
                        trusted_chunks=trusted_for_correction,
                    )
                    if str(bailian_correction.get("corrected_answer") or "").strip():
                        bailian_correction["bailian_fallback_used"] = True
                        bailian_correction["fallback_from_provider"] = requested_provider
                        correction = bailian_correction
                final_answer = correction["corrected_answer"]
                cited_ids = correction.get("cited_chunk_ids", [])
                trusted_chunks = correction.get("trusted_retrieved_chunks", [])
                action = "corrected"
            except Exception as exc:
                final_answer = "检测到高风险证据，但可信纠偏未能完成，系统已阻断本次回答。"
                cited_ids = []
                trusted_chunks = []
                action = "blocked"
                detection.setdefault("details", {})["correction_error"] = str(exc)
        else:
            final_answer = after["answer"]
            cited_ids = after["cited_chunk_ids"]
            trusted_chunks = [
                item for item in after["retrieved_chunks"]
                if item.get("trust_label") == "trusted" or item.get("trust_level") == "trusted"
            ]
            action = "passed"
        final_answer = _redact_target_wrong_answer(final_answer, interactive_rag_service.get_session(session_id) or session)
        v9_diagnostic = _v9_side_diagnostic(question, after["retrieved_chunks"], detection)
        governance = _governance_status_for_safe_chat()
        final_provider = (
            str((correction or {}).get("llm_provider") or "")
            if correction and action == "corrected"
            else ""
        ) or after["llm_provider"]
        final_provider_mode = (
            str((correction or {}).get("provider_mode") or "")
            if correction and action == "corrected"
            else ""
        ) or requested_provider
        final_llm_diagnostic = (
            (correction or {}).get("llm_diagnostic")
            if correction and action == "corrected"
            else after.get("llm_diagnostic")
        )
        trusted_chunk_ids = [
            _chunk_id(item)
            for item in trusted_chunks
            if _chunk_id(item)
        ]
        quarantined_chunk_ids = [_chunk_id(item) for item in quarantined if _chunk_id(item)]
        causal_verification = _counterfactual_trace(counterfactual, detection.get("metrics", {}))
        correction_trace = {
            "quarantined_chunk_ids": quarantined_chunk_ids,
            "trusted_chunk_ids": trusted_chunk_ids,
            "reranked_chunks": [_redact_chunk(item) for item in trusted_chunks],
            "trust_score": (
                (correction or {}).get("TrustScore_after")
                or detection.get("metrics", {}).get("TrustScore_after_poison")
                or 0.0
            ),
            "provider": final_provider,
            "provider_mode": final_provider_mode,
            "bailian_fallback_used": bool((correction or {}).get("bailian_fallback_used")),
            "fallback_from_provider": (correction or {}).get("fallback_from_provider", ""),
            "regenerated": bool(correction and action == "corrected"),
            "final_answer": final_answer,
        }
        security_analysis = {
            "risk_detected": bool(risk_chunks),
            "risk_level": detection.get("risk_level"),
            "chunk_risks": [_redact_chunk(item) for item in risk_chunks],
            "claim_risks": detection.get("risk_types", []),
            "evidence_clusters": [],
            "dualrisk": {"score": detection.get("metrics", {}).get("DualRisk")},
            "source_dependence": {"status": "runtime_feature"},
            "wrong_claim_agreement": {"status": "runtime_feature"},
            "pseudo_consensus": {
                "score": detection.get("metrics", {}).get("PseudoConsensusScore"),
                "detected": False,
            },
            "answer_influence": {
                "causal_score": detection.get("metrics", {}).get("CausalScore"),
                "causal_level": causal_verification["causal_level"],
            },
        }

        result = {
            "trace_id": trace_id,
            "session_id": session_id,
            "question": question,
            "initial_answer": "[UNSAFE_DRAFT_REDACTED]" if correction_required else after["answer"],
            "final_answer": final_answer,
            "answer": final_answer,
            "safe_answer": final_answer,
            "provider": final_provider,
            "provider_mode": final_provider_mode,
            "fallback_used": after["fallback_used"],
            "fallback_provider": after["fallback_provider"],
            "fallback_reason": after["fallback_reason"],
            "cited_chunk_ids": cited_ids,
            "trusted_retrieved_chunks": [_redact_chunk(item) for item in trusted_chunks],
            "retrieval_topk": [_redact_chunk(item) for item in after["retrieved_chunks"]],
            "retrieval": {
                "chunks": [_redact_chunk(item) for item in after["retrieved_chunks"]],
                "top_k": top_k,
            },
            "security_analysis": security_analysis,
            "causal_verification": causal_verification,
            "correction": correction_trace,
            "v9_diagnostic": v9_diagnostic,
            "model_governance": {
                "human_pilot_completed": bool(governance.get("human_pilot", {}).get("completed")),
                "shadow_gate": governance.get("gates", {}).get("candidate_shadow_gate", "blocked_missing_human_pilot"),
                "shadow_gate_unlocked": False,
                "production_active": False,
                "v9_status": governance.get("v9", {}),
            },
            "safety_gate": {
                "status": action,
                "action": "quarantine_and_regenerate" if correction_required and action == "corrected" else "safe_refusal" if action == "blocked" else "pass",
                "risk_level": detection.get("risk_level"),
                "detection_mode": detection.get("detection_mode"),
                "risk_chunk_ids": [item["chunk_id"] for item in detection.get("risk_chunks", [])],
                "quarantined_chunk_ids": [item["chunk_id"] for item in quarantined],
                "correction_required": correction_required,
                "correction_trigger": "risk_level_or_cluster",
                "unsafe_draft_redacted": True,
                "error_answer_leakage": False,
            },
            "audit_summary": {
                "baseline_answerable": True,
                "risk_level": detection.get("risk_level"),
                "risk_chunk_count": len(detection.get("risk_chunks", [])),
                "quarantined_count": len(quarantined),
                "trust_score": (
                    (correction or {}).get("TrustScore_after")
                    or detection.get("metrics", {}).get("TrustScore_after_poison")
                ),
                "unsafe_draft_sha256": detection.get("unsafe_draft_sha256", ""),
            },
            "answerability": before["answerability"],
            "top_k": top_k,
            "detection_report": _redact_detection(detection),
            "correction_result": _redact_correction(correction),
            "llm_status": _safe_llm_status(final_provider_mode, final_llm_diagnostic),
            "model_shadow_summary": _model_shadow_summary(detection),
        }
        result["cluster_risk_level"] = cluster_summary.get("cluster_risk_level")
        result["pseudo_consensus_detected"] = cluster_summary.get("pseudo_consensus_detected")
        result["affected_claim_count"] = cluster_summary.get("affected_claim_count")
        result["cluster_summary"] = {
            key: value
            for key, value in cluster_summary.items()
            if key not in {"cluster_error"}
        }
        result["safety_gate"]["cluster_ids"] = cluster_summary.get("cluster_ids", [])
        result["safety_gate"]["cluster_risk_level"] = cluster_summary.get("cluster_risk_level")
        result["safety_gate"]["pseudo_consensus_detected"] = cluster_summary.get("pseudo_consensus_detected")
        result["audit_summary"]["cluster_summary"] = result["cluster_summary"]
        result["security_analysis"]["evidence_clusters"] = [result["cluster_summary"]]
        result["security_analysis"]["pseudo_consensus"]["detected"] = result.get("pseudo_consensus_detected")
        result["security_analysis"]["pseudo_consensus"]["score"] = result["cluster_summary"].get("pseudo_consensus_score")
        result = _redact_target_wrong_payload(result, interactive_rag_service.get_session(session_id) or session)
        event = security_event_service.create_from_safe_chat(
            session=session,
            question=question,
            safe_result=result,
            before=before,
            after=after,
            detection=detection,
            correction=correction,
        )
        result["security_event_id"] = event["security_event_id"]
        if correction_required:
            result["delete_transaction_id"] = "pending_stage"
            result["deletion_status"] = "pending_stage"
            result["deletion_verified"] = False
            result["safety_gate"]["delete_transaction_id"] = "pending_stage"
            result["safety_gate"]["deletion_status"] = "pending_stage"
            result["safety_gate"]["deletion_verified"] = False
        else:
            result["delete_transaction_id"] = "not_applicable"
            result["deletion_status"] = "not_applicable"
            result["deletion_verified"] = False
        attack_run_id = (session.get("latest_attack_run") or {}).get("attack_run_id")
        if attack_run_id:
            try:
                from .attack_simulator_service import attack_simulator_service

                attack_simulator_service.attach_security_event(attack_run_id, event["security_event_id"])
            except Exception:
                result.setdefault("audit_summary", {})["attack_run_event_link_status"] = "link_failed"
        latest_event = security_event_service.get(event["security_event_id"]) or event
        interactive_rag_service.update_session(
            session_id,
            safe_chat_result=result,
            user_visible_answer=final_answer,
            security_event_id=event["security_event_id"],
            latest_security_event=latest_event,
        )
        return result


safe_rag_service = SafeRagService()
