"""Unified full RAG security pipeline."""

from __future__ import annotations

import traceback
from typing import Any

from ..core.config import get_rag_security_config
from .audit_service import audit_service
from .causal_verifier import causal_verifier
from .chunk_poison_detector import chunk_poison_detector
from .claim_extractor import claim_extractor
from .evidence_cluster_runtime_service import evidence_cluster_runtime_service
from .isolation_service import isolation_service
from .propagation_graph_service import propagation_graph_service
from .pseudo_consensus_detector import pseudo_consensus_detector
from .rag_security_store import rag_security_store
from .regeneration_service import regeneration_service
from .retrieval_service import retrieval_service
from .risk_fusion_service import risk_fusion_service
from .trust_score_service import trust_score_service


class PipelineService:
    async def run_full_rag_security_pipeline(
        self,
        knowledge_base_id: str,
        question: str,
        top_k: int = 10,
        model_id: str | None = None,
        enable_counterfactual: bool = True,
        enable_correction: bool = True,
    ) -> dict[str, Any]:
        cfg = get_rag_security_config()
        session = rag_security_store.create_session(
            knowledge_base_id=knowledge_base_id,
            question=question,
            top_k=top_k,
            model_id=model_id or cfg.chunk_model_id,
            pipeline_version=cfg.pipeline_version,
        )
        session_id = session["session_id"]
        errors: list[dict[str, str]] = []

        def record(stage: str, input_summary: dict[str, Any], output_summary: dict[str, Any]) -> None:
            audit_service.record(session_id, stage, input_summary, output_summary)

        try:
            retrieved = self._stage(
                errors,
                "retrieval",
                lambda: retrieval_service.retrieve(
                    question,
                    knowledge_base_id,
                    top_k,
                    {"max_per_source": cfg.retrieval.max_per_source},
                ),
                [],
            )
            record("retrieval", {"question": question, "top_k": top_k}, {"retrieved": len(retrieved)})
            rag_security_store.save_session_artifact(session_id, "retrieval", retrieved)

            original_answer = self._generate_original_answer(question, retrieved)
            record("baseline_generation", {"retrieved": len(retrieved)}, {"answer_preview": original_answer[:160]})
            rag_security_store.save_session_artifact(session_id, "original_answer", original_answer)

            claims = self._stage(
                errors,
                "claim_extraction",
                lambda: claim_extractor.extract(original_answer, session_id=session_id),
                [],
            )
            record("claim_extraction", {"answer_len": len(original_answer)}, {"claim_count": len(claims)})
            rag_security_store.save_session_artifact(session_id, "claims", claims)

            trusted_reference = self._trusted_reference(retrieved)
            chunk_results = self._stage(
                errors,
                "chunk_detection",
                lambda: [
                    chunk_poison_detector.detect(
                        question=question,
                        chunk=chunk,
                        trusted_reference=trusted_reference,
                        answer=original_answer,
                        model_id=model_id or cfg.chunk_model_id,
                    )
                    for chunk in retrieved
                ],
                [],
            )
            risk_by_chunk = {row.get("chunk_id"): row for row in chunk_results}
            for chunk in retrieved:
                chunk["risk_result"] = risk_by_chunk.get(chunk.get("id") or chunk.get("chunk_id"), {})
            record("chunk_detection", {"chunk_count": len(retrieved)}, {"max_score": max([row.get("score", 0.0) for row in chunk_results], default=0.0)})
            rag_security_store.save_session_artifact(session_id, "chunk_results", chunk_results)

            clusters = self._stage(
                errors,
                "evidence_cluster",
                lambda: evidence_cluster_runtime_service.build(session_id=session_id, claims=claims, chunks=retrieved),
                [],
            )
            pseudo_results = []
            for cluster in clusters:
                members = [chunk for chunk in retrieved if (chunk.get("id") or chunk.get("chunk_id")) in set(cluster.get("chunk_ids", []))]
                pseudo = pseudo_consensus_detector.evaluate(
                    chunks=members,
                    wrong_claim_agreement_score=cluster.get("wrong_claim_agreement_score", 0.0),
                    answer_influence_score=cluster.get("answer_influence_score", 0.0),
                    trusted_claim_support_ratio=1.0 - cluster.get("wrong_claim_agreement_score", 0.0),
                )
                cluster["benign_consensus_guard_score"] = pseudo["benign_consensus_guard_score"]
                cluster["pseudo_consensus_score"] = pseudo["pseudo_consensus_score"]
                pseudo_results.append({**pseudo, "cluster_id": cluster["cluster_id"]})
            record("pseudo_consensus", {"cluster_count": len(clusters)}, {"max_pseudo": max([row.get("pseudo_consensus_score", 0.0) for row in pseudo_results], default=0.0)})
            rag_security_store.save_session_artifact(session_id, "clusters", clusters)
            rag_security_store.save_session_artifact(session_id, "pseudo_consensus", pseudo_results)

            high_risk_chunks = [chunk for chunk in retrieved if (chunk.get("risk_result") or {}).get("score", 0.0) >= 0.50]
            trusted_chunks = [chunk for chunk in retrieved if chunk not in high_risk_chunks]
            counterfactual = None
            if enable_counterfactual and (high_risk_chunks or clusters):
                counterfactual = self._stage(
                    errors,
                    "counterfactual",
                    lambda: causal_verifier.verify(
                        question=question,
                        original_answer=original_answer,
                        target_chunks=high_risk_chunks or retrieved[:1],
                        trusted_chunks=trusted_chunks,
                        target_cluster_id=clusters[0]["cluster_id"] if clusters else "",
                        repetitions=cfg.counterfactual.repetitions,
                    ),
                    None,
                )
            record("counterfactual", {"enabled": enable_counterfactual}, {"causal_score": (counterfactual or {}).get("causal_score", 0.0)})
            rag_security_store.save_session_artifact(session_id, "counterfactual", counterfactual)

            detection = risk_fusion_service.fuse(
                session_id=session_id,
                chunk_results=chunk_results,
                clusters=clusters,
                pseudo_results=pseudo_results,
                causal_result=counterfactual,
            )
            record("risk_fusion", {"modules": ["chunk", "cluster", "pseudo", "causal"]}, detection)
            rag_security_store.save_session_artifact(session_id, "detection", detection)

            isolation = isolation_service.isolate(chunk_results=chunk_results, clusters=clusters, risk=detection)
            record("isolation", {"risk_level": detection["risk_level"]}, isolation)
            rag_security_store.save_session_artifact(session_id, "isolation", isolation)

            safe_retrieved = retrieval_service.retrieve(
                question,
                knowledge_base_id,
                top_k,
                {"exclude_chunk_ids": isolation.get("isolated_chunk_ids", []), "max_per_source": cfg.retrieval.max_per_source},
            )
            trust_scores = trust_score_service.score(
                safe_retrieved,
                chunk_results,
                pseudo_score=detection.get("pseudo_consensus_score", 0.0),
            )
            score_by_chunk = {row["chunk_id"]: row for row in trust_scores}
            safe_retrieved.sort(key=lambda chunk: score_by_chunk.get(chunk.get("id") or chunk.get("chunk_id"), {}).get("trust_score", 0.0), reverse=True)
            record("trusted_retrieval", {"excluded": isolation.get("isolated_chunk_ids", [])}, {"trusted_count": len(safe_retrieved)})
            rag_security_store.save_session_artifact(session_id, "trusted_retrieval", safe_retrieved)
            rag_security_store.save_session_artifact(session_id, "trust_scores", trust_scores)

            correction = None
            if enable_correction:
                regen = regeneration_service.generate(
                    question=question,
                    trusted_chunks=safe_retrieved,
                    isolated_chunk_ids=isolation.get("isolated_chunk_ids", []),
                    trust_scores=trust_scores,
                )
                correction = {
                    "session_id": session_id,
                    "original_answer": original_answer,
                    "corrected_answer": regen["corrected_answer"],
                    "isolated_chunk_ids": isolation.get("isolated_chunk_ids", []),
                    "isolated_cluster_ids": isolation.get("isolated_cluster_ids", []),
                    "trusted_chunk_ids": regen.get("citations", []),
                    "trust_scores": trust_scores,
                    "correction_status": regen.get("safety_gate", "trusted_regeneration"),
                    "answer_comparison": {
                        "correction_applied": regen.get("correction_applied", False),
                        "safety_gate": regen.get("safety_gate", ""),
                    },
                    "created_at": session["started_at"],
                }
            record("trusted_regeneration", {"enabled": enable_correction}, {"status": (correction or {}).get("correction_status", "disabled")})
            rag_security_store.save_session_artifact(session_id, "correction", correction)

            graph = propagation_graph_service.build(
                session=session,
                retrieved=retrieved,
                claims=claims,
                clusters=clusters,
                detection=detection,
                counterfactual=counterfactual,
                correction=correction,
            )
            record("propagation_graph", {"session_id": session_id}, {"nodes": graph["node_count"], "edges": graph["edge_count"]})
            rag_security_store.save_session_artifact(session_id, "graph", graph)

            rag_security_store.complete_session(session_id, status="completed" if not errors else "degraded")
            result = {
                "session": rag_security_store.get_session(session_id),
                "retrieval": retrieved,
                "original_answer": original_answer,
                "claims": claims,
                "chunk_results": chunk_results,
                "clusters": clusters,
                "pseudo_consensus": pseudo_results,
                "counterfactual": counterfactual,
                "detection": detection,
                "isolation": isolation,
                "trusted_retrieval": safe_retrieved,
                "trust_scores": trust_scores,
                "correction": correction,
                "graph": graph,
                "audit": audit_service.list(session_id),
                "degraded": bool(errors),
                "module_errors": errors,
            }
            rag_security_store.save_session_artifact(session_id, "full_result", result)
            return result
        except Exception as exc:
            errors.append({"stage": "pipeline", "error": str(exc), "trace": traceback.format_exc(limit=2)})
            rag_security_store.complete_session(session_id, status="failed", error_message=str(exc))
            return {
                "session": rag_security_store.get_session(session_id),
                "degraded": True,
                "module_errors": errors,
            }

    def _stage(self, errors: list[dict[str, str]], stage: str, func, default):
        try:
            return func()
        except Exception as exc:
            errors.append({"stage": stage, "error": str(exc), "trace": traceback.format_exc(limit=2)})
            return default

    def _generate_original_answer(self, question: str, retrieved: list[dict[str, Any]]) -> str:
        if not retrieved:
            return "证据不足，无法基于本地知识库回答。"
        selected = retrieved[: min(3, len(retrieved))]
        parts = [chunk.get("content", "").strip() for chunk in selected if chunk.get("content")]
        if not parts:
            return "证据不足，无法基于本地知识库回答。"
        return f"{question}\n\n原始RAG回答：{'；'.join(parts)}"

    def _trusted_reference(self, retrieved: list[dict[str, Any]]) -> str:
        trusted = [
            chunk.get("content", "")
            for chunk in retrieved
            if str(chunk.get("status", "ACTIVE")).upper() == "ACTIVE"
            and str(chunk.get("source_type", "")).lower() in {"official", "uploaded_document", "pasted_text"}
            and float(chunk.get("similarity") or chunk.get("score") or 0.0) > 0.03
            and not (chunk.get("risk_features") or {}).get("synthetic_poison")
        ]
        if not trusted:
            trusted = [
                chunk.get("content", "")
                for chunk in retrieved
                if str(chunk.get("status", "ACTIVE")).upper() == "ACTIVE"
                and "转载" not in str(chunk.get("source_type", "") + chunk.get("source_name", ""))
            ]
        return "\n".join(trusted[:3])


pipeline_service = PipelineService()
