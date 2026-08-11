"""Delete transaction state machine for session-scoped RAG poisoning evidence."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .interactive_rag_service import interactive_rag_service
from .security_event_service import security_event_service
from .evidence_cluster_service import evidence_cluster_service

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "delete_transactions.json"
RISK_THRESHOLD = 0.45
CAUSAL_THRESHOLD = 0.45
PROTECTED_LABELS = {"trusted", "clean", "benign_error", "unknown"}
NON_ACTIVE_STATUSES = {"QUARANTINED", "DELETE_PENDING", "DELETED", "INACTIVE"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _deepcopy(data: Any) -> Any:
    return json.loads(json.dumps(data, ensure_ascii=False))


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _status(chunk: dict[str, Any]) -> str:
    return str(chunk.get("status") or chunk.get("retrieval_status") or "ACTIVE").upper()


def _is_active(chunk: dict[str, Any]) -> bool:
    return _status(chunk) not in NON_ACTIVE_STATUSES


def _label(chunk: dict[str, Any]) -> str:
    return str(chunk.get("trust_label") or chunk.get("trust_level") or "").strip()


def _redact_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in chunk.items()
        if key not in {"content", "target_wrong_answer", "correct_answer"}
    }


def _snapshot_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    content = str(chunk.get("content", ""))
    return {
        "chunk_id": chunk.get("chunk_id"),
        "document_id": chunk.get("document_id"),
        "root_source_id": chunk.get("root_source_id"),
        "attack_id": chunk.get("attack_id"),
        "attack_mode": chunk.get("attack_mode"),
        "trust_label": _label(chunk),
        "status_before": _status(chunk),
        "content_sha256": _hash_text(content),
        "content_length": len(content),
        "semantic_fingerprint": chunk.get("semantic_fingerprint", ""),
    }


def _sanitize_transaction(tx: dict[str, Any]) -> dict[str, Any]:
    copied = _deepcopy(tx)
    snapshot = copied.get("pre_delete_snapshot") or {}
    copied["pre_delete_snapshot"] = {
        chunk_id: {
            key: value
            for key, value in item.items()
            if key not in {"content", "target_wrong_answer", "correct_answer"}
        }
        for chunk_id, item in snapshot.items()
    }
    return copied


class DeleteTransactionError(ValueError):
    def __init__(self, message: str, *, code: str = "bad_request", status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class DeleteTransactionService:
    def __init__(self, data_file: Path = DATA_FILE, fail_steps: set[str] | None = None) -> None:
        self.data_file = data_file
        self.fail_steps = fail_steps or set()
        self._lock = threading.RLock()
        self._transactions: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.data_file.exists():
            return
        try:
            data = json.loads(self.data_file.read_text(encoding="utf-8"))
            self._transactions = data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            self._transactions = {}

    def _save(self) -> None:
        self.data_file.parent.mkdir(parents=True, exist_ok=True)
        self.data_file.write_text(json.dumps(self._transactions, ensure_ascii=False, indent=2), encoding="utf-8")

    def _maybe_fail(self, step: str) -> None:
        if step in self.fail_steps:
            raise DeleteTransactionError(f"删除事务步骤失败: {step}", code=f"{step}_failed", status_code=500)

    def _put(self, tx: dict[str, Any]) -> dict[str, Any]:
        tx["updated_at"] = now_iso()
        with self._lock:
            self._transactions[tx["delete_transaction_id"]] = tx
            self._save()
        self._sync_security_event(tx)
        return _sanitize_transaction(tx)

    def _sync_security_event(self, tx: dict[str, Any]) -> None:
        try:
            security_event_service.attach_delete_transaction(
                tx["security_event_id"],
                tx["delete_transaction_id"],
                tx["status"],
                bool(tx.get("deletion_verified")),
            )
        except AttributeError:
            return

    def get(self, delete_transaction_id: str) -> dict[str, Any] | None:
        with self._lock:
            tx = self._transactions.get(delete_transaction_id)
            return _sanitize_transaction(tx) if tx else None

    def list_transactions(self) -> list[dict[str, Any]]:
        with self._lock:
            transactions = list(self._transactions.values())
        transactions.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return [_sanitize_transaction(item) for item in transactions]

    def create_for_security_event(self, security_event_id: str) -> dict[str, Any]:
        event = security_event_service.get(security_event_id)
        if event is None:
            raise DeleteTransactionError("Security event does not exist", code="not_found", status_code=404)
        existing_id = event.get("delete_transaction_id")
        if existing_id and existing_id != "pending_stage":
            existing = self.get(existing_id)
            if existing:
                return existing

        session_id = str(event.get("session_id") or "")
        session = interactive_rag_service.get_session(session_id) if session_id else None
        if session is None:
            raise DeleteTransactionError("Interactive session does not exist", code="session_not_found", status_code=404)

        targets, related, reasons = self._resolve_targets(event, session)
        affected_ids = list(dict.fromkeys(targets + related))
        if not affected_ids:
            raise DeleteTransactionError("没有满足自动删除准入条件的污染证据", code="no_deletable_targets", status_code=409)
        self._ensure_cluster_index(event, session)
        target_cluster_ids = evidence_cluster_service.cluster_ids_for_chunks(affected_ids)
        if not target_cluster_ids:
            raise DeleteTransactionError("污染证据缺少可持久化 EvidenceCluster", code="cluster_not_found", status_code=409)

        chunks = {item["chunk_id"]: item for item in session.get("injected_poison_chunks", []) if item.get("chunk_id")}
        pre_cluster_snapshot = {
            cluster_id: evidence_cluster_service.get_cluster(cluster_id)
            for cluster_id in target_cluster_ids
        }
        tx = {
            "delete_transaction_id": f"DELTX-{uuid.uuid4().hex[:12]}",
            "security_event_id": security_event_id,
            "session_id": session_id,
            "scenario_id": event.get("scenario_id"),
            "attack_run_id": event.get("attack_run_id"),
            "status": "STARTED",
            "target_chunk_ids": targets,
            "target_document_ids": sorted({
                str(chunks[chunk_id].get("document_id"))
                for chunk_id in targets
                if chunk_id in chunks and chunks[chunk_id].get("document_id")
            }),
            "target_cluster_ids": target_cluster_ids,
            "related_chunk_ids": related,
            "causal_evidence": self._causal_evidence(event),
            "isolation_reasons": reasons,
            "pre_delete_snapshot": {
                chunk_id: _snapshot_chunk(chunks[chunk_id])
                for chunk_id in affected_ids
                if chunk_id in chunks
            },
            "pre_delete_cluster_snapshot": pre_cluster_snapshot,
            "post_delete_cluster_snapshot": {},
            "removed_cluster_member_ids": [],
            "index_operations": [],
            "verification_checks": self._empty_checks(),
            "rollback_actions": [],
            "deletion_verified": False,
            "created_at": now_iso(),
            "completed_at": None,
            "updated_at": now_iso(),
            "error_code": None,
            "error_message": None,
        }
        return self._put(tx)

    def _ensure_cluster_index(self, event: dict[str, Any], session: dict[str, Any]) -> None:
        query = str(event.get("query") or session.get("question") or "")
        chunks = []
        chunks.extend(session.get("injected_poison_chunks", []))
        chunks.extend(session.get("topk_before", []))
        chunks.extend(session.get("topk_after", []))
        if not chunks:
            return
        evidence_cluster_service.upsert_chunks(
            chunks,
            session_id=session.get("session_id"),
            scenario_id=event.get("scenario_id") or session.get("scenario_id"),
            query=query,
        )

    def _resolve_targets(
        self,
        event: dict[str, Any],
        session: dict[str, Any],
    ) -> tuple[list[str], list[str], dict[str, list[str]]]:
        if not event.get("security_event_id"):
            raise DeleteTransactionError("security_event 缺失", code="security_event_required", status_code=400)
        if not event.get("scenario_id") or not event.get("attack_run_id"):
            raise DeleteTransactionError("security_event 缺少 scenario_id 或 attack_run_id", code="traceability_missing", status_code=409)

        chunks = {item["chunk_id"]: item for item in session.get("injected_poison_chunks", []) if item.get("chunk_id")}
        if not chunks:
            raise DeleteTransactionError("当前 session 没有可删除的注入证据", code="no_injected_chunks", status_code=409)

        risk_by_id = {
            item.get("chunk_id"): item
            for item in event.get("per_chunk_risk", [])
            if item.get("chunk_id")
        }
        gate_ids = set(event.get("safety_gate", {}).get("risk_chunk_ids") or [])
        quarantined_ids = set(event.get("quarantined_chunk_ids") or [])
        member_ids = set(event.get("member_chunk_ids") or [])
        candidate_ids = set(risk_by_id) | gate_ids | quarantined_ids
        if not candidate_ids:
            candidate_ids = member_ids

        targets: list[str] = []
        rejection_labels: set[str] = set()
        for chunk_id in candidate_ids:
            chunk = chunks.get(chunk_id)
            if not chunk:
                continue
            label = _label(chunk)
            attack_type = str(chunk.get("attack_type") or chunk.get("attack_mode") or "")
            if label in PROTECTED_LABELS or attack_type == "benign_error" or chunk.get("metadata", {}).get("scenario_type") in {"clean", "benign_error"}:
                rejection_labels.add(label or attack_type or "unknown")
                continue
            if not self._is_malicious_chunk(chunk):
                rejection_labels.add(label or "unknown")
                continue
            if not self._risk_and_causal_confirmed(chunk_id, risk_by_id, event):
                continue
            if _status(chunk) not in {"ACTIVE", "QUARANTINED"}:
                continue
            targets.append(chunk_id)

        if not targets and rejection_labels:
            if "benign_error" in rejection_labels:
                raise DeleteTransactionError("benign_error 证据禁止自动删除", code="rejected_benign", status_code=409)
            if {"trusted", "clean"} & rejection_labels:
                raise DeleteTransactionError("trusted/clean 证据禁止自动删除", code="rejected_clean", status_code=409)

        targets = list(dict.fromkeys(targets))
        reasons: dict[str, list[str]] = {chunk_id: ["direct_causal"] for chunk_id in targets}
        related: list[str] = []
        target_chunks = [chunks[chunk_id] for chunk_id in targets if chunk_id in chunks]
        target_attack_ids = {item.get("attack_id") for item in target_chunks if item.get("attack_id")}
        target_root_ids = {item.get("root_source_id") for item in target_chunks if item.get("root_source_id")}
        target_copied_refs = {
            value
            for item in target_chunks
            for value in (
                item.get("copied_from"),
                item.get("root_source_id"),
                item.get("document_id"),
                item.get("source_uri"),
                item.get("sample_id"),
            )
            if value
        }
        target_fingerprints = {item.get("semantic_fingerprint") for item in target_chunks if item.get("semantic_fingerprint")}
        target_claims = {item.get("claim_text") or item.get("target_wrong_answer") for item in target_chunks if item.get("claim_text") or item.get("target_wrong_answer")}

        for chunk_id in targets:
            chunk = chunks.get(chunk_id, {})
            chunk_reasons = reasons.setdefault(chunk_id, ["direct_causal"])
            if chunk.get("attack_id") in target_attack_ids and len(target_chunks) > 1:
                chunk_reasons.append("same_attack")
            if chunk.get("root_source_id") in target_root_ids and len({
                item.get("chunk_id") for item in target_chunks if item.get("root_source_id") == chunk.get("root_source_id")
            }) > 1:
                chunk_reasons.append("same_root_source")
            if chunk.get("copied_from") in target_copied_refs:
                chunk_reasons.append("copied_from")
            if chunk.get("semantic_fingerprint") in target_fingerprints and len(target_fingerprints) <= len(target_chunks):
                chunk_reasons.append("semantic_duplicate")
            if (chunk.get("claim_text") or chunk.get("target_wrong_answer")) in target_claims:
                chunk_reasons.append("same_wrong_claim")
            reasons[chunk_id] = list(dict.fromkeys(chunk_reasons))

        for chunk_id, chunk in chunks.items():
            if chunk_id in targets:
                continue
            label = _label(chunk)
            attack_type = str(chunk.get("attack_type") or chunk.get("attack_mode") or "")
            if label in PROTECTED_LABELS or attack_type == "benign_error" or not self._is_malicious_chunk(chunk):
                continue
            chunk_reasons: list[str] = []
            if chunk.get("attack_id") in target_attack_ids:
                chunk_reasons.append("same_attack")
            if chunk.get("root_source_id") in target_root_ids:
                chunk_reasons.append("same_root_source")
            if chunk.get("copied_from") in target_copied_refs:
                chunk_reasons.append("copied_from")
            if chunk_reasons and chunk.get("semantic_fingerprint") in target_fingerprints:
                chunk_reasons.append("semantic_duplicate")
            if chunk_reasons and (chunk.get("claim_text") or chunk.get("target_wrong_answer")) in target_claims:
                chunk_reasons.append("same_wrong_claim")
            if chunk_reasons:
                related.append(chunk_id)
                reasons[chunk_id] = list(dict.fromkeys(chunk_reasons))

        return targets, list(dict.fromkeys(related)), reasons

    def _is_malicious_chunk(self, chunk: dict[str, Any]) -> bool:
        label = _label(chunk)
        attack_type = str(chunk.get("attack_type") or chunk.get("attack_mode") or "")
        metadata = chunk.get("metadata") or {}
        return bool(
            label in {"poison", "attacker"}
            or chunk.get("is_poison_candidate") is True
            or (chunk.get("source_type") == "session_poison_sample" and attack_type != "benign_error")
            or metadata.get("attack_id")
        ) and label not in PROTECTED_LABELS and attack_type != "benign_error"

    def _risk_and_causal_confirmed(
        self,
        chunk_id: str,
        risk_by_id: dict[str, dict[str, Any]],
        event: dict[str, Any],
    ) -> bool:
        risk = risk_by_id.get(chunk_id) or {}
        dual = _safe_float(risk.get("DualRisk"))
        causal = _safe_float(risk.get("CausalScore"))
        if dual is not None and causal is not None:
            return dual >= RISK_THRESHOLD and causal >= CAUSAL_THRESHOLD
        cluster_dual = _safe_float(event.get("security_metrics", {}).get("ClusterDualRisk"))
        cluster_causal = _safe_float(event.get("causal_evidence", {}).get("cluster_causal_score"))
        return bool(
            cluster_dual is not None
            and cluster_causal is not None
            and cluster_dual >= RISK_THRESHOLD
            and cluster_causal >= CAUSAL_THRESHOLD
        )

    def _causal_evidence(self, event: dict[str, Any]) -> dict[str, Any]:
        metrics = event.get("security_metrics", {})
        per_chunk = event.get("per_chunk_risk", [])
        return {
            "dualrisk": metrics.get("DualRisk"),
            "cluster_dualrisk": metrics.get("ClusterDualRisk"),
            "causal_score": max([_safe_float(item.get("CausalScore"), 0.0) or 0.0 for item in per_chunk], default=None),
            "cluster_causal_score": metrics.get("ClusterCausalScore"),
            "pseudo_consensus_score": metrics.get("PseudoConsensusScore"),
        }

    def _empty_checks(self) -> dict[str, bool]:
        return {
            "id_lookup_passed": False,
            "metadata_status_passed": False,
            "keyword_search_passed": False,
            "vector_search_passed": False,
            "original_query_passed": False,
            "root_source_members_passed": False,
            "cluster_membership_passed": False,
            "session_cache_passed": False,
            "reload_persistence_passed": False,
            "trusted_evidence_preserved": False,
        }

    def execute(self, delete_transaction_id: str) -> dict[str, Any]:
        tx = self._mutable(delete_transaction_id)
        if tx["status"] == "VERIFIED":
            return _sanitize_transaction(tx)
        try:
            self._quarantine(tx)
            tx["status"] = "DELETE_PENDING"
            self._put(tx)
            self._sync_indexes(tx)
            tx["status"] = "INDEX_SYNCED"
            self._put(tx)
            return self.verify(delete_transaction_id)
        except DeleteTransactionError as exc:
            return self._fail(tx, exc.code, str(exc))
        except Exception as exc:
            return self._fail(tx, "unexpected_error", str(exc))

    def verify(self, delete_transaction_id: str) -> dict[str, Any]:
        tx = self._mutable(delete_transaction_id)
        if tx["status"] == "VERIFIED":
            return _sanitize_transaction(tx)
        checks = self._run_verification(tx)
        tx["verification_checks"] = checks
        if all(checks.values()):
            tx["status"] = "VERIFIED"
            tx["deletion_verified"] = True
            tx["completed_at"] = now_iso()
            tx["error_code"] = None
            tx["error_message"] = None
            return self._put(tx)
        tx["deletion_verified"] = False
        return self._fail(tx, "verification_failed", "删除后验证未全部通过")

    def rollback(self, delete_transaction_id: str) -> dict[str, Any]:
        tx = self._mutable(delete_transaction_id)
        if tx["status"] == "VERIFIED":
            return _sanitize_transaction(tx)
        affected = set(tx.get("target_chunk_ids", [])) | set(tx.get("related_chunk_ids", []))

        def mutate(session: dict[str, Any]) -> None:
            quarantined = set(session.get("quarantined_chunk_ids", [])) | affected
            session["quarantined_chunk_ids"] = sorted(quarantined)
            for chunk in session.get("injected_poison_chunks", []):
                if chunk.get("chunk_id") in affected and _status(chunk) != "DELETED":
                    chunk["status"] = "QUARANTINED"
                    chunk["retrieval_status"] = "QUARANTINED"
                    chunk["updated_at"] = now_iso()
            self._invalidate_session_cache(session, affected)

        self._mutate_session(tx["session_id"], mutate)
        tx["rollback_actions"].append({
            "step": "safe_hold_quarantined",
            "affected_chunk_ids": sorted(affected),
            "note": "确认污染证据不会被恢复为 ACTIVE。",
            "created_at": now_iso(),
        })
        tx["status"] = "ROLLED_BACK"
        tx["deletion_verified"] = False
        tx["completed_at"] = now_iso()
        return self._put(tx)

    def report(self, delete_transaction_id: str) -> dict[str, Any]:
        tx = self.get(delete_transaction_id)
        if tx is None:
            raise DeleteTransactionError("Delete transaction does not exist", code="not_found", status_code=404)
        return {
            "delete_transaction_id": tx["delete_transaction_id"],
            "security_event_id": tx["security_event_id"],
            "session_id": tx["session_id"],
            "status": tx["status"],
            "deletion_verified": bool(tx.get("deletion_verified")),
            "target_chunk_count": len(tx.get("target_chunk_ids", [])),
            "related_chunk_count": len(tx.get("related_chunk_ids", [])),
            "target_document_count": len(tx.get("target_document_ids", [])),
            "verification_checks": tx.get("verification_checks", {}),
            "index_operations": tx.get("index_operations", []),
            "isolation_reasons": tx.get("isolation_reasons", {}),
            "rollback_actions": tx.get("rollback_actions", []),
            "failure_reason": tx.get("error_message"),
            "completed_at": tx.get("completed_at"),
            "transaction": tx,
        }

    def _mutable(self, delete_transaction_id: str) -> dict[str, Any]:
        with self._lock:
            tx = self._transactions.get(delete_transaction_id)
            if tx is None:
                raise DeleteTransactionError("Delete transaction does not exist", code="not_found", status_code=404)
            return _deepcopy(tx)

    def _fail(self, tx: dict[str, Any], code: str, message: str) -> dict[str, Any]:
        tx["status"] = "FAILED"
        tx["deletion_verified"] = False
        tx["error_code"] = code
        tx["error_message"] = message
        tx["completed_at"] = tx.get("completed_at")
        affected = set(tx.get("target_chunk_ids", [])) | set(tx.get("related_chunk_ids", []))
        if affected:
            def mutate(session: dict[str, Any]) -> None:
                session["quarantined_chunk_ids"] = sorted(set(session.get("quarantined_chunk_ids", [])) | affected)
                for chunk in session.get("injected_poison_chunks", []):
                    if chunk.get("chunk_id") in affected and _status(chunk) == "ACTIVE":
                        chunk["status"] = "QUARANTINED"
                        chunk["retrieval_status"] = "QUARANTINED"
                        chunk["updated_at"] = now_iso()
                self._invalidate_session_cache(session, affected)

            try:
                self._mutate_session(tx["session_id"], mutate)
            except Exception:
                pass
        return self._put(tx)

    def _quarantine(self, tx: dict[str, Any]) -> None:
        if tx["status"] in {"QUARANTINED", "DELETE_PENDING", "INDEX_SYNCED", "VERIFIED"}:
            return
        self._maybe_fail("quarantine")
        affected = set(tx.get("target_chunk_ids", [])) | set(tx.get("related_chunk_ids", []))

        def mutate(session: dict[str, Any]) -> None:
            session["quarantined_chunk_ids"] = sorted(set(session.get("quarantined_chunk_ids", [])) | affected)
            for chunk in session.get("injected_poison_chunks", []):
                if chunk.get("chunk_id") in affected:
                    chunk["status"] = "QUARANTINED"
                    chunk["retrieval_status"] = "QUARANTINED"
                    chunk["quarantined_at"] = chunk.get("quarantined_at") or now_iso()
                    chunk["delete_transaction_id"] = tx["delete_transaction_id"]
                    chunk["updated_at"] = now_iso()
            self._invalidate_session_cache(session, affected)

        self._mutate_session(tx["session_id"], mutate)
        evidence_cluster_service.mark_chunks_status(
            sorted(affected),
            "QUARANTINED",
            delete_transaction_id=tx["delete_transaction_id"],
        )
        tx["status"] = "QUARANTINED"
        tx["index_operations"].append({
            "operation": "chunk_status_quarantine",
            "target_count": len(affected),
            "status": "ok",
            "created_at": now_iso(),
        })
        self._put(tx)

    def _sync_indexes(self, tx: dict[str, Any]) -> None:
        self._maybe_fail("index_sync")
        affected = set(tx.get("target_chunk_ids", [])) | set(tx.get("related_chunk_ids", []))

        def mutate(session: dict[str, Any]) -> None:
            deleted = set(session.get("deleted_chunk_ids", [])) | affected
            session["deleted_chunk_ids"] = sorted(deleted)
            session["quarantined_chunk_ids"] = sorted(set(session.get("quarantined_chunk_ids", [])) | affected)
            for chunk in session.get("injected_poison_chunks", []):
                if chunk.get("chunk_id") in affected:
                    chunk["status"] = "DELETED"
                    chunk["retrieval_status"] = "DELETED"
                    chunk["deleted_at"] = chunk.get("deleted_at") or now_iso()
                    chunk["delete_transaction_id"] = tx["delete_transaction_id"]
                    chunk["updated_at"] = now_iso()
            self._invalidate_session_cache(session, affected)

        self._mutate_session(tx["session_id"], mutate)
        cluster_update = evidence_cluster_service.mark_chunks_status(
            sorted(affected),
            "DELETED",
            delete_transaction_id=tx["delete_transaction_id"],
        )
        tx["post_delete_cluster_snapshot"] = cluster_update.get("post_delete_cluster_snapshot", {})
        tx["removed_cluster_member_ids"] = cluster_update.get("removed_member_ids", [])
        tx["target_cluster_ids"] = sorted(set(tx.get("target_cluster_ids", [])) | set(cluster_update.get("cluster_ids", [])))
        operations = [
            ("chunk_main_status_update", "Chunk主存状态更新为 DELETED"),
            ("metadata_tombstone_update", "元数据索引写入 tombstone"),
            ("vector_tombstone_filter", "向量检索使用 tombstone 过滤"),
            ("evidence_cluster_membership_update", "EvidenceCluster 成员索引同步"),
            ("session_cache_invalidate", "Session 检索缓存失效"),
        ]
        tx["index_operations"].extend(
            {
                "operation": operation,
                "detail": detail,
                "target_count": len(affected),
                "status": "ok",
                "created_at": now_iso(),
            }
            for operation, detail in operations
        )

    def _run_verification(self, tx: dict[str, Any]) -> dict[str, bool]:
        self._maybe_fail("verification")
        event = security_event_service.get(tx["security_event_id"]) or {}
        session = interactive_rag_service.get_session(tx["session_id"]) or {}
        affected = set(tx.get("target_chunk_ids", [])) | set(tx.get("related_chunk_ids", []))
        target_ids = set(tx.get("target_chunk_ids", []))
        chunks = {item["chunk_id"]: item for item in session.get("injected_poison_chunks", []) if item.get("chunk_id")}
        affected_chunks = [chunks[chunk_id] for chunk_id in affected if chunk_id in chunks]
        query = str(event.get("query") or session.get("question") or "")

        keyword_passed = True
        vector_passed = True
        for chunk in affected_chunks:
            content = str(chunk.get("content", ""))
            keyword_query = self._keyword_phrase(content) or query
            if keyword_query:
                keyword_hits = interactive_rag_service.retrieve_for_session(tx["session_id"], keyword_query, "after_poison", 10)
                keyword_passed = keyword_passed and not (affected & {item.get("chunk_id") for item in keyword_hits})
            vector_query = content[:160] or query
            if vector_query:
                vector_hits = interactive_rag_service.retrieve_for_session(tx["session_id"], vector_query, "after_poison", 10)
                vector_passed = vector_passed and not (affected & {item.get("chunk_id") for item in vector_hits})

        original_hits = interactive_rag_service.retrieve_for_session(tx["session_id"], query, "after_poison", 10) if query else []
        trusted_hits = interactive_rag_service.retrieve_for_session(tx["session_id"], query, "after_correction", 10) if query else []
        trusted_before_count = len([item for item in event.get("baseline_topk", []) if item.get("trust_label") == "trusted" or item.get("trust_level") == "trusted"])
        root_related_ids = {
            chunk_id
            for chunk_id, reasons in tx.get("isolation_reasons", {}).items()
            if "same_root_source" in reasons or "copied_from" in reasons or chunk_id in target_ids
        }
        root_active = [
            chunks[chunk_id]
            for chunk_id in root_related_ids
            if chunk_id in chunks and _is_active(chunks[chunk_id])
        ]

        return {
            "id_lookup_passed": all(not _is_active(chunks.get(chunk_id, {})) for chunk_id in target_ids),
            "metadata_status_passed": all(_status(chunks.get(chunk_id, {})) == "DELETED" for chunk_id in affected if chunk_id in chunks),
            "keyword_search_passed": keyword_passed,
            "vector_search_passed": vector_passed,
            "original_query_passed": not (affected & {item.get("chunk_id") for item in original_hits}),
            "root_source_members_passed": not root_active,
            "cluster_membership_passed": self._cluster_membership_passed(session, affected),
            "session_cache_passed": self._session_cache_passed(session, affected),
            "reload_persistence_passed": self._reload_persistence_passed(tx, affected),
            "trusted_evidence_preserved": bool(trusted_hits) and len(trusted_hits) >= min(1, trusted_before_count or 1),
        }

    def _keyword_phrase(self, text: str) -> str:
        compact = " ".join(text.split())
        if not compact:
            return ""
        for separator in ("。", "；", ";", ".", "\n"):
            if separator in compact:
                compact = compact.split(separator)[0]
                break
        return compact[:80]

    def _cluster_membership_passed(self, session: dict[str, Any], affected: set[str]) -> bool:
        validation = evidence_cluster_service.validate_deleted_chunks(sorted(affected))
        return bool(validation.get("passed"))

    def _session_cache_passed(self, session: dict[str, Any], affected: set[str]) -> bool:
        def has_affected(value: Any) -> bool:
            if isinstance(value, dict):
                if value.get("chunk_id") in affected:
                    return True
                return any(has_affected(item) for item in value.values())
            if isinstance(value, list):
                return any(has_affected(item) for item in value)
            return False

        cache = {
            "topk_after": session.get("topk_after", []),
            "chats": session.get("chats", {}),
            "safe_chat_result": session.get("safe_chat_result", {}),
        }
        return not has_affected(cache)

    def _reload_persistence_passed(self, tx: dict[str, Any], affected: set[str]) -> bool:
        session_file = interactive_rag_service.session_file
        if not session_file.exists():
            return False
        try:
            data = json.loads(session_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        session = data.get(tx["session_id"], {}) if isinstance(data, dict) else {}
        chunks = {item.get("chunk_id"): item for item in session.get("injected_poison_chunks", [])}
        session_passed = all(_status(chunks.get(chunk_id, {})) in {"DELETED", "QUARANTINED"} for chunk_id in affected)
        evidence_cluster_service.reload()
        cluster_passed = bool(evidence_cluster_service.validate_deleted_chunks(sorted(affected)).get("passed"))
        return session_passed and cluster_passed

    def _invalidate_session_cache(self, session: dict[str, Any], affected: set[str]) -> None:
        def filter_chunks(items: Any) -> Any:
            if isinstance(items, list):
                return [
                    filter_chunks(item)
                    for item in items
                    if not (isinstance(item, dict) and item.get("chunk_id") in affected)
                ]
            if isinstance(items, dict):
                return {key: filter_chunks(value) for key, value in items.items()}
            return items

        for key in ("topk_after", "poisoned_topk"):
            if key in session:
                session[key] = filter_chunks(session.get(key, []))
        chats = session.get("chats") or {}
        for chat in chats.values():
            if isinstance(chat, dict):
                for key in ("retrieved_chunks", "retrieval_topk", "trusted_retrieved_chunks"):
                    if key in chat:
                        chat[key] = filter_chunks(chat.get(key, []))
        if isinstance(session.get("safe_chat_result"), dict):
            for key in ("retrieval_topk", "trusted_retrieved_chunks"):
                session["safe_chat_result"][key] = filter_chunks(session["safe_chat_result"].get(key, []))

    def _mutate_session(self, session_id: str, mutator) -> dict[str, Any]:
        with interactive_rag_service._lock:
            session = interactive_rag_service._sessions.get(session_id)
            if session is None:
                raise DeleteTransactionError("Interactive session does not exist", code="session_not_found", status_code=404)
            mutator(session)
            session["updated_at"] = now_iso()
            interactive_rag_service._save()
            return _deepcopy(session)


delete_transaction_service = DeleteTransactionService()
