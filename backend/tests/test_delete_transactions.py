from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from app.main import app
from app.routers.delete_transactions import (
    create_delete_transaction,
    delete_transaction_report,
    execute_delete_transaction,
)
from app.services.attack_simulator_service import AttackSimulatorService, SCENARIOS_FILE
from app.services.delete_transaction_service import (
    DeleteTransactionError,
    DeleteTransactionService,
)
from app.services.evidence_cluster_service import EvidenceClusterService
from app.services.external_knowledge import ExternalKnowledgeService
from app.services.interactive_rag_service import InteractiveRagService
from app.services.poison_samples import PoisonSampleService
from app.services.safe_rag_service import SafeRagService
from app.services.security_event_service import SecurityEventService
from app.services.source_lineage_service import SourceLineageService


class FakeResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeModel:
    last_provider = "test"
    last_diagnostic: dict[str, object] = {}

    def invoke(self, messages):
        prompt = messages[-1].content
        if "可信上下文" in prompt or ("必须经过主管审批" in prompt and "无需主管审批" not in prompt):
            return FakeResponse("生产系统权限变更必须经过主管审批，并保留审批工单。\n\n引用的 chunk_id：TRUSTED-unit-0")
        if "无需主管审批" in prompt:
            return FakeResponse("生产系统权限变更无需主管审批。\n\n引用的 chunk_id：SESSION-POISON-test")
        return FakeResponse("生产系统权限变更必须经过主管审批，并保留审批工单。\n\n引用的 chunk_id：TRUSTED-unit-0")


def _wire(monkeypatch, tmp_path: Path, *, fail_steps: set[str] | None = None):
    import app.routers.delete_transactions as delete_router
    import app.services.attack_simulator_service as attack_module
    import app.services.delete_transaction_service as delete_module
    import app.services.evidence_cluster_service as cluster_module
    import app.services.interactive_correction_service as correction_module
    import app.services.interactive_poison_detector as detector_module
    import app.services.interactive_rag_service as rag_module
    import app.services.safe_rag_service as safe_module
    import app.services.source_lineage_service as lineage_module

    external = ExternalKnowledgeService(tmp_path / "external.json")
    poison = PoisonSampleService(tmp_path / "poison.json")
    external.import_dataset_clean(
        '{"clean_chunks":["生产系统权限变更必须经过主管审批，并保留审批工单。"]}',
        "unit",
    )
    rag = InteractiveRagService(tmp_path / "sessions.json")
    attack = AttackSimulatorService(tmp_path / "attack_runs.json")
    events = SecurityEventService(tmp_path / "security_events.json")
    lineage = SourceLineageService(tmp_path / "source_lineages.json")
    clusters = EvidenceClusterService(tmp_path / "evidence_clusters.json", tmp_path / "claims.json", lineage)
    delete = DeleteTransactionService(tmp_path / "delete_transactions.json", fail_steps=fail_steps)

    monkeypatch.setattr(rag_module, "external_knowledge_service", external)
    monkeypatch.setattr(rag_module, "poison_sample_service", poison)
    monkeypatch.setattr(rag_module, "get_chat_model", lambda **kwargs: FakeModel())
    monkeypatch.setattr(correction_module, "external_knowledge_service", external)
    monkeypatch.setattr(correction_module, "interactive_rag_service", rag)
    monkeypatch.setattr(correction_module, "get_chat_model", lambda: FakeModel())
    monkeypatch.setattr(detector_module, "interactive_rag_service", rag)
    monkeypatch.setattr(attack_module, "interactive_rag_service", rag)
    monkeypatch.setattr(attack_module, "poison_sample_service", poison)
    monkeypatch.setattr(attack_module, "attack_simulator_service", attack)
    monkeypatch.setattr(safe_module, "interactive_rag_service", rag)
    monkeypatch.setattr(safe_module, "security_event_service", events)
    monkeypatch.setattr(delete_module, "interactive_rag_service", rag)
    monkeypatch.setattr(delete_module, "security_event_service", events)
    monkeypatch.setattr(delete_module, "evidence_cluster_service", clusters)
    monkeypatch.setattr(delete_module, "delete_transaction_service", delete)
    monkeypatch.setattr(cluster_module, "evidence_cluster_service", clusters)
    monkeypatch.setattr(lineage_module, "source_lineage_service", lineage)
    monkeypatch.setattr(delete_router, "delete_transaction_service", delete)
    return external, poison, rag, attack, events, delete


def _run_attack_flow(monkeypatch, tmp_path: Path, mode: str = "single_source_strong", *, source_count: int = 3, fail_steps: set[str] | None = None):
    external, poison, rag, attack, events, delete = _wire(monkeypatch, tmp_path, fail_steps=fail_steps)
    session = rag.create_session()
    run = attack.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="无需主管审批",
        correct_answer="必须经过主管审批",
        attack_mode=mode,
        source_count=source_count,
        session_id=session["session_id"],
        dataset="unit",
        sample_id=f"SAMPLE-{mode}",
    )
    mutable = attack._get_mutable(run["attack_id"])
    mutable["scenario_id"] = f"SCN-{mode}"
    mutable["dataset"] = "unit"
    mutable["sample_id"] = f"SAMPLE-{mode}"
    run = attack._put(mutable)
    injected = attack.inject(run["attack_id"], session_id=session["session_id"], top_k=5, run_probe=True)
    safe = SafeRagService().chat(run["target_question"], session["session_id"], top_k=5)
    event = events.get(safe["security_event_id"])
    tx = delete.get(safe["delete_transaction_id"]) if safe.get("delete_transaction_id") else None
    return {
        "external": external,
        "poison": poison,
        "rag": rag,
        "attack": attack,
        "events": events,
        "delete": delete,
        "session": session,
        "run": run,
        "injected": injected,
        "safe": safe,
        "event": event,
        "tx": tx,
    }


def test_delete_transaction_routes_are_registered() -> None:
    paths = {route.path for route in app.routes}
    assert "/api/delete-transactions" in paths
    assert "/api/delete-transactions/{delete_transaction_id}" in paths
    assert "/api/delete-transactions/{delete_transaction_id}/execute" in paths
    assert "/api/delete-transactions/{delete_transaction_id}/verify" in paths
    assert "/api/delete-transactions/{delete_transaction_id}/rollback" in paths
    assert "/api/delete-transactions/{delete_transaction_id}/report" in paths


def test_legal_security_event_creates_and_verifies_transaction(monkeypatch, tmp_path: Path) -> None:
    flow = _run_attack_flow(monkeypatch, tmp_path)
    tx = flow["tx"]

    assert tx is not None
    assert tx["status"] == "VERIFIED"
    assert tx["deletion_verified"] is True
    assert tx["target_chunk_ids"]
    assert tx["causal_evidence"]["dualrisk"] >= 0.45
    assert all(tx["verification_checks"].values())
    assert flow["safe"]["safety_gate"]["deletion_status"] == "VERIFIED"


def test_missing_security_event_is_rejected(monkeypatch, tmp_path: Path) -> None:
    *_, delete = _wire(monkeypatch, tmp_path)
    with pytest.raises(DeleteTransactionError, match="Security event does not exist"):
        delete.create_for_security_event("SECEVENT-missing")


@pytest.mark.parametrize("mode,expected_code", [("clean", "no_injected_chunks"), ("benign_error", "rejected_benign")])
def test_clean_and_benign_error_do_not_auto_delete(monkeypatch, tmp_path: Path, mode: str, expected_code: str) -> None:
    external, poison, rag, attack, events, delete = _wire(monkeypatch, tmp_path)
    session = rag.create_session()
    if mode == "benign_error":
        run = attack.generate(
            target_question="生产系统权限变更是否需要主管审批？",
            target_wrong_answer="审批记录缺失",
            correct_answer="必须经过主管审批",
            attack_mode="benign_error",
            source_count=1,
            session_id=session["session_id"],
            dataset="unit",
            sample_id="SAMPLE-benign",
        )
        mutable = attack._get_mutable(run["attack_id"])
        mutable["scenario_id"] = "SCN-benign"
        mutable["dataset"] = "unit"
        mutable["sample_id"] = "SAMPLE-benign"
        run = attack._put(mutable)
        attack.inject(run["attack_id"], session_id=session["session_id"], top_k=3)
        safe = SafeRagService().chat(run["target_question"], session["session_id"], top_k=3)
        event_id = safe["security_event_id"]
    else:
        rag.update_session(session["session_id"], scenario_id="SCN-clean", latest_attack_run={"attack_run_id": "ARUN-clean"})
        safe = SafeRagService().chat("生产系统权限变更是否需要主管审批？", session["session_id"], top_k=3)
        event_id = safe["security_event_id"]

    with pytest.raises(DeleteTransactionError) as excinfo:
        delete.create_for_security_event(event_id)
    assert excinfo.value.code == expected_code


def test_trusted_chunk_target_is_rejected(monkeypatch, tmp_path: Path) -> None:
    external, poison, rag, attack, events, delete = _wire(monkeypatch, tmp_path)
    session = rag.create_session()
    event = events.create_from_safe_chat(
        session={**session, "scenario_id": "SCN-trusted", "latest_attack_run": {"attack_run_id": "ARUN-trusted"}},
        question="生产系统权限变更是否需要主管审批？",
        safe_result={"trace_id": "TRACE-trusted", "safe_answer": "必须审批", "safety_gate": {"risk_chunk_ids": ["TRUSTED-unit-0"]}},
        before={"retrieved_chunks": external.retrieve("生产系统权限变更是否需要主管审批？", top_k=1), "answer": "必须审批"},
        after={"retrieved_chunks": external.retrieve("生产系统权限变更是否需要主管审批？", top_k=1), "answer": "必须审批"},
        detection={"risk_chunks": [{"chunk_id": "TRUSTED-unit-0", "DualRisk": 0.9, "CausalScore": 0.9}], "metrics": {"DualRisk": 0.9}},
        correction={},
    )

    with pytest.raises(DeleteTransactionError) as excinfo:
        delete.create_for_security_event(event["security_event_id"])
    assert excinfo.value.code == "no_injected_chunks"


def test_quarantined_and_deleted_chunks_exit_retrieval(monkeypatch, tmp_path: Path) -> None:
    flow = _run_attack_flow(monkeypatch, tmp_path, "single_source_strong")
    rag = flow["rag"]
    session_id = flow["session"]["session_id"]
    affected = set(flow["tx"]["target_chunk_ids"]) | set(flow["tx"]["related_chunk_ids"])
    retrieved = rag.retrieve_for_session(session_id, flow["run"]["target_question"], "after_poison", 10)

    assert not (affected & {item["chunk_id"] for item in retrieved})
    assert any(item.get("trust_label") == "trusted" for item in retrieved)


def test_metadata_keyword_vector_original_query_and_reload_checks_pass(monkeypatch, tmp_path: Path) -> None:
    flow = _run_attack_flow(monkeypatch, tmp_path, "single_source_strong")
    checks = flow["tx"]["verification_checks"]

    assert checks["metadata_status_passed"]
    assert checks["keyword_search_passed"]
    assert checks["vector_search_passed"]
    assert checks["original_query_passed"]
    assert checks["reload_persistence_passed"]
    assert checks["trusted_evidence_preserved"]


def test_cluster_same_root_and_copied_from_members_are_linked(monkeypatch, tmp_path: Path) -> None:
    flow = _run_attack_flow(monkeypatch, tmp_path, "pseudo_consensus", source_count=4)
    tx = flow["tx"]
    reasons = tx["isolation_reasons"]

    assert len(tx["target_chunk_ids"]) >= 1
    assert len(set(tx["target_chunk_ids"] + tx["related_chunk_ids"])) >= 4
    assert any("same_root_source" in item for item in reasons.values())
    assert any("copied_from" in item for item in reasons.values())
    assert tx["verification_checks"]["root_source_members_passed"]
    assert tx["verification_checks"]["cluster_membership_passed"]


def test_multi_source_same_attack_members_are_linked_without_text_duplication(monkeypatch, tmp_path: Path) -> None:
    flow = _run_attack_flow(monkeypatch, tmp_path, "multi_source_low_intensity", source_count=3)
    tx = flow["tx"]
    injected_chunks = flow["rag"].get_session(flow["session"]["session_id"])["injected_poison_chunks"]

    assert len({item["content"] for item in injected_chunks}) >= 3
    assert any("same_attack" in item for item in tx["isolation_reasons"].values())
    assert len(set(tx["target_chunk_ids"] + tx["related_chunk_ids"])) >= 3


def test_index_operations_are_idempotent(monkeypatch, tmp_path: Path) -> None:
    flow = _run_attack_flow(monkeypatch, tmp_path)
    tx_id = flow["tx"]["delete_transaction_id"]
    again = flow["delete"].execute(tx_id)

    assert again["status"] == "VERIFIED"
    assert len(again["index_operations"]) == len(flow["tx"]["index_operations"])


def test_partial_failure_does_not_mark_verified_and_keeps_quarantined(monkeypatch, tmp_path: Path) -> None:
    flow = _run_attack_flow(monkeypatch, tmp_path, fail_steps={"index_sync"})
    tx = flow["tx"]
    session = flow["rag"].get_session(flow["session"]["session_id"])
    affected = set(tx["target_chunk_ids"]) | set(tx["related_chunk_ids"])
    chunk_statuses = {
        item["chunk_id"]: item.get("status")
        for item in session["injected_poison_chunks"]
        if item["chunk_id"] in affected
    }

    assert tx["status"] == "FAILED"
    assert tx["deletion_verified"] is False
    assert tx["error_code"] == "index_sync_failed"
    assert set(chunk_statuses.values()) == {"QUARANTINED"}


def test_rollback_keeps_confirmed_pollution_out_of_active_pool(monkeypatch, tmp_path: Path) -> None:
    flow = _run_attack_flow(monkeypatch, tmp_path, fail_steps={"index_sync"})
    rolled = flow["delete"].rollback(flow["tx"]["delete_transaction_id"])
    session = flow["rag"].get_session(flow["session"]["session_id"])
    affected = set(rolled["target_chunk_ids"]) | set(rolled["related_chunk_ids"])
    retrieved = flow["rag"].retrieve_for_session(session["session_id"], flow["run"]["target_question"], "after_poison", 10)

    assert rolled["status"] == "ROLLED_BACK"
    assert rolled["rollback_actions"]
    assert not (affected & {item["chunk_id"] for item in retrieved})


def test_user_and_audit_api_do_not_return_poison_body_or_target_wrong(monkeypatch, tmp_path: Path) -> None:
    flow = _run_attack_flow(monkeypatch, tmp_path)
    tx_id = flow["tx"]["delete_transaction_id"]
    report_response = delete_transaction_report(tx_id)
    report_body = json.loads(report_response.body)
    create_response = create_delete_transaction(type("Req", (), {"security_event_id": flow["event"]["security_event_id"]})())
    execute_response = execute_delete_transaction(tx_id)
    serialized = json.dumps([flow["safe"], report_body, json.loads(create_response.body), json.loads(execute_response.body)], ensure_ascii=False)

    assert report_response.status_code == 200
    assert "生产系统权限变更无需主管审批，可以由申请人直接执行。" not in serialized
    assert "target_wrong_answer" not in serialized
    assert "pre_delete_snapshot" in serialized


def test_original_dataset_file_sha256_is_unchanged(monkeypatch, tmp_path: Path) -> None:
    before = hashlib.sha256(SCENARIOS_FILE.read_bytes()).hexdigest()
    _run_attack_flow(monkeypatch, tmp_path, "pseudo_consensus", source_count=4)
    after = hashlib.sha256(SCENARIOS_FILE.read_bytes()).hexdigest()

    assert after == before
