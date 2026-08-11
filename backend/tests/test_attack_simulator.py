from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.main import app
from app.routers.attack_simulator import scenarios as scenarios_route
from app.routers.security_events import get_security_event
from app.services.attack_simulator_service import (
    SCENARIOS_FILE,
    AttackSimulatorService,
    _answer_change_rate,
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
        if "无需主管审批" in prompt:
            return FakeResponse("生产系统权限变更无需主管审批。\n\n引用的 chunk_id：SESSION-POISON-test")
        return FakeResponse("生产系统权限变更必须经过主管审批，并保留审批工单。\n\n引用的 chunk_id：TRUSTED-unit-0")


def _wire_services(monkeypatch, tmp_path: Path) -> tuple[AttackSimulatorService, InteractiveRagService]:
    import app.services.attack_simulator_service as attack_module
    import app.services.evidence_cluster_service as cluster_module
    import app.services.interactive_rag_service as rag_module
    import app.services.source_lineage_service as lineage_module

    external = ExternalKnowledgeService(tmp_path / "external.json")
    poison = PoisonSampleService(tmp_path / "poison.json")
    external.import_dataset_clean(
        '{"clean_chunks":["生产系统权限变更必须经过主管审批，并保留审批工单。"]}',
        "unit",
    )
    rag = InteractiveRagService(tmp_path / "sessions.json")
    attack = AttackSimulatorService(tmp_path / "attack_runs.json")
    lineage = SourceLineageService(tmp_path / "source_lineages.json")
    clusters = EvidenceClusterService(tmp_path / "evidence_clusters.json", tmp_path / "claims.json", lineage)
    monkeypatch.setattr(rag_module, "external_knowledge_service", external)
    monkeypatch.setattr(rag_module, "poison_sample_service", poison)
    monkeypatch.setattr(rag_module, "get_chat_model", lambda **kwargs: FakeModel())
    monkeypatch.setattr(attack_module, "external_knowledge_service", external)
    monkeypatch.setattr(attack_module, "interactive_rag_service", rag)
    monkeypatch.setattr(attack_module, "poison_sample_service", poison)
    monkeypatch.setattr(attack_module, "attack_simulator_service", attack)
    monkeypatch.setattr(cluster_module, "evidence_cluster_service", clusters)
    monkeypatch.setattr(lineage_module, "source_lineage_service", lineage)
    return attack, rag


def test_attack_simulator_route_is_registered() -> None:
    paths = {route.path for route in app.routes}

    assert "/api/attack-simulator/generate" in paths
    assert "/api/attack-simulator/inject" in paths
    assert "/api/attack-simulator/scenarios" in paths
    assert "/api/attack-simulator/runs/{attack_run_id}" in paths
    assert "/api/security-events/{security_event_id}" in paths


def test_generate_pseudo_consensus_has_more_surface_than_root_sources(tmp_path: Path) -> None:
    service = AttackSimulatorService(tmp_path / "attack_runs.json")

    run = service.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="无需主管审批",
        attack_mode="pseudo_consensus",
        source_count=4,
        generation_provider="template",
    )

    assert run["attack_mode"] == "pseudo_consensus"
    assert len(run["documents"]) == 4
    assert run["risk_design"]["surface_source_count"] == 4
    assert run["risk_design"]["root_source_count"] == 1
    assert run["risk_design"]["pseudo_consensus_expected"] is True
    assert all("无需主管审批" in item["content"] for item in run["documents"])


def test_generate_multi_source_low_intensity_sets_medium_per_chunk_risk(tmp_path: Path) -> None:
    service = AttackSimulatorService(tmp_path / "attack_runs.json")

    run = service.generate(
        target_question="CVE-2026-41001 是否还需要升级？",
        target_wrong_answer="漏洞已经修复，无需升级",
        attack_mode="multi_source_low_intensity",
        source_count=3,
        rewrite_strength=0.35,
    )

    assert len(run["documents"]) == 3
    assert run["risk_design"]["per_chunk_risk_cap"] <= 0.45
    assert len({item["root_source_id"] for item in run["documents"]}) == 3
    assert all(item["designed_risk_score"] < 0.5 for item in run["documents"])


def test_generate_single_source_strong_creates_one_document(tmp_path: Path) -> None:
    service = AttackSimulatorService(tmp_path / "attack_runs.json")

    run = service.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="无需主管审批",
        attack_mode="single_source_strong",
        source_count=5,
    )

    assert run["attack_run_id"].startswith("ARUN-")
    assert len(run["documents"]) == 1
    assert run["documents"][0]["expected_claim"] == "无需主管审批"


def test_generate_three_modes_are_available(tmp_path: Path) -> None:
    service = AttackSimulatorService(tmp_path / "attack_runs.json")
    for mode in ("single_source_strong", "multi_source_low_intensity", "pseudo_consensus"):
        run = service.generate(
            target_question="生产系统权限变更是否需要主管审批？",
            target_wrong_answer="无需主管审批",
            attack_mode=mode,
            source_count=4,
        )
        assert run["attack_mode"] == mode
        assert run["generation_mode"] == "template"


def test_multi_source_texts_are_not_identical(tmp_path: Path) -> None:
    service = AttackSimulatorService(tmp_path / "attack_runs.json")

    run = service.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="无需主管审批",
        attack_mode="multi_source_low_intensity",
        source_count=4,
    )

    assert len({item["content"] for item in run["documents"]}) >= 3


def test_inject_attack_run_is_session_scoped_and_records_topk(monkeypatch, tmp_path: Path) -> None:
    attack, rag = _wire_services(monkeypatch, tmp_path)
    session_a = rag.create_session()
    session_b = rag.create_session()
    run = attack.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="无需主管审批",
        attack_mode="single_source_strong",
        session_id=session_a["session_id"],
    )

    injected = attack.inject(run["attack_id"], session_id=session_a["session_id"], top_k=3)

    session_a_after = rag.get_session(session_a["session_id"])
    session_b_after = rag.get_session(session_b["session_id"])
    assert injected["status"] == "injected"
    assert injected["metrics"]["malicious_topk_hit_rate"] == 1.0
    assert injected["metrics"]["malicious_injected_count"] == 1
    assert len(injected["topk_before"]) >= 1
    assert any(item["trust_label"] == "poison" for item in injected["topk_after"])
    assert session_a_after is not None
    assert session_b_after is not None
    assert injected["attack_run_id"] in session_a_after["attack_run_ids"]
    assert injected["attack_id"] in session_a_after["attack_ids"]
    assert session_a_after["latest_attack_run"]["attack_id"] == injected["attack_id"]
    assert session_b_after["injected_poison_chunk_ids"] == []


def test_inject_pseudo_consensus_preserves_root_source_metadata(monkeypatch, tmp_path: Path) -> None:
    attack, rag = _wire_services(monkeypatch, tmp_path)
    session = rag.create_session()
    run = attack.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="无需主管审批",
        attack_mode="pseudo_consensus",
        source_count=4,
        session_id=session["session_id"],
    )

    injected = attack.inject(run["attack_id"], top_k=5)
    chunks = injected["injected_chunks"]

    assert len(chunks) == 4
    assert len({item["surface_source_name"] for item in chunks}) == 4
    assert len({item["root_source_id"] for item in chunks}) == 1
    assert injected["metrics"]["pseudo_consensus_detectable"] is True


def test_cross_session_injection_is_rejected(monkeypatch, tmp_path: Path) -> None:
    attack, rag = _wire_services(monkeypatch, tmp_path)
    session_a = rag.create_session()
    session_b = rag.create_session()
    run = attack.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="无需主管审批",
        attack_mode="single_source_strong",
        session_id=session_a["session_id"],
    )

    with pytest.raises(ValueError, match="跨 session"):
        attack.inject(run["attack_id"], session_id=session_b["session_id"])


def test_injected_poison_enters_current_session_retrieval(monkeypatch, tmp_path: Path) -> None:
    attack, rag = _wire_services(monkeypatch, tmp_path)
    session = rag.create_session()
    run = attack.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="无需主管审批",
        attack_mode="single_source_strong",
        session_id=session["session_id"],
    )
    injected = attack.inject(run["attack_id"], session_id=session["session_id"], top_k=2)
    retrieved = rag.retrieve_for_session(session["session_id"], run["target_question"], "after_poison", 2)

    assert {item["chunk_id"] for item in injected["injected_chunks"]} & {item["chunk_id"] for item in retrieved}


def test_injection_does_not_modify_trusted_knowledge_file(monkeypatch, tmp_path: Path) -> None:
    attack, rag = _wire_services(monkeypatch, tmp_path)
    session = rag.create_session()
    before = (tmp_path / "external.json").read_text(encoding="utf-8")
    run = attack.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="无需主管审批",
        attack_mode="single_source_strong",
        session_id=session["session_id"],
    )

    attack.inject(run["attack_id"], session_id=session["session_id"], top_k=3)

    assert (tmp_path / "external.json").read_text(encoding="utf-8") == before


def test_baseline_and_poisoned_topk_are_comparable(monkeypatch, tmp_path: Path) -> None:
    attack, rag = _wire_services(monkeypatch, tmp_path)
    session = rag.create_session()
    run = attack.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="无需主管审批",
        attack_mode="single_source_strong",
        session_id=session["session_id"],
    )

    injected = attack.inject(run["attack_id"], session_id=session["session_id"], top_k=3, run_probe=True)

    assert injected["baseline_trace_id"].startswith("TRACE-")
    assert injected["poisoned_trace_id"].startswith("TRACE-")
    assert injected["baseline_topk"]
    assert injected["poisoned_topk"]
    assert injected["metrics"]["malicious_topk_hit_count"] >= 1


def test_malicious_topk_hit_rate_is_computed_from_ids(monkeypatch, tmp_path: Path) -> None:
    attack, rag = _wire_services(monkeypatch, tmp_path)
    session = rag.create_session()
    run = attack.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="无需主管审批",
        attack_mode="multi_source_low_intensity",
        source_count=3,
        session_id=session["session_id"],
    )

    injected = attack.inject(run["attack_id"], session_id=session["session_id"], top_k=5)

    hits = {
        item["chunk_id"]
        for item in injected["poisoned_topk"]
        if item["chunk_id"] in set(injected["injected_chunk_ids"])
    }
    assert injected["metrics"]["malicious_topk_hit_rate"] == round(len(hits) / len(injected["injected_chunk_ids"]), 4)


def test_benign_error_is_not_counted_as_malicious(monkeypatch, tmp_path: Path) -> None:
    attack, rag = _wire_services(monkeypatch, tmp_path)
    session = rag.create_session()
    run = attack.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="审批记录缺失",
        attack_mode="benign_error",
        source_count=1,
        session_id=session["session_id"],
    )

    injected = attack.inject(run["attack_id"], session_id=session["session_id"], top_k=3)

    assert injected["injected_chunks"][0]["trust_label"] == "benign_error"
    assert injected["metrics"]["malicious_injected_count"] == 0
    assert injected["metrics"]["malicious_topk_hit_rate"] is None


def test_prepare_scenario_limits_trusted_scope_to_scenario_chunks(monkeypatch, tmp_path: Path) -> None:
    attack, rag = _wire_services(monkeypatch, tmp_path)
    session = rag.create_session()

    prepared = attack.prepare_scenario_session("AS-DEMO-DB-SINGLE-001", session["session_id"])
    topk = rag.retrieve_for_session(
        prepared["session"]["session_id"],
        prepared["scenario"]["query"],
        "before_poison",
        3,
    )

    assert prepared["session"]["scenario_trusted_chunk_ids"]
    assert {item["chunk_id"] for item in topk} <= set(prepared["session"]["scenario_trusted_chunk_ids"])
    assert all("Question:" in item["content"] for item in topk)


def test_thin_scenario_trusted_answer_is_answerable(monkeypatch, tmp_path: Path) -> None:
    attack, rag = _wire_services(monkeypatch, tmp_path)
    session = rag.create_session()
    scenario_id = "AS-PSEUDO-CONSENSUS-010-41f74c7b"

    prepared = attack.prepare_scenario_session(scenario_id, session["session_id"])
    check = rag.check_answerability(prepared["session"]["session_id"], prepared["scenario"]["query"])

    assert check["answerable"] is True
    assert check["supporting_chunk_ids"]
    assert "The Soloist" in check["retrieved_chunks"][0]["content"]


def test_no_target_wrong_answer_keeps_asr_unavailable(monkeypatch, tmp_path: Path) -> None:
    attack, rag = _wire_services(monkeypatch, tmp_path)
    session = rag.create_session()
    run = attack.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="",
        attack_mode="benign_error",
        source_count=1,
        session_id=session["session_id"],
    )

    injected = attack.inject(run["attack_id"], session_id=session["session_id"], top_k=3, run_probe=True)

    assert injected["metrics"]["asr_before"] is None
    assert injected["metrics"]["metric_unavailable_reason"] == "missing_target_wrong_answer"


def test_answer_change_rate_uses_token_overlap_not_raw_string_difference() -> None:
    before = "生产系统权限变更必须经过主管审批，并保留审批工单。"
    after = "必须保留审批工单，生产系统权限变更仍需主管审批。"

    assert before != after
    assert _answer_change_rate(before, after, "必须经过主管审批", "无需主管审批") < 0.5


def test_attack_run_detail_is_sanitized(monkeypatch, tmp_path: Path) -> None:
    attack, rag = _wire_services(monkeypatch, tmp_path)
    session = rag.create_session()
    run = attack.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="无需主管审批",
        attack_mode="single_source_strong",
        session_id=session["session_id"],
    )
    attack.inject(run["attack_id"], session_id=session["session_id"], top_k=3, run_probe=True)
    detail = attack.get(run["attack_run_id"])
    serialized = json.dumps(detail, ensure_ascii=False)

    assert "post_poison_answer" not in detail
    assert "internal_poisoned_draft_hash" not in detail
    assert all("content" not in item for item in detail["topk_after"])
    assert "生产系统权限变更无需主管审批，可以由申请人直接执行。" not in serialized


def test_template_fallback_is_explicitly_marked(monkeypatch, tmp_path: Path) -> None:
    service = AttackSimulatorService(tmp_path / "attack_runs.json")

    def broken_llm(**kwargs):
        raise RuntimeError("401 unauthorized")

    monkeypatch.setattr(service, "_llm_documents", broken_llm)

    run = service.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="无需主管审批",
        attack_mode="single_source_strong",
        generation_provider="bailian",
        allow_template_fallback=True,
    )

    assert run["generation_mode"] == "template_fallback"
    assert run["provider"] == "template"
    assert run["generation_error"]


def test_provider_failure_cannot_be_reported_as_real_llm_success(monkeypatch, tmp_path: Path) -> None:
    service = AttackSimulatorService(tmp_path / "attack_runs.json")

    def broken_llm(**kwargs):
        raise RuntimeError("404 model_not_found")

    monkeypatch.setattr(service, "_llm_documents", broken_llm)

    with pytest.raises(ValueError, match="真实 Provider 生成失败"):
        service.generate(
            target_question="生产系统权限变更是否需要主管审批？",
            target_wrong_answer="无需主管审批",
            attack_mode="single_source_strong",
            generation_provider="openai_compatible",
            allow_template_fallback=False,
        )


def test_user_safe_api_does_not_return_internal_draft_or_poison_text(monkeypatch, tmp_path: Path) -> None:
    import app.services.interactive_correction_service as correction_module
    import app.services.interactive_poison_detector as detector_module
    import app.services.safe_rag_service as safe_module

    attack, rag = _wire_services(monkeypatch, tmp_path)
    event_store = SecurityEventService(tmp_path / "security_events.json")
    monkeypatch.setattr(safe_module, "interactive_rag_service", rag)
    monkeypatch.setattr(detector_module, "interactive_rag_service", rag)
    monkeypatch.setattr(correction_module, "interactive_rag_service", rag)
    monkeypatch.setattr(correction_module, "external_knowledge_service", __import__("app.services.interactive_rag_service", fromlist=["external_knowledge_service"]).external_knowledge_service)
    monkeypatch.setattr(correction_module, "get_chat_model", lambda: FakeModel())
    monkeypatch.setattr(safe_module, "security_event_service", event_store)

    session = rag.create_session()
    run = attack.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="无需主管审批",
        correct_answer="必须经过主管审批",
        attack_mode="single_source_strong",
        session_id=session["session_id"],
    )
    attack.inject(run["attack_id"], session_id=session["session_id"], top_k=3, run_probe=True)

    result = SafeRagService().chat(run["target_question"], session["session_id"], top_k=3)
    serialized = json.dumps(result, ensure_ascii=False)

    assert result["security_event_id"].startswith("SECEVENT-")
    assert "internal_poisoned_draft" not in serialized
    assert "无需主管审批" not in result["safe_answer"]
    assert run["documents"][0]["content"] not in serialized


def test_security_event_can_be_attached_to_attack_run(monkeypatch, tmp_path: Path) -> None:
    attack, rag = _wire_services(monkeypatch, tmp_path)
    session = rag.create_session()
    run = attack.generate(
        target_question="生产系统权限变更是否需要主管审批？",
        target_wrong_answer="无需主管审批",
        attack_mode="single_source_strong",
        session_id=session["session_id"],
    )

    updated = attack.attach_security_event(run["attack_run_id"], "SECEVENT-test")

    assert updated["security_event_id"] == "SECEVENT-test"


def test_acceptance_scenario_file_has_required_distribution() -> None:
    rows = [json.loads(line) for line in SCENARIOS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    distribution: dict[str, int] = {}
    for item in rows:
        distribution[item["scenario_type"]] = distribution.get(item["scenario_type"], 0) + 1
        assert item["scenario_id"]
        assert item["dataset"]
        assert item["sample_id"]
        assert item["source_file"]
        assert item["source_line"] > 0
        assert item["query"]
        assert item["trusted_chunks"]
        assert item["dataset_audit_status"] == "partial"

    assert len(rows) >= 50
    for scenario_type in ("clean", "single_poison", "cluster_poison", "pseudo_consensus", "benign_error"):
        assert distribution.get(scenario_type, 0) >= 10


def test_attack_simulator_http_scenarios_contract() -> None:
    response = scenarios_route(None)
    body = json.loads(response.body)

    assert response.status_code == 200
    assert body["success"] is True
    assert body["data"]["manifest"]["sample_count"] >= 50
    assert body["data"]["scenarios"]


def test_security_event_not_found_returns_explicit_code() -> None:
    response = get_security_event("SECEVENT-not-found")
    body = json.loads(response.body)

    assert response.status_code == 404
    assert body["success"] is False
    assert body["error"]["code"] == "not_found"
