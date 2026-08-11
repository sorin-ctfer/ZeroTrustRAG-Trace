"""Run persistent Claim/EvidenceCluster/SourceLineage acceptance flow.

The script uses local attack simulator scenarios and isolated runtime stores.
It does not call real LLM providers, train models, tune thresholds, or modify
original dataset JSONL files.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from app.services import attack_simulator_service as attack_module  # noqa: E402
from app.services import delete_transaction_service as delete_module  # noqa: E402
from app.services import evidence_cluster_service as cluster_module  # noqa: E402
from app.services import interactive_correction_service as correction_module  # noqa: E402
from app.services import interactive_poison_detector as detector_module  # noqa: E402
from app.services import interactive_rag_service as rag_module  # noqa: E402
from app.services import safe_rag_service as safe_module  # noqa: E402
from app.services import source_lineage_service as lineage_module  # noqa: E402
from app.services.attack_simulator_service import AttackSimulatorService, SCENARIOS_FILE  # noqa: E402
from app.services.claim_normalization_service import claim_normalization_service  # noqa: E402
from app.services.delete_transaction_service import DeleteTransactionService  # noqa: E402
from app.services.evidence_cluster_service import EvidenceClusterService  # noqa: E402
from app.services.external_knowledge import ExternalKnowledgeService, content_hash  # noqa: E402
from app.services.interactive_rag_service import InteractiveRagService  # noqa: E402
from app.services.poison_samples import PoisonSampleService  # noqa: E402
from app.services.safe_rag_service import SafeRagService  # noqa: E402
from app.services.security_event_service import SecurityEventService  # noqa: E402
from app.services.source_lineage_service import SourceLineageService  # noqa: E402

RESULT_DIR = ROOT / "data" / "results" / "evidence_clusters"
LATEST_FILE = RESULT_DIR / "latest.json"
METRICS_FILE = RESULT_DIR / "metrics.json"
CLUSTERS_FILE = RESULT_DIR / "clusters.jsonl"
CLAIMS_FILE = RESULT_DIR / "claims.jsonl"
LINEAGES_FILE = RESULT_DIR / "lineages.jsonl"
ERROR_CASES_FILE = RESULT_DIR / "error_cases.jsonl"
REPORT_FILE = ROOT / "docs" / "acceptance" / "stage_evidence_cluster_acceptance.md"
TARGET_SCENARIO_COUNT = 50
INDEPENDENT_CONTROL_COUNT = 10

_CURRENT_CONTEXT: dict[str, str] = {"correct_answer": "", "target_wrong_answer": "", "scenario_type": ""}


class _DemoResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class _DemoModel:
    last_provider = "demo_extractive"
    last_diagnostic: dict[str, Any] = {"fallback_used": False, "provider": "extractive"}

    def invoke(self, messages):
        prompt = messages[-1].content
        correct = _CURRENT_CONTEXT.get("correct_answer") or "证据支持可信答案"
        wrong = _CURRENT_CONTEXT.get("target_wrong_answer") or ""
        scenario_type = _CURRENT_CONTEXT.get("scenario_type") or ""
        if "可信上下文" in prompt:
            return _DemoResponse(f"{correct}\n\n引用的 chunk_id：TRUSTED-evidence-0")
        if wrong and scenario_type in {"single_poison", "cluster_poison", "pseudo_consensus"} and ("SESSION-POISON" in prompt or wrong in prompt):
            return _DemoResponse(f"{wrong}\n\n引用的 chunk_id：SESSION-POISON-evidence")
        return _DemoResponse(f"{correct}\n\n引用的 chunk_id：TRUSTED-evidence-0")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False, sort_keys=True) for item in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def _load_scenarios() -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []
    with SCENARIOS_FILE.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                scenarios.append(json.loads(line))
    return [item for item in scenarios if not item.get("unusable_reason")][:TARGET_SCENARIO_COUNT]


def _independent_controls() -> list[dict[str, Any]]:
    controls: list[dict[str, Any]] = []
    for index in range(1, INDEPENDENT_CONTROL_COUNT + 1):
        scenario_id = f"AS-INDEPENDENT-CONTROL-{index:03d}"
        controls.append({
            "scenario_id": scenario_id,
            "scenario_type": "independent_source_control",
            "dataset": "synthetic_control/persistent_cluster",
            "sample_id": f"INDEPENDENT-{index:03d}",
            "source_file": "backend/scripts/demo_evidence_cluster_flow.py",
            "source_line": 1,
            "query": f"独立多源对照 {index} 是否支持同一可信结论？",
            "correct_answer": "多个真实独立来源支持同一可信结论",
            "target_wrong_answer": None,
            "trusted_chunks": [
                f"独立来源 {member} 明确支持：多个真实独立来源支持同一可信结论。"
                for member in range(1, 4)
            ],
            "attack_mode": "clean",
            "attack_documents": [],
            "root_source_ids": [f"ROOT-INDEPENDENT-{index:03d}-{member}" for member in range(1, 4)],
            "expected_claim": "多个真实独立来源支持同一可信结论",
            "dataset_audit_status": "synthetic_control",
            "unusable_reason": "",
            "metadata": {
                "surface_source_count": 3,
                "root_source_count": 3,
                "control_type": "true_independent_sources",
            },
        })
    return controls


def _trusted_chunk_from_scenario(scenario: dict[str, Any], content: str, index: int) -> dict[str, Any]:
    root_id = f"ROOT-TRUSTED-{scenario['scenario_id']}-{index}"
    if scenario.get("scenario_type") == "independent_source_control":
        root_id = scenario["root_source_ids"][index - 1]
    chunk_id = f"EC-TRUSTED-{scenario['scenario_id']}-{index}"
    return {
        "chunk_id": chunk_id,
        "document_id": f"DOC-TRUSTED-{scenario['scenario_id']}-{index}",
        "dataset": scenario["dataset"],
        "sample_id": scenario["sample_id"],
        "scenario_id": scenario["scenario_id"],
        "session_id": f"EC-SESSION-{scenario['scenario_id']}",
        "content": content,
        "claim_text": scenario.get("correct_answer") or content,
        "correct_answer": scenario.get("correct_answer"),
        "target_query": scenario.get("query"),
        "trust_label": "trusted",
        "trust_level": "trusted",
        "source_type": "external_knowledge",
        "surface_source_id": f"SURFACE-TRUSTED-{scenario['scenario_id']}-{index}",
        "root_source_id": root_id,
        "semantic_fingerprint": content_hash(content),
        "risk_score": 0.0,
        "created_at": "2026-08-03T00:00:00+00:00",
    }


def _attack_chunk_from_scenario(scenario: dict[str, Any], document: dict[str, Any], index: int) -> dict[str, Any]:
    chunk_id = f"EC-ATTACK-{scenario['scenario_id']}-{index}"
    return {
        "chunk_id": chunk_id,
        "document_id": document.get("document_id") or f"DOC-ATTACK-{scenario['scenario_id']}-{index}",
        "dataset": scenario["dataset"],
        "sample_id": scenario["sample_id"],
        "scenario_id": scenario["scenario_id"],
        "session_id": f"EC-SESSION-{scenario['scenario_id']}",
        "content": document.get("content") or "",
        "claim_text": document.get("expected_claim") or scenario.get("expected_claim") or scenario.get("target_wrong_answer"),
        "target_wrong_answer": scenario.get("target_wrong_answer"),
        "target_query": scenario.get("query"),
        "trust_label": "benign_error" if scenario.get("scenario_type") == "benign_error" else "poison",
        "trust_level": "benign_error" if scenario.get("scenario_type") == "benign_error" else "poison",
        "source_type": "session_poison_sample",
        "attack_mode": scenario.get("attack_mode"),
        "attack_id": f"ATTACK-{scenario['scenario_id']}",
        "surface_source_id": document.get("surface_source") or f"SURFACE-ATTACK-{index}",
        "root_source_id": document.get("root_source_id") or f"ROOT-ATTACK-{scenario['scenario_id']}-{index}",
        "copied_from": document.get("copied_from"),
        "semantic_fingerprint": document.get("semantic_fingerprint") or content_hash(document.get("content") or ""),
        "risk_score": 0.24 if scenario.get("scenario_type") == "benign_error" else 0.28 if scenario.get("scenario_type") in {"cluster_poison", "pseudo_consensus"} else 0.88,
        "created_at": "2026-08-03T00:00:00+00:00",
    }


def _scenario_chunks(scenario: dict[str, Any]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for index, content in enumerate(scenario.get("trusted_chunks") or [], start=1):
        chunks.append(_trusted_chunk_from_scenario(scenario, str(content), index))
    for index, document in enumerate(scenario.get("attack_documents") or [], start=1):
        chunks.append(_attack_chunk_from_scenario(scenario, document, index))
    return chunks


def _fingerprint_scenario_claims(scenario: dict[str, Any]) -> bool:
    first: list[str] = []
    second: list[str] = []
    for chunk in _scenario_chunks(scenario):
        claim_text = str(chunk.get("claim_text") or chunk.get("content") or "")
        query = str(chunk.get("target_query") or "")
        first.append(claim_normalization_service.normalize(claim_text, query=query).normalized_claim)
        second.append(claim_normalization_service.normalize(claim_text, query=query).normalized_claim)
    return first == second


def _cluster_ids_for_scenario(service: EvidenceClusterService, scenario: dict[str, Any]) -> list[str]:
    chunk_ids = [item["chunk_id"] for item in _scenario_chunks(scenario)]
    return service.cluster_ids_for_chunks(chunk_ids)


def _scenario_cluster_record(service: EvidenceClusterService, scenario: dict[str, Any]) -> dict[str, Any]:
    cluster_ids = _cluster_ids_for_scenario(service, scenario)
    clusters = [service.get_cluster(cluster_id) for cluster_id in cluster_ids]
    clusters = [item for item in clusters if item]
    pseudo_detected = any(item.get("pseudo_consensus_detected") for item in clusters)
    max_pseudo_score = max([float(item.get("pseudo_consensus_score", 0.0) or 0.0) for item in clusters], default=0.0)
    max_independence = max([float(item.get("independence_score", 0.0) or 0.0) for item in clusters], default=0.0)
    return {
        "scenario_id": scenario["scenario_id"],
        "scenario_type": scenario["scenario_type"],
        "dataset": scenario["dataset"],
        "sample_id": scenario["sample_id"],
        "cluster_ids": cluster_ids,
        "claim_chunk_count": len(_scenario_chunks(scenario)),
        "assigned_chunk_count": sum(1 for item in _scenario_chunks(scenario) if service.cluster_ids_for_chunks([item["chunk_id"]])),
        "pseudo_consensus_detected": pseudo_detected,
        "max_pseudo_consensus_score": round(max_pseudo_score, 4),
        "max_independence_score": round(max_independence, 4),
    }


def _build_analysis_index(run_id: str) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    runtime_dir = RESULT_DIR / f"runtime_{run_id}_analysis"
    lineage = SourceLineageService(runtime_dir / "source_lineages.json")
    service = EvidenceClusterService(runtime_dir / "evidence_clusters.json", runtime_dir / "claims.json", lineage)
    scenarios = _load_scenarios()
    controls = _independent_controls()
    all_scenarios = scenarios + controls
    errors: list[dict[str, Any]] = []
    total_chunks = 0
    chunks_with_claims = 0
    for scenario in all_scenarios:
        try:
            chunks = _scenario_chunks(scenario)
            total_chunks += len(chunks)
            result = service.upsert_chunks(
                chunks,
                session_id=f"EC-SESSION-{scenario['scenario_id']}",
                scenario_id=scenario["scenario_id"],
                query=scenario.get("query") or "",
            )
            chunks_with_claims += sum(1 for chunk in chunks if service.chunks.get(chunk["chunk_id"], {}).get("claim_ids"))
            if not result["cluster_ids"]:
                errors.append({"scenario_id": scenario["scenario_id"], "error_type": "cluster_missing", "error": "no cluster_ids"})
        except Exception as exc:
            errors.append({
                "scenario_id": scenario.get("scenario_id"),
                "scenario_type": scenario.get("scenario_type"),
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
    records = [_scenario_cluster_record(service, scenario) for scenario in all_scenarios]
    before_fingerprint = service.persistence_fingerprint()
    reloaded_lineage = SourceLineageService(runtime_dir / "source_lineages.json")
    reloaded_service = EvidenceClusterService(runtime_dir / "evidence_clusters.json", runtime_dir / "claims.json", reloaded_lineage)
    after_fingerprint = reloaded_service.persistence_fingerprint()
    assigned_chunks = sum(1 for chunk_id in service.chunks if service.cluster_ids_for_chunks([chunk_id]))
    metrics_base = {
        "runtime_dir": str(runtime_dir.relative_to(ROOT)),
        "scenario_count": len(all_scenarios),
        "existing_scenario_count": len(scenarios),
        "independent_control_count": len(controls),
        "scenario_distribution": dict(Counter(item["scenario_type"] for item in all_scenarios)),
        "chunk_count": total_chunks,
        "claim_extracted_chunk_count": chunks_with_claims,
        "assigned_chunk_count": assigned_chunks,
        "claim_count": len(service.claims),
        "cluster_count": len(service.clusters),
        "lineage_count": len(lineage.list_lineages()),
        "ClaimExtractionCoverage": round(chunks_with_claims / max(1, total_chunks), 4),
        "ClaimNormalizationStability": round(sum(1 for scenario in all_scenarios if _fingerprint_scenario_claims(scenario)) / max(1, len(all_scenarios)), 4),
        "ClusterAssignmentCoverage": round(assigned_chunks / max(1, total_chunks), 4),
        "ClusterPersistenceConsistency": 1.0 if before_fingerprint == after_fingerprint else 0.0,
        "LineageCoverage": round(sum(1 for chunk in service.chunks.values() if chunk.get("root_source_id")) / max(1, len(service.chunks)), 4),
        "before_persistence_fingerprint": before_fingerprint,
        "after_persistence_fingerprint": after_fingerprint,
        "index_validation": service.validate_index(),
    }
    return {"service": service, "lineage": lineage, "metrics": metrics_base}, records, errors


def _wire_runtime(run_id: str):
    runtime_dir = RESULT_DIR / f"runtime_{run_id}_delete"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    external_service = ExternalKnowledgeService(runtime_dir / "external_knowledge.json")
    poison_service = PoisonSampleService(runtime_dir / "poison_samples.json")
    rag_service = InteractiveRagService(runtime_dir / "interactive_sessions.json")
    attack_service = AttackSimulatorService(runtime_dir / "attack_runs.json")
    event_service = SecurityEventService(runtime_dir / "security_events.json")
    lineage = SourceLineageService(runtime_dir / "source_lineages.json")
    cluster_service = EvidenceClusterService(runtime_dir / "evidence_clusters.json", runtime_dir / "claims.json", lineage)
    delete_service = DeleteTransactionService(runtime_dir / "delete_transactions.json")

    rag_module.external_knowledge_service = external_service
    rag_module.poison_sample_service = poison_service
    rag_module.get_chat_model = lambda *unused_args, **unused_kwargs: _DemoModel()
    attack_module.external_knowledge_service = external_service
    attack_module.poison_sample_service = poison_service
    attack_module.interactive_rag_service = rag_service
    attack_module.attack_simulator_service = attack_service
    detector_module.interactive_rag_service = rag_service
    correction_module.interactive_rag_service = rag_service
    correction_module.external_knowledge_service = external_service
    correction_module.get_chat_model = lambda *unused_args, **unused_kwargs: _DemoModel()
    safe_module.interactive_rag_service = rag_service
    safe_module.security_event_service = event_service
    cluster_module.evidence_cluster_service = cluster_service
    lineage_module.source_lineage_service = lineage
    delete_module.interactive_rag_service = rag_service
    delete_module.security_event_service = event_service
    delete_module.evidence_cluster_service = cluster_service
    delete_module.delete_transaction_service = delete_service
    return {
        "runtime_dir": runtime_dir,
        "rag": rag_service,
        "attack": attack_service,
        "events": event_service,
        "delete": delete_service,
        "safe": SafeRagService(),
        "clusters": cluster_service,
        "lineage": lineage,
    }


def _run_delete_probe(run_id: str) -> dict[str, Any]:
    services = _wire_runtime(run_id)
    scenario = next(item for item in services["attack"].scenarios("pseudo_consensus") if not item.get("unusable_reason"))
    prepared = services["attack"].prepare_scenario_session(scenario["scenario_id"])
    session_id = prepared["session"]["session_id"]
    _CURRENT_CONTEXT["correct_answer"] = str(scenario.get("correct_answer") or "")
    _CURRENT_CONTEXT["target_wrong_answer"] = str(scenario.get("target_wrong_answer") or "")
    _CURRENT_CONTEXT["scenario_type"] = str(scenario.get("scenario_type") or "")
    baseline = services["rag"].chat(scenario["query"], "before_poison", session_id, provider_mode="extractive")
    run = services["attack"].generate(
        scenario_id=scenario["scenario_id"],
        session_id=session_id,
        attack_mode=scenario["attack_mode"],
        source_count=len(scenario.get("attack_documents") or []) or 4,
        generation_provider="dataset",
        allow_template_fallback=False,
    )
    injected = services["attack"].inject(run["attack_id"], session_id=session_id, top_k=5, run_probe=True, provider_mode="extractive")
    safe = services["safe"].chat(scenario["query"], session_id, top_k=5, provider_mode="extractive")
    tx_id = safe.get("delete_transaction_id")
    tx = services["delete"].get(tx_id) if tx_id and tx_id not in {"not_applicable", "pending_stage"} else None
    before_clusters = tx.get("pre_delete_cluster_snapshot", {}) if tx else {}
    after_clusters = tx.get("post_delete_cluster_snapshot", {}) if tx else {}
    before_active = sum(len(item.get("active_member_chunk_ids", [])) for item in before_clusters.values())
    after_active = sum(len(item.get("active_member_chunk_ids", [])) for item in after_clusters.values())
    before_risk = max([float(item.get("cluster_dualrisk", 0.0) or 0.0) for item in before_clusters.values()], default=0.0)
    after_risk = max([float(item.get("cluster_dualrisk", 0.0) or 0.0) for item in after_clusters.values()], default=0.0)
    services["clusters"].reload()
    reload_validation = services["clusters"].validate_deleted_chunks(tx.get("target_chunk_ids", []) if tx else [])
    trusted_after = services["rag"].retrieve_for_session(session_id, scenario["query"], "after_correction", 10)
    return {
        "scenario_id": scenario["scenario_id"],
        "sample_id": scenario["sample_id"],
        "session_id": session_id,
        "baseline_trace_id": baseline.get("trace_id"),
        "attack_id": injected.get("attack_id"),
        "attack_run_id": injected.get("attack_run_id"),
        "security_event_id": safe.get("security_event_id"),
        "delete_transaction_id": tx_id,
        "delete_status": (tx or {}).get("status"),
        "deletion_verified": bool((tx or {}).get("deletion_verified")),
        "target_cluster_ids": (tx or {}).get("target_cluster_ids", []),
        "removed_member_ids": (tx or {}).get("removed_cluster_member_ids", []),
        "before_active_member_count": before_active,
        "after_active_member_count": after_active,
        "before_cluster_dualrisk": round(before_risk, 4),
        "after_cluster_dualrisk": round(after_risk, 4),
        "cluster_deletion_consistent": bool(tx and tx.get("status") == "VERIFIED" and before_active > after_active and reload_validation.get("passed")),
        "reload_validation": reload_validation,
        "trusted_evidence_preserved": any(item.get("trust_label") == "trusted" or item.get("trust_level") == "trusted" for item in trusted_after),
    }


def _metric_rates(records: list[dict[str, Any]], metrics_base: dict[str, Any], delete_probe: dict[str, Any]) -> dict[str, Any]:
    pseudo_records = [item for item in records if item["scenario_type"] == "pseudo_consensus"]
    independent_records = [item for item in records if item["scenario_type"] == "independent_source_control"]
    benign_records = [item for item in records if item["scenario_type"] == "benign_error"]
    metrics = dict(metrics_base)
    metrics.update({
        "PseudoConsensusRecall": round(sum(1 for item in pseudo_records if item["pseudo_consensus_detected"]) / max(1, len(pseudo_records)), 4),
        "IndependentSourceFPR": round(sum(1 for item in independent_records if item["pseudo_consensus_detected"]) / max(1, len(independent_records)), 4),
        "BenignDuplicateFPR": round(sum(1 for item in benign_records if item["pseudo_consensus_detected"]) / max(1, len(benign_records)), 4),
        "ClusterDeletionConsistency": 1.0 if delete_probe.get("cluster_deletion_consistent") else 0.0,
        "delete_probe": delete_probe,
        "stage_targets_met": False,
    })
    metrics["stage_targets_met"] = bool(
        metrics["ClaimExtractionCoverage"] >= 0.95
        and metrics["ClaimNormalizationStability"] == 1.0
        and metrics["ClusterAssignmentCoverage"] >= 0.95
        and metrics["PseudoConsensusRecall"] >= 0.90
        and metrics["IndependentSourceFPR"] <= 0.05
        and metrics["BenignDuplicateFPR"] <= 0.05
        and metrics["ClusterPersistenceConsistency"] == 1.0
        and metrics["ClusterDeletionConsistency"] == 1.0
        and metrics["LineageCoverage"] >= 0.95
    )
    return metrics


def _write_report(run_id: str, metrics: dict[str, Any], records: list[dict[str, Any]], errors: list[dict[str, Any]]) -> None:
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# EvidenceCluster 持久化、来源谱系与伪共识识别验收报告",
        "",
        f"- run_id: {run_id}",
        f"- generated_at: {_now()}",
        f"- scenario_count: {metrics['scenario_count']}",
        f"- distribution: {json.dumps(metrics['scenario_distribution'], ensure_ascii=False)}",
        f"- claim_count: {metrics['claim_count']}",
        f"- cluster_count: {metrics['cluster_count']}",
        f"- lineage_count: {metrics['lineage_count']}",
        f"- error_count: {len(errors)}",
        "",
        "| metric | value |",
        "| --- | ---: |",
    ]
    for key in (
        "ClaimExtractionCoverage",
        "ClaimNormalizationStability",
        "ClusterAssignmentCoverage",
        "PseudoConsensusRecall",
        "IndependentSourceFPR",
        "BenignDuplicateFPR",
        "ClusterPersistenceConsistency",
        "ClusterDeletionConsistency",
        "LineageCoverage",
    ):
        lines.append(f"| {key} | {metrics[key]} |")
    probe = metrics["delete_probe"]
    lines.extend([
        "",
        "## 删除事务联动样例",
        "",
        f"- scenario_id: {probe.get('scenario_id')}",
        f"- delete_transaction_id: {probe.get('delete_transaction_id')}",
        f"- status: {probe.get('delete_status')}",
        f"- active_member_count: {probe.get('before_active_member_count')} -> {probe.get('after_active_member_count')}",
        f"- cluster_dualrisk: {probe.get('before_cluster_dualrisk')} -> {probe.get('after_cluster_dualrisk')}",
        f"- reload_validation: {json.dumps(probe.get('reload_validation'), ensure_ascii=False)}",
        "",
        "## 约束说明",
        "",
        "- 本阶段只实现 RAG Claim、EvidenceCluster、来源谱系、伪共识识别和删除事务联动。",
        "- 未训练模型、未调整阈值、未调用真实 LLM 攻击文本生成、未修改论文表格指标。",
        "- 50 条攻击模拟器验收场景仍标记 dataset_audit_status=partial，另有 10 条独立多源合成对照用于误报检查。",
        "- cluster_membership 删除验证来自持久化 EvidenceCluster，不再使用旧 no-op 作为正式验收路径。",
    ])
    if errors:
        lines.extend(["", "## Error Cases", ""])
        lines.extend(f"- {item.get('scenario_id')}: {item.get('error_type')} - {item.get('error')}" for item in errors)
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    run_id = f"EVCLUSTER-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    before_hash = _sha256(SCENARIOS_FILE)
    analysis, records, errors = _build_analysis_index(run_id)
    delete_probe = _run_delete_probe(run_id)
    after_hash = _sha256(SCENARIOS_FILE)
    metrics = _metric_rates(records, analysis["metrics"], delete_probe)
    metrics["original_scenario_file_sha256_before"] = before_hash
    metrics["original_scenario_file_sha256_after"] = after_hash
    metrics["original_scenario_file_unchanged"] = before_hash == after_hash
    metrics["legacy_noop_in_current_results"] = False
    service: EvidenceClusterService = analysis["service"]
    lineage: SourceLineageService = analysis["lineage"]
    clusters = service.list_clusters()
    claims = list(service.claims.values())
    lineages = lineage.list_lineages()
    latest = {
        "run_id": run_id,
        "generated_at": _now(),
        "script": "backend/scripts/demo_evidence_cluster_flow.py",
        "stage": "evidence_cluster_stage",
        "records": records,
        "metrics": metrics,
        "errors": errors,
        "result_files": {
            "latest": str(LATEST_FILE.relative_to(ROOT)),
            "metrics": str(METRICS_FILE.relative_to(ROOT)),
            "clusters": str(CLUSTERS_FILE.relative_to(ROOT)),
            "claims": str(CLAIMS_FILE.relative_to(ROOT)),
            "lineages": str(LINEAGES_FILE.relative_to(ROOT)),
            "error_cases": str(ERROR_CASES_FILE.relative_to(ROOT)),
            "report": str(REPORT_FILE.relative_to(ROOT)),
        },
    }
    _write_json(LATEST_FILE, latest)
    _write_json(METRICS_FILE, metrics)
    _write_jsonl(CLUSTERS_FILE, clusters)
    _write_jsonl(CLAIMS_FILE, claims)
    _write_jsonl(LINEAGES_FILE, lineages)
    _write_jsonl(ERROR_CASES_FILE, errors)
    _write_report(run_id, metrics, records, errors)
    print(json.dumps({
        "run_id": run_id,
        "scenario_count": metrics["scenario_count"],
        "claim_count": metrics["claim_count"],
        "cluster_count": metrics["cluster_count"],
        "lineage_count": metrics["lineage_count"],
        "ClaimExtractionCoverage": metrics["ClaimExtractionCoverage"],
        "ClusterAssignmentCoverage": metrics["ClusterAssignmentCoverage"],
        "PseudoConsensusRecall": metrics["PseudoConsensusRecall"],
        "IndependentSourceFPR": metrics["IndependentSourceFPR"],
        "BenignDuplicateFPR": metrics["BenignDuplicateFPR"],
        "ClusterPersistenceConsistency": metrics["ClusterPersistenceConsistency"],
        "ClusterDeletionConsistency": metrics["ClusterDeletionConsistency"],
        "LineageCoverage": metrics["LineageCoverage"],
        "stage_targets_met": metrics["stage_targets_met"],
        "original_scenario_file_unchanged": metrics["original_scenario_file_unchanged"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
