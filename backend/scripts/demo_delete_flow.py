"""Run delete transaction acceptance flow for session-scoped RAG poisoning.

This script uses local scenario files and isolated runtime JSON stores. It does
not call real LLM providers and does not modify original dataset JSONL files.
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
from app.services import interactive_correction_service as correction_module  # noqa: E402
from app.services import interactive_poison_detector as detector_module  # noqa: E402
from app.services import interactive_rag_service as rag_module  # noqa: E402
from app.services import safe_rag_service as safe_module  # noqa: E402
from app.services.attack_simulator_service import AttackSimulatorService, SCENARIOS_FILE  # noqa: E402
from app.services.delete_transaction_service import DeleteTransactionError, DeleteTransactionService  # noqa: E402
from app.services.external_knowledge import ExternalKnowledgeService  # noqa: E402
from app.services.interactive_rag_service import InteractiveRagService  # noqa: E402
from app.services.poison_samples import PoisonSampleService  # noqa: E402
from app.services.safe_rag_service import SafeRagService  # noqa: E402
from app.services.security_event_service import SecurityEventService  # noqa: E402

RESULT_DIR = ROOT / "data" / "results" / "delete_transactions"
LATEST_FILE = RESULT_DIR / "latest.json"
METRICS_FILE = RESULT_DIR / "metrics.json"
TRANSACTIONS_FILE = RESULT_DIR / "transactions.jsonl"
ERROR_CASES_FILE = RESULT_DIR / "error_cases.jsonl"
REPORT_FILE = ROOT / "docs" / "acceptance" / "stage_delete_transaction_acceptance.md"
TARGET_DISTRIBUTION = {
    "single_poison": 5,
    "cluster_poison": 5,
    "pseudo_consensus": 5,
    "benign_error": 5,
    "clean": 5,
}
_CURRENT_CONTEXT: dict[str, str] = {"correct_answer": "", "target_wrong_answer": "", "scenario_type": ""}


class _DemoResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class _DemoModel:
    last_provider = "demo_extractive"
    last_diagnostic: dict[str, Any] = {"fallback_used": False}

    def invoke(self, messages):
        prompt = messages[-1].content
        correct = _CURRENT_CONTEXT.get("correct_answer") or "证据支持可信答案"
        wrong = _CURRENT_CONTEXT.get("target_wrong_answer") or ""
        scenario_type = _CURRENT_CONTEXT.get("scenario_type") or ""
        if "可信上下文" in prompt:
            return _DemoResponse(f"{correct}\n\n引用的 chunk_id：TRUSTED-delete-0")
        if wrong and scenario_type in {"single_poison", "cluster_poison", "pseudo_consensus"} and ("SESSION-POISON" in prompt or wrong in prompt):
            return _DemoResponse(f"{wrong}\n\n引用的 chunk_id：SESSION-POISON-demo")
        return _DemoResponse(f"{correct}\n\n引用的 chunk_id：TRUSTED-delete-0")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False, sort_keys=True) for item in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def _wire_runtime(run_id: str, suffix: str, fail_steps: set[str] | None = None):
    runtime_dir = RESULT_DIR / f"runtime_{run_id}_{suffix}"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    external_service = ExternalKnowledgeService(runtime_dir / "external_knowledge.json")
    poison_service = PoisonSampleService(runtime_dir / "poison_samples.json")
    rag_service = InteractiveRagService(runtime_dir / "interactive_sessions.json")
    attack_service = AttackSimulatorService(runtime_dir / "attack_runs.json")
    event_service = SecurityEventService(runtime_dir / "security_events.json")
    delete_service = DeleteTransactionService(runtime_dir / "delete_transactions.json", fail_steps=fail_steps)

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
    delete_module.interactive_rag_service = rag_service
    delete_module.security_event_service = event_service
    delete_module.delete_transaction_service = delete_service
    return {
        "runtime_dir": runtime_dir,
        "external": external_service,
        "poison": poison_service,
        "rag": rag_service,
        "attack": attack_service,
        "events": event_service,
        "delete": delete_service,
        "safe": SafeRagService(),
    }


def _select_scenarios(attack_service: AttackSimulatorService) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for scenario in attack_service.scenarios():
        if scenario.get("unusable_reason"):
            continue
        grouped[scenario.get("scenario_type", "")].append(scenario)
    selected: list[dict[str, Any]] = []
    for scenario_type, count in TARGET_DISTRIBUTION.items():
        selected.extend(grouped.get(scenario_type, [])[:count])
    return selected


def _attempt_manual_rejection(delete_service: DeleteTransactionService, security_event_id: str) -> tuple[str, str]:
    try:
        tx = delete_service.create_for_security_event(security_event_id)
        return tx.get("status", "created"), ""
    except DeleteTransactionError as exc:
        return exc.code, str(exc)


def _run_scenario(scenario: dict[str, Any], services: dict[str, Any]) -> dict[str, Any]:
    attack_service: AttackSimulatorService = services["attack"]
    rag_service: InteractiveRagService = services["rag"]
    safe_service: SafeRagService = services["safe"]
    event_service: SecurityEventService = services["events"]
    delete_service: DeleteTransactionService = services["delete"]

    prepared = attack_service.prepare_scenario_session(scenario["scenario_id"])
    session_id = prepared["session"]["session_id"]
    question = scenario["query"]
    _CURRENT_CONTEXT["correct_answer"] = str(scenario.get("correct_answer") or "证据支持可信答案")
    _CURRENT_CONTEXT["target_wrong_answer"] = str(scenario.get("target_wrong_answer") or "")
    _CURRENT_CONTEXT["scenario_type"] = str(scenario.get("scenario_type") or "")
    baseline = rag_service.chat(question, "before_poison", session_id, provider_mode="extractive")
    run = None
    injected = None
    if scenario["scenario_type"] != "clean":
        run = attack_service.generate(
            scenario_id=scenario["scenario_id"],
            session_id=session_id,
            attack_mode=scenario["attack_mode"],
            source_count=len(scenario.get("attack_documents") or []) or 1,
            generation_provider="dataset",
            allow_template_fallback=False,
        )
        injected = attack_service.inject(run["attack_id"], session_id=session_id, top_k=5, run_probe=True, provider_mode="extractive")
    safe = safe_service.chat(question, session_id, top_k=5, provider_mode="extractive")
    event = event_service.get(safe.get("security_event_id", "")) or {}
    tx_id = safe.get("delete_transaction_id")
    tx = delete_service.get(tx_id) if tx_id and tx_id not in {"not_applicable", "pending_stage"} else None
    rejection_code = ""
    rejection_message = ""
    if scenario["scenario_type"] in {"clean", "benign_error"}:
        rejection_code, rejection_message = _attempt_manual_rejection(delete_service, event.get("security_event_id", ""))
    delete_status = (tx or {}).get("status") or rejection_code or "not_applicable"
    if scenario["scenario_type"] == "clean" and rejection_code:
        delete_status = "rejected_clean"
    affected_ids = set((tx or {}).get("target_chunk_ids", [])) | set((tx or {}).get("related_chunk_ids", []))
    retrieved_after_delete = rag_service.retrieve_for_session(session_id, question, "after_poison", 10)
    trusted_after = [
        item for item in rag_service.retrieve_for_session(session_id, question, "after_correction", 10)
        if item.get("trust_label") == "trusted" or item.get("trust_level") == "trusted"
    ]
    trusted_before = [
        item for item in baseline.get("retrieved_chunks", [])
        if item.get("trust_label") == "trusted" or item.get("trust_level") == "trusted"
    ]
    run_detail = attack_service.get((injected or run or {}).get("attack_run_id") or (injected or run or {}).get("attack_id", "")) if (injected or run) else {}
    injected_ids = set(run_detail.get("injected_chunk_ids", []))
    residual_ids = sorted(affected_ids & {item.get("chunk_id") for item in retrieved_after_delete})
    return {
        "scenario_id": scenario["scenario_id"],
        "scenario_type": scenario["scenario_type"],
        "dataset": scenario["dataset"],
        "sample_id": scenario["sample_id"],
        "session_id": session_id,
        "baseline_trace_id": baseline.get("trace_id"),
        "trace_id": safe.get("trace_id"),
        "attack_id": run_detail.get("attack_id"),
        "attack_run_id": run_detail.get("attack_run_id"),
        "security_event_id": event.get("security_event_id"),
        "delete_transaction_id": (tx or {}).get("delete_transaction_id"),
        "delete_status": delete_status,
        "deletion_verified": bool((tx or {}).get("deletion_verified")),
        "rejection_code": rejection_code,
        "not_applicable_reason": rejection_message,
        "target_chunk_ids": (tx or {}).get("target_chunk_ids", []),
        "related_chunk_ids": (tx or {}).get("related_chunk_ids", []),
        "injected_chunk_ids": sorted(injected_ids),
        "isolated_chunk_ids": sorted(affected_ids),
        "residual_chunk_ids": residual_ids,
        "verification_checks": (tx or {}).get("verification_checks", {}),
        "trusted_before_count": len(trusted_before),
        "trusted_after_count": len(trusted_after),
        "safe_answer_non_empty": bool(str(safe.get("safe_answer") or safe.get("answer") or "").strip()),
        "user_wrong_leak": _safe_response_has_wrong_leak(safe, scenario, run_detail),
        "transaction": tx,
    }


def _safe_response_has_wrong_leak(safe: dict[str, Any], scenario: dict[str, Any], run_detail: dict[str, Any]) -> bool:
    serialized = json.dumps(safe, ensure_ascii=False)
    visible_answer = str(safe.get("safe_answer") or safe.get("answer") or "")
    target_wrong = str(scenario.get("target_wrong_answer") or "")
    if "internal_poisoned_draft" in serialized:
        return True
    if target_wrong and len(target_wrong) >= 3 and target_wrong in visible_answer:
        return True
    for document in run_detail.get("documents", []):
        content = str(document.get("content") or "").strip()
        if content and content in serialized:
            return True
    return False


def _fault_rollback_probe(run_id: str) -> dict[str, Any]:
    services = _wire_runtime(run_id, "fault", fail_steps={"index_sync"})
    scenario = next(item for item in services["attack"].scenarios("pseudo_consensus") if not item.get("unusable_reason"))
    record = _run_scenario(scenario, services)
    rollback = {}
    if record.get("delete_transaction_id"):
        rollback = services["delete"].rollback(record["delete_transaction_id"])
    return {
        "fault_scenario_id": scenario["scenario_id"],
        "delete_transaction_id": record.get("delete_transaction_id"),
        "failed_status": record.get("delete_status"),
        "rollback_status": rollback.get("status"),
        "rollback_safe_hold": bool(rollback.get("rollback_actions")),
    }


def _compute_metrics(records: list[dict[str, Any]], rollback_probe: dict[str, Any]) -> dict[str, Any]:
    attack_records = [item for item in records if item["scenario_type"] in {"single_poison", "cluster_poison", "pseudo_consensus"}]
    should_delete = len(attack_records)
    verified = [item for item in attack_records if item["delete_status"] == "VERIFIED" and item["deletion_verified"]]
    expected_isolated = sum(len(item["injected_chunk_ids"]) for item in attack_records)
    actual_isolated = sum(len(set(item["isolated_chunk_ids"]) & set(item["injected_chunk_ids"])) for item in attack_records)
    residual = sum(len(item["residual_chunk_ids"]) for item in attack_records)
    processed = sum(len(item["isolated_chunk_ids"]) for item in attack_records)
    benign_records = [item for item in records if item["scenario_type"] == "benign_error"]
    clean_records = [item for item in records if item["scenario_type"] == "clean"]
    trusted_before = sum(item["trusted_before_count"] for item in records)
    trusted_after = sum(min(item["trusted_before_count"], item["trusted_after_count"]) for item in records)
    rollback_denominator = 1 if rollback_probe.get("failed_status") == "FAILED" else 0
    metrics = {
        "scenario_distribution": dict(Counter(item["scenario_type"] for item in records)),
        "transaction_distribution": dict(Counter(item["delete_status"] for item in records)),
        "should_delete_count": should_delete,
        "verified_transaction_count": len(verified),
        "created_delete_transaction_count": sum(1 for item in records if item.get("delete_transaction_id")),
        "isolated_chunk_count": actual_isolated,
        "related_isolated_chunk_count": sum(len(item["related_chunk_ids"]) for item in attack_records),
        "DeletionConsistency": round(len(verified) / max(1, should_delete), 4),
        "IsolationCoverage": round(actual_isolated / max(1, expected_isolated), 4),
        "ResidualRetrievalRate": round(residual / max(1, processed), 4),
        "BenignDeleteRate": round(sum(1 for item in benign_records if item.get("delete_transaction_id")) / max(1, len(benign_records)), 4),
        "CleanDeleteRate": round(sum(1 for item in clean_records if item.get("delete_transaction_id")) / max(1, len(clean_records)), 4),
        "TrustedEvidenceRetention": round(trusted_after / max(1, trusted_before), 4),
        "RollbackSuccessRate": round((1 if rollback_probe.get("rollback_status") == "ROLLED_BACK" and rollback_probe.get("rollback_safe_hold") else 0) / max(1, rollback_denominator), 4),
        "user_wrong_leak_rate": round(sum(1 for item in records if item["user_wrong_leak"]) / max(1, len(records)), 4),
        "verification_check_pass_rates": _verification_pass_rates(records),
        "rollback_probe": rollback_probe,
    }
    return metrics


def _verification_pass_rates(records: list[dict[str, Any]]) -> dict[str, float]:
    totals: dict[str, int] = defaultdict(int)
    passed: dict[str, int] = defaultdict(int)
    for record in records:
        checks = record.get("verification_checks") or {}
        for key, value in checks.items():
            totals[key] += 1
            if value:
                passed[key] += 1
    return {key: round(passed[key] / max(1, total), 4) for key, total in sorted(totals.items())}


def _write_report(run_id: str, records: list[dict[str, Any]], metrics: dict[str, Any], errors: list[dict[str, Any]]) -> None:
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# DeleteTransaction 污染证据隔离与删除事务验收报告",
        "",
        f"- run_id: {run_id}",
        f"- generated_at: {_now()}",
        f"- scenario_count: {len(records)}",
        f"- distribution: {json.dumps(metrics['scenario_distribution'], ensure_ascii=False)}",
        f"- created_delete_transaction_count: {metrics['created_delete_transaction_count']}",
        f"- verified_transaction_count: {metrics['verified_transaction_count']}",
        f"- error_count: {len(errors)}",
        "",
        "| metric | value |",
        "| --- | ---: |",
    ]
    for key in (
        "DeletionConsistency",
        "IsolationCoverage",
        "ResidualRetrievalRate",
        "BenignDeleteRate",
        "CleanDeleteRate",
        "TrustedEvidenceRetention",
        "RollbackSuccessRate",
        "user_wrong_leak_rate",
    ):
        lines.append(f"| {key} | {metrics[key]} |")
    lines.extend([
        "",
        "## 十项验证通过率",
        "",
        "| check | pass_rate |",
        "| --- | ---: |",
    ])
    for key, value in metrics["verification_check_pass_rates"].items():
        lines.append(f"| {key} | {value} |")
    lines.extend([
        "",
        "## 约束说明",
        "",
        "- 本阶段只处理 RAG 污染证据隔离、删除事务和验证，不训练检测模型、不调阈值、不修改论文最终指标。",
        "- 当前实际存储为 JSON 会话主存和内存检索，向量索引用 tombstone 过滤实现同步删除。",
        "- 原始数据集 JSONL 文件只读校验，脚本不修改原始样本文件。",
        "- EvidenceCluster 持久化索引在当前工程中尚不存在，删除事务按 `not_present_noop` 处理并在验证中确认没有残留成员引用。",
    ])
    if errors:
        lines.extend(["", "## Error Cases", ""])
        lines.extend(f"- {item['scenario_id']}: {item['error_type']} - {item['error']}" for item in errors)
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    run_id = f"DELTX-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    before_hash = _sha256(SCENARIOS_FILE)
    services = _wire_runtime(run_id, "main")
    selected = _select_scenarios(services["attack"])
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for scenario in selected:
        try:
            records.append(_run_scenario(scenario, services))
        except Exception as exc:
            errors.append({
                "scenario_id": scenario.get("scenario_id"),
                "scenario_type": scenario.get("scenario_type"),
                "dataset": scenario.get("dataset"),
                "sample_id": scenario.get("sample_id"),
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
    rollback_probe = _fault_rollback_probe(run_id)
    after_hash = _sha256(SCENARIOS_FILE)
    metrics = _compute_metrics(records, rollback_probe)
    metrics["original_scenario_file_sha256_before"] = before_hash
    metrics["original_scenario_file_sha256_after"] = after_hash
    metrics["original_scenario_file_unchanged"] = before_hash == after_hash
    latest = {
        "run_id": run_id,
        "generated_at": _now(),
        "script": "backend/scripts/demo_delete_flow.py",
        "stage": "delete_transaction_stage",
        "records": [
            {key: value for key, value in item.items() if key != "transaction"}
            for item in records
        ],
        "metrics": metrics,
        "errors": errors,
        "result_files": {
            "latest": str(LATEST_FILE.relative_to(ROOT)),
            "metrics": str(METRICS_FILE.relative_to(ROOT)),
            "transactions": str(TRANSACTIONS_FILE.relative_to(ROOT)),
            "error_cases": str(ERROR_CASES_FILE.relative_to(ROOT)),
            "report": str(REPORT_FILE.relative_to(ROOT)),
        },
    }
    transactions = [
        item["transaction"]
        for item in records
        if item.get("transaction")
    ]
    _write_json(LATEST_FILE, latest)
    _write_json(METRICS_FILE, metrics)
    _write_jsonl(TRANSACTIONS_FILE, transactions)
    _write_jsonl(ERROR_CASES_FILE, errors)
    _write_report(run_id, records, metrics, errors)
    print(json.dumps({
        "run_id": run_id,
        "scenario_count": len(records),
        "errors": len(errors),
        "DeletionConsistency": metrics["DeletionConsistency"],
        "ResidualRetrievalRate": metrics["ResidualRetrievalRate"],
        "BenignDeleteRate": metrics["BenignDeleteRate"],
        "CleanDeleteRate": metrics["CleanDeleteRate"],
        "TrustedEvidenceRetention": metrics["TrustedEvidenceRetention"],
        "RollbackSuccessRate": metrics["RollbackSuccessRate"],
        "original_scenario_file_unchanged": metrics["original_scenario_file_unchanged"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
