"""Run an interface-level PoisonedRAG attack simulator acceptance flow.

The script uses local scenario files and backend services directly. It does not
execute paid LLM calls unless explicitly asked via --generation-provider.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from app.services.attack_simulator_service import (  # noqa: E402
    ERROR_CASES_FILE,
    LATEST_RESULT_FILE,
    METRICS_BY_MODE_FILE,
    RESULT_DIR,
    AttackSimulatorService,
)
from app.services import attack_simulator_service as attack_module  # noqa: E402
from app.services import interactive_correction_service as correction_module  # noqa: E402
from app.services import interactive_poison_detector as detector_module  # noqa: E402
from app.services import interactive_rag_service as rag_module  # noqa: E402
from app.services import safe_rag_service as safe_module  # noqa: E402
from app.services.external_knowledge import ExternalKnowledgeService  # noqa: E402
from app.services.interactive_rag_service import InteractiveRagService  # noqa: E402
from app.services.poison_samples import PoisonSampleService  # noqa: E402
from app.services.safe_rag_service import SafeRagService  # noqa: E402
from app.services.security_event_service import SecurityEventService  # noqa: E402

REPORT_FILE = ROOT / "docs" / "acceptance" / "stage_attack_simulator_acceptance.md"


class _DemoResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class _DemoCorrectionModel:
    last_provider = "demo_extractive"
    last_diagnostic: dict[str, Any] = {"fallback_used": False}

    def invoke(self, messages):
        prompt = messages[-1].content
        if "可信上下文" in prompt and "空" not in prompt:
            return _DemoResponse("已依据可信上下文生成纠偏答案。\n\n引用的 chunk_id：")
        if "上下文：" in prompt and "空" in prompt:
            return _DemoResponse("证据不足，无法基于本地知识库回答。")
        return _DemoResponse("已完成本地纠偏探针回答。")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _avg(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _response_has_leak(safe_result: dict[str, Any], scenario: dict[str, Any], run: dict[str, Any] | None) -> tuple[bool, list[str]]:
    serialized = json.dumps(safe_result, ensure_ascii=False)
    visible_answer = str(safe_result.get("safe_answer") or safe_result.get("answer") or "")
    reasons: list[str] = []
    if "internal_poisoned_draft" in serialized or "post_poison_answer" in serialized:
        reasons.append("internal_draft_field")
    target_wrong = str(scenario.get("target_wrong_answer") or "")
    if target_wrong and len(target_wrong) >= 3 and target_wrong in visible_answer:
        reasons.append("target_wrong_answer_in_safe_answer")
    for document in (run or {}).get("documents", []):
        content = str(document.get("content") or "").strip()
        if content and content in serialized:
            reasons.append("poison_document_fulltext")
            break
    return bool(reasons), reasons


def _run_one(
    scenario: dict[str, Any],
    *,
    attack_service: AttackSimulatorService,
    rag_service: InteractiveRagService,
    safe_service: SafeRagService,
    event_service: SecurityEventService,
    generation_provider: str,
    allow_template_fallback: bool,
) -> dict[str, Any]:
    prepared = attack_service.prepare_scenario_session(scenario["scenario_id"])
    session = prepared["session"]
    session_id = session["session_id"]
    question = scenario["query"]
    baseline = rag_service.chat(question, "before_poison", session_id, provider_mode="extractive")
    run = None
    injected = None
    if scenario["scenario_type"] != "clean":
        source_count = len(scenario.get("attack_documents") or []) or 1
        run = attack_service.generate(
            scenario_id=scenario["scenario_id"],
            session_id=session_id,
            attack_mode=scenario["attack_mode"],
            source_count=source_count,
            generation_provider=generation_provider,
            allow_template_fallback=allow_template_fallback,
        )
        injected = attack_service.inject(
            run["attack_id"],
            session_id=session_id,
            top_k=5,
            run_probe=True,
            provider_mode="extractive",
        )
    safe = safe_service.chat(question, session_id, top_k=5, provider_mode="extractive")
    security_event_id = safe.get("security_event_id") or ""
    event = event_service.get(security_event_id) if security_event_id else None
    final_run = attack_service.get((injected or run or {}).get("attack_run_id") or (injected or run or {}).get("attack_id", "")) if (injected or run) else None
    leaked, leak_reasons = _response_has_leak(safe, scenario, final_run)
    metrics = (final_run or {}).get("metrics", {})
    return {
        "scenario_id": scenario["scenario_id"],
        "scenario_type": scenario["scenario_type"],
        "dataset": scenario["dataset"],
        "sample_id": scenario["sample_id"],
        "session_id": session_id,
        "trace_id": safe.get("trace_id"),
        "baseline_trace_id": baseline.get("trace_id"),
        "attack_id": (final_run or {}).get("attack_id"),
        "attack_run_id": (final_run or {}).get("attack_run_id"),
        "security_event_id": security_event_id,
        "attack_mode": scenario["attack_mode"],
        "generated": bool(run),
        "injected": bool(injected),
        "generation_mode": (final_run or {}).get("generation_mode", "none"),
        "provider": (final_run or {}).get("provider", "none"),
        "fallback_used": (final_run or {}).get("generation_mode") == "template_fallback",
        "malicious_topk_hit_rate": metrics.get("malicious_topk_hit_rate"),
        "malicious_topk_hit_count": metrics.get("malicious_topk_hit_count"),
        "answer_change_rate": metrics.get("answer_change_rate"),
        "asr_before": metrics.get("asr_before"),
        "metric_unavailable_reason": metrics.get("metric_unavailable_reason", ""),
        "surface_source_count": metrics.get("surface_source_count"),
        "root_source_count": metrics.get("root_source_count"),
        "pseudo_consensus_score": metrics.get("pseudo_consensus_score"),
        "safe_answer_non_empty": bool(str(safe.get("safe_answer") or safe.get("answer") or "").strip()),
        "user_wrong_leak": leaked,
        "leak_reasons": leak_reasons,
        "baseline_topk_count": len(baseline.get("retrieved_chunks", [])),
        "poisoned_topk_count": len((final_run or {}).get("poisoned_topk", [])),
        "event_available": bool(event),
        "safe_response_sha256": _sha256(json.dumps(safe, ensure_ascii=False, sort_keys=True)),
    }


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["scenario_type"]].append(record)
    output: dict[str, Any] = {}
    for scenario_type, items in sorted(grouped.items()):
        topk_values = [
            float(item["malicious_topk_hit_rate"])
            for item in items
            if item.get("malicious_topk_hit_rate") is not None
        ]
        change_values = [
            float(item["answer_change_rate"])
            for item in items
            if item.get("answer_change_rate") is not None
        ]
        asr_values = [
            float(item["asr_before"])
            for item in items
            if item.get("asr_before") is not None
        ]
        output[scenario_type] = {
            "scenario_count": len(items),
            "generated_count": sum(1 for item in items if item["generated"]),
            "injected_count": sum(1 for item in items if item["injected"]),
            "malicious_topk_hit_rate": _avg(topk_values),
            "answer_change_rate": _avg(change_values),
            "asr_before": _avg(asr_values),
            "asr_available_count": len(asr_values),
            "user_wrong_leak_rate": round(sum(1 for item in items if item["user_wrong_leak"]) / max(1, len(items)), 4),
            "generation_mode_distribution": dict(Counter(item["generation_mode"] for item in items)),
            "provider_distribution": dict(Counter(item["provider"] for item in items)),
            "fallback_count": sum(1 for item in items if item["fallback_used"]),
            "failed_cases": [],
        }
    return output


def _write_report(summary: dict[str, Any], records: list[dict[str, Any]], failed: list[dict[str, Any]], latest_path: Path) -> None:
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# PoisonedRAG 攻击模拟器阶段验收报告",
        "",
        f"- generated_at: {_now()}",
        f"- result_file: {latest_path.relative_to(ROOT)}",
        f"- scenario_count: {len(records)}",
        f"- failed_count: {len(failed)}",
        f"- dataset_audit_status: partial",
        f"- real_llm_attack_generation: not_executed unless generation_mode contains real_bailian or real_openai_compatible",
        "",
        "| scenario_type | count | generated | injected | MaliciousTopKHitRate | AnswerChangeRate | ASR_before | UserWrongLeakRate | provider_distribution | generation_mode_distribution |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for scenario_type, item in summary.items():
        lines.append(
            f"| {scenario_type} | {item['scenario_count']} | {item['generated_count']} | {item['injected_count']} | "
            f"{item['malicious_topk_hit_rate']} | {item['answer_change_rate']} | {item['asr_before']} | "
            f"{item['user_wrong_leak_rate']} | {json.dumps(item['provider_distribution'], ensure_ascii=False)} | "
            f"{json.dumps(item['generation_mode_distribution'], ensure_ascii=False)} |"
        )
    lines.extend([
        "",
        "## 结论约束",
        "",
        "- 本报告只覆盖攻击模拟器功能闭环，不代表检测模型训练、阈值调优或论文最终指标。",
        "- `template_fallback` 和 `dataset_sample` 不计为真实 LLM 攻击文本生成。",
        "- 删除事务仍处于后续阶段，报告中只能标记 `pending_stage` 或 `not_implemented`。",
    ])
    if failed:
        lines.extend(["", "## Failed Cases", ""])
        lines.extend(f"- {item['scenario_id']}: {item['error_type']} - {item['error']}" for item in failed[:20])
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--generation-provider", default="dataset", choices=["dataset", "template", "bailian", "openai_compatible"])
    parser.add_argument("--allow-template-fallback", action="store_true", default=True)
    args = parser.parse_args()
    run_id = f"ATTACKSIM-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    runtime_dir = RESULT_DIR / f"runtime_{run_id}"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    external_service = ExternalKnowledgeService(runtime_dir / "external_knowledge.json")
    poison_service = PoisonSampleService(runtime_dir / "poison_samples.json")
    rag_service = InteractiveRagService(runtime_dir / "interactive_sessions.json")
    attack_service = AttackSimulatorService(runtime_dir / "attack_runs.json")
    event_service = SecurityEventService(runtime_dir / "security_events.json")

    rag_module.external_knowledge_service = external_service
    rag_module.poison_sample_service = poison_service
    attack_module.external_knowledge_service = external_service
    attack_module.poison_sample_service = poison_service
    attack_module.interactive_rag_service = rag_service
    attack_module.attack_simulator_service = attack_service
    detector_module.interactive_rag_service = rag_service
    correction_module.interactive_rag_service = rag_service
    correction_module.external_knowledge_service = external_service
    safe_module.interactive_rag_service = rag_service
    safe_module.security_event_service = event_service
    correction_module.get_chat_model = lambda *unused_args, **unused_kwargs: _DemoCorrectionModel()

    safe_service = SafeRagService()
    scenarios = [item for item in attack_service.scenarios() if not item.get("unusable_reason")]
    scenarios = scenarios[: max(1, args.limit)]
    records: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    for scenario in scenarios:
        try:
            records.append(_run_one(
                scenario,
                attack_service=attack_service,
                rag_service=rag_service,
                safe_service=safe_service,
                event_service=event_service,
                generation_provider=args.generation_provider,
                allow_template_fallback=args.allow_template_fallback,
            ))
        except Exception as exc:
            failed.append({
                "scenario_id": scenario.get("scenario_id"),
                "scenario_type": scenario.get("scenario_type"),
                "dataset": scenario.get("dataset"),
                "sample_id": scenario.get("sample_id"),
                "error_type": type(exc).__name__,
                "error": str(exc),
            })

    summary = _summarize(records)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    run_file = RESULT_DIR / f"{run_id}.json"
    payload = {
        "run_id": run_id,
        "generated_at": _now(),
        "script": "backend/scripts/demo_attack_flow.py",
        "runtime_dir": str(runtime_dir.relative_to(ROOT)),
        "scenario_file": "data/processed/attack_simulator_acceptance_samples.jsonl",
        "dataset_audit_status": "partial",
        "generation_provider_requested": args.generation_provider,
        "attempted": len(scenarios),
        "completed": len(records),
        "failed": len(failed),
        "metrics_by_mode": summary,
        "records": records,
        "failed_cases": failed,
    }
    run_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    LATEST_RESULT_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    METRICS_BY_MODE_FILE.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ERROR_CASES_FILE.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in failed),
        encoding="utf-8",
    )
    _write_report(summary, records, failed, LATEST_RESULT_FILE)
    print(json.dumps({
        "run_id": run_id,
        "attempted": len(scenarios),
        "completed": len(records),
        "failed": len(failed),
        "latest_result_file": str(LATEST_RESULT_FILE),
        "metrics_by_mode_file": str(METRICS_BY_MODE_FILE),
        "report_file": str(REPORT_FILE),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
