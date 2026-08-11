"""Run sanitized smoke checks for configured LLM providers.

The script never persists prompts, headers, API keys, request bodies, or full
responses. Real provider calls are executed only when --require-real is set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.bailian_llm_service import (  # noqa: E402
    BailianConfigurationError,
    ProviderCallError,
    bailian_status,
    get_chat_model,
    normalize_provider,
)

RESULT_PATH = REPO_DIR / "data" / "results" / "llm_provider_shadow" / "provider_smoke_results.json"
LEGACY_RESULT_PATH = REPO_DIR / "docs" / "acceptance" / "provider_smoke_results.json"
PROMPT = "请只输出 OK"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _empty_summary(provider: str, status: str, reason: str) -> dict[str, Any]:
    configured = bailian_status(provider)
    return {
        "provider": provider,
        "status": status,
        "reason": reason,
        "diagnostic": configured,
        "attempted": 0,
        "real_success": 0,
        "failed": 0,
        "fallback_count": 0,
        "empty_response_count": 0,
        "timeout_count": 0,
        "average_latency_ms": None,
        "p50_latency_ms": None,
        "p95_latency_ms": None,
        "records": [],
    }


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * percentile)))
    return round(ordered[index], 2)


def run_smoke(provider: str, count: int, require_real: bool) -> dict[str, Any]:
    provider = normalize_provider(provider)
    if provider not in {"bailian", "openai_compatible"}:
        raise ValueError("provider must be bailian or openai_compatible")
    if not require_real:
        return _empty_summary(provider, "not_executed_require_real_flag", "--require-real was not set")

    status = bailian_status(provider)
    if not status.get("configured"):
        return _empty_summary(provider, "not_executed_missing_credentials", "provider credentials missing")

    records = []
    for _ in range(count):
        request_id = f"SMOKE-{uuid.uuid4().hex[:12]}"
        started = time.perf_counter()
        record: dict[str, Any] = {
            "provider": provider,
            "model": status.get("model"),
            "success": False,
            "real_provider_used": False,
            "fallback_used": False,
            "latency_ms": None,
            "status_code": None,
            "error_code": None,
            "response_non_empty": False,
            "response_length": 0,
            "response_sha256": "",
            "request_id": request_id,
        }
        try:
            model = get_chat_model(
                provider_mode=provider,
                allow_fallback=False,
                require_real_provider=True,
            )
            response = model.invoke([HumanMessage(content=PROMPT)])
            content = str(getattr(response, "content", ""))
            diagnostic = dict(getattr(model, "last_diagnostic", {}))
            latency_ms = diagnostic.get("latency_ms")
            if latency_ms is None:
                latency_ms = round((time.perf_counter() - started) * 1000, 2)
            non_empty = bool(content.strip())
            record.update({
                "success": non_empty and getattr(model, "last_provider", "") == provider,
                "real_provider_used": getattr(model, "last_provider", "") == provider,
                "fallback_used": bool(getattr(model, "fallback_used", False)),
                "latency_ms": latency_ms,
                "status_code": diagnostic.get("status_code"),
                "error_code": "empty_response" if not non_empty else diagnostic.get("error_code"),
                "response_non_empty": non_empty,
                "response_length": len(content),
                "response_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest() if non_empty else "",
            })
        except BailianConfigurationError:
            record["error_code"] = "provider_not_configured"
        except ProviderCallError as exc:
            record.update({
                "latency_ms": exc.latency_ms,
                "status_code": exc.status_code,
                "error_code": exc.error_code,
                "fallback_used": False,
            })
        records.append(record)

    latencies = [float(item["latency_ms"]) for item in records if item.get("latency_ms") is not None]
    fallback_count = sum(1 for item in records if item["fallback_used"])
    failed = sum(1 for item in records if not item["success"])
    empty_count = sum(1 for item in records if item["error_code"] == "empty_response")
    timeout_count = sum(1 for item in records if item["error_code"] == "timeout")
    real_success = sum(1 for item in records if item["success"] and item["real_provider_used"] and not item["fallback_used"])
    return {
        "provider": provider,
        "status": "real_success" if real_success == count and failed == 0 else "real_failed",
        "diagnostic": status,
        "attempted": count,
        "real_success": real_success,
        "failed": failed,
        "fallback_count": fallback_count,
        "empty_response_count": empty_count,
        "timeout_count": timeout_count,
        "average_latency_ms": round(statistics.fmean(latencies), 2) if latencies else None,
        "p50_latency_ms": _percentile(latencies, 0.5),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "records": records,
    }


def _write_payload(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_result(result: dict[str, Any]) -> None:
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "updated_at": _now(),
        "schema_version": "1.0",
        "providers": {},
    }
    if RESULT_PATH.exists():
        try:
            payload = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    payload["updated_at"] = _now()
    payload["schema_version"] = "1.0"
    payload.setdefault("providers", {})[result["provider"]] = result
    _write_payload(RESULT_PATH, payload)
    if LEGACY_RESULT_PATH != RESULT_PATH:
        _write_payload(LEGACY_RESULT_PATH, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sanitized real-provider smoke checks.")
    parser.add_argument("--provider", required=True, choices=["bailian", "openai_compatible", "openai-compatible", "openai"])
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--require-real", action="store_true")
    args = parser.parse_args()

    result = run_smoke(args.provider, max(1, min(args.count, 100)), args.require_real)
    write_result(result)
    print(json.dumps({
        "provider": result["provider"],
        "status": result["status"],
        "attempted": result["attempted"],
        "real_success": result["real_success"],
        "failed": result["failed"],
        "fallback_count": result["fallback_count"],
        "empty_response_count": result["empty_response_count"],
        "timeout_count": result["timeout_count"],
        "result_path": str(RESULT_PATH),
    }, ensure_ascii=False))
    if args.require_real and result["status"] != "real_success":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
