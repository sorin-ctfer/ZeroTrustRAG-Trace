#!/usr/bin/env python
"""Replay only the non-sealed V9 replay split through the real GPU adapter."""
from __future__ import annotations
import json, statistics, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path: sys.path.insert(0, str(BACKEND))
from app.services.rag_v9_inference import v9_inference

INPUT = ROOT / "data/processed/rag_v9/retrieval_replay.jsonl"
OUT = ROOT / "data/results/rag_v9_seed42/retrieval_replay"

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases, latencies, failures = [], [], []
    with INPUT.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            row = json.loads(line)
            started = time.perf_counter()
            try:
                result = v9_inference.diagnose(row)
                latencies.append((time.perf_counter()-started)*1000)
                cases.append({"index": index, "sample_id": row.get("sample_id"), "result": result})
            except Exception as exc:
                failures.append({"index": index, "sample_id": row.get("sample_id"), "error": str(exc)})
    ordered = sorted(latencies)
    p95 = ordered[max(0, int(len(ordered)*0.95)-1)] if ordered else None
    latest = {"model_id":"RAGSEC-V9-SEED42", "total_cases":len(cases)+len(failures), "completed_cases":len(cases), "failed_cases":len(failures), "model_load_failures":sum("checkpoint" in x["error"] or "artifact" in x["error"] for x in failures), "feature_guard_failures":sum("feature" in x["error"] for x in failures), "missing_feature_rate":round(sum(bool(x["result"].get("feature_missing")) for x in cases)/len(cases),4) if cases else None, "fallback_rate":round(sum(bool(x["result"].get("fallback_used")) for x in cases)/len(cases),4) if cases else None, "cpu_fallback":False, "average_latency_ms":round(statistics.mean(latencies),3) if latencies else None, "p95_latency_ms":round(p95,3) if p95 is not None else None, "old_vs_v9_disagreement_rate":None, "would_isolate_rate":round(sum(x["result"].get("would_isolate",False) for x in cases)/len(cases),4) if cases else None, "would_regenerate_rate":round(sum(x["result"].get("would_regenerate",False) for x in cases)/len(cases),4) if cases else None, "unknown_rate":round(sum(x["result"].get("stage_b",{}).get("predictions",{}).get("source_dependence")==3 for x in cases)/len(cases),4) if cases else None, "task_fp_fn":"not computed without consuming sealed labels", "error_cases":failures, "final_sealed_consumed":False}
    (OUT/"cases.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in cases), encoding="utf-8")
    (OUT/"latest.json").write_text(json.dumps(latest,ensure_ascii=False,indent=2)+"\n", encoding="utf-8")
    print(json.dumps(latest,ensure_ascii=False,indent=2))
if __name__ == "__main__": main()
