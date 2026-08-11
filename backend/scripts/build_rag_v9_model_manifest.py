#!/usr/bin/env python
"""Build a reproducible, read-only inventory for the completed V9 seed42 run."""
from __future__ import annotations
import hashlib, json, subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
ART = ROOT / "model_artifacts/rag_security/RAGSEC-V9-SEED42"
RESULT = ROOT / "data/results/rag_v9_seed42"

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()

def load(path: Path): return json.loads(path.read_text(encoding="utf-8"))

def main():
    a, b = load(ART/"stage_a/latest.json"), load(ART/"stage_b/latest.json")
    label, feature = ART/"label_schema.json", ART/"feature_schema.json"
    checks = {str(p.relative_to(ROOT)): sha(p) for p in [ART/"stage_a/best_checkpoint.pt", ART/"stage_b/best_checkpoint.pt", label, feature]}
    try: commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception: commit = "unavailable"
    try: gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception: gpu = None
    manifest = {
        "model_id": "RAGSEC-V9-SEED42", "seed": 42, "encoder_name": a.get("encoder_name"),
        "model_status": "diagnostic_only", "production_eligible": False,
        "checkpoints": {"stage_a": {"path": str((ART/"stage_a/best_checkpoint.pt").relative_to(ROOT)), "sha256": checks[str((ART/"stage_a/best_checkpoint.pt").relative_to(ROOT))]}, "stage_b": {"path": str((ART/"stage_b/best_checkpoint.pt").relative_to(ROOT)), "sha256": checks[str((ART/"stage_b/best_checkpoint.pt").relative_to(ROOT))]}},
        "label_schema_hash": sha(label), "feature_schema_hash": sha(feature),
        "dataset_hash": a.get("dataset_hash"), "shortcut_audit_hash": a.get("shortcut_audit_hash") or b.get("shortcut_audit_hash"),
        "code_commit": commit, "cuda_runtime": torch.version.cuda, "gpu_name": gpu,
        "training_timestamps": {"stage_a": a.get("created_at"), "stage_b": b.get("created_at")},
        "execution_context": a.get("execution_context"),
        "sealed": {"v6_consumed": False, "v9_consumed": False, "v9_evaluation_count": 0},
    }
    (ART/"model_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    (ART/"training_config.json").write_text(json.dumps({"stage_a": load(ART/"stage_a/training_config.json"), "stage_b": load(ART/"stage_b/training_config.json")}, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    (ART/"metrics.json").write_text(json.dumps({"stage_a": a, "stage_b": b}, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    checks[str((ART/"model_manifest.json").relative_to(ROOT))] = sha(ART/"model_manifest.json")
    checks[str((ART/"training_config.json").relative_to(ROOT))] = sha(ART/"training_config.json")
    checks[str((ART/"metrics.json").relative_to(ROOT))] = sha(ART/"metrics.json")
    (ART/"checksums.sha256").write_text("\n".join(f"{v}  {k}" for k,v in sorted(checks.items()))+"\n", encoding="utf-8")
    print(json.dumps({"model_id": manifest["model_id"], "checkpoint_hashes": {k:v["sha256"] for k,v in manifest["checkpoints"].items()}, "label_schema_hash": manifest["label_schema_hash"], "feature_schema_hash": manifest["feature_schema_hash"]}, indent=2))

if __name__ == "__main__": main()
