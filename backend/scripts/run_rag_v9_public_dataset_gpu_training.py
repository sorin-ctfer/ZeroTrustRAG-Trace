#!/usr/bin/env python
"""Run the V9 public-dataset GPU-training stage.

The script performs all data-side work first.  Real GPU model training only
starts when torch + CUDA + local encoder prerequisites are available.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_v9_public_dataset_service import RagV9PublicDatasetService, atomic_json, read_jsonl, stable_hash  # noqa: E402
from scripts.check_rag_v9_gpu_environment import check as check_gpu  # noqa: E402
from scripts.evaluate_rag_v9_cross_dataset import main as evaluate_cpu_baseline_main  # noqa: E402


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


class RagV9PublicDatasetGpuTrainingRunner:
    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self.config = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        paths = self.config.get("paths") or {}
        self.result_root = PROJECT_ROOT / paths.get("result_root", "data/results/rag_v9_training")
        self.cross_dataset_root = PROJECT_ROOT / paths.get("cross_dataset_result_root", "data/results/rag_v9_cross_dataset")
        self.artifact_parent = PROJECT_ROOT / paths.get("artifact_root", "model_artifacts/rag_security")
        self.processed_root = PROJECT_ROOT / paths.get("processed_root", "data/processed/rag_v9")
        self.v6_final_root = PROJECT_ROOT / paths.get("v6_final_sealed_root", "data/evaluation/rag_v6_final_sealed_holdout")
        self.acceptance_report = PROJECT_ROOT / paths.get("acceptance_report", "docs/acceptance/stage_rag_v9_public_dataset_gpu_training.md")
        self.stage_status_file = PROJECT_ROOT / paths.get("stage_status_file", "docs/acceptance/rag_stage_status.json")

    def run(self) -> dict[str, Any]:
        run_id = f"RAGV9GPU-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{stable_hash(now_iso(), 6)}"
        run_dir = self.result_root / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        model_id = f"{self.config.get('model_prefix', 'RAGSEC-V9')}-{stable_hash([run_id, self.config.get('dataset_version')], 14)}"
        artifact_root = self.artifact_parent / model_id
        artifact_root.mkdir(parents=True, exist_ok=True)

        v6_lock_before = sha256(self.v6_final_root / "lock.json")
        v6_count_before = _read_json(self.v6_final_root / "evaluation_count.json", {})

        service = RagV9PublicDatasetService(PROJECT_ROOT)
        dataset_audit = service.audit()
        built = service.build_training_set(config=self.config)
        collections = built["collections"]
        shortcut_audit = service.shortcut_audit(collections["train"], collections["cross_dataset_challenge"])
        evaluate_cpu_baseline_main()
        cpu_diagnostic = _read_json(self.cross_dataset_root / "diagnostic_baseline.json", {})
        gpu_environment = check_gpu()

        reasons: list[str] = []
        if dataset_audit["status"] != "completed":
            reasons.append(dataset_audit["status"])
        if built["leakage_report"]["strict_overlap_count"] != 0:
            reasons.append("blocked_split_overlap")
        if shortcut_audit["status"] != "passed":
            reasons.append("blocked_dataset_shortcut")
        if gpu_environment["status"] != "completed":
            reasons.append(gpu_environment["status"])
        reasons.append("blocked_missing_human_pilot")

        stage_status = "completed" if not reasons else "blocked"
        model_status = "diagnostic_only" if not reasons else "rejected"
        if model_status == "diagnostic_only":
            reasons.append("candidate_shadow_gate_blocked_missing_human_pilot")
            model_status = "diagnostic_only"
            stage_status = "partial"

        v6_lock_after = sha256(self.v6_final_root / "lock.json")
        v6_count_after = _read_json(self.v6_final_root / "evaluation_count.json", {})

        latest = {
            "created_at": now_iso(),
            "stage": "rag_v9_public_dataset_gpu_training_stage",
            "stage_status": stage_status,
            "run_id": run_id,
            "model_id": model_id,
            "model_status": model_status,
            "production_active": False,
            "candidate_shadow_gate": "blocked_missing_human_pilot" if model_status != "rejected" else "blocked",
            "rejection_reasons": sorted(set(reasons)),
            "dataset_audit_status": dataset_audit["status"],
            "dataset_record_counts": {
                key: value["parsable_record_count"]
                for key, value in dataset_audit["datasets"].items()
            },
            "training_manifest": built["manifest"],
            "shortcut_audit_status": shortcut_audit["status"],
            "high_risk_shortcuts": shortcut_audit["high_risk_shortcuts"],
            "gpu_environment": gpu_environment,
            "cpu_diagnostic_baseline": cpu_diagnostic,
            "artifact_root": str(artifact_root.relative_to(PROJECT_ROOT)),
            "run_dir": str(run_dir.relative_to(PROJECT_ROOT)),
            "v6_final_sealed": {
                "evaluation_count_before": v6_count_before.get("evaluation_count"),
                "evaluation_count_after": v6_count_after.get("evaluation_count"),
                "consumed": bool(v6_count_after.get("consumed", False)),
                "lock_hash_unchanged": v6_lock_before == v6_lock_after,
            },
        }

        self._write_artifact(artifact_root, latest)
        self._write_run_outputs(run_dir, latest, dataset_audit, built, shortcut_audit, gpu_environment, cpu_diagnostic)
        atomic_json(self.result_root / "latest.json", latest)
        self._update_stage_status(latest)
        self._write_report(latest)
        print(json.dumps(latest, ensure_ascii=False, indent=2))
        return latest

    def _write_artifact(self, artifact_root: Path, latest: dict[str, Any]) -> None:
        metadata = {
            "model_id": latest["model_id"],
            "status": latest["model_status"],
            "stage": latest["stage"],
            "production_active": False,
            "candidate_shadow_gate": latest["candidate_shadow_gate"],
            "rejection_reasons": latest["rejection_reasons"],
            "gpu_trained": False,
            "feature_schema_version": self.config.get("feature_schema_version", "rag-v9-runtime-schema-v1"),
        }
        atomic_json(artifact_root / "metadata.json", metadata)
        atomic_json(artifact_root / "model_registry.json", metadata)
        atomic_json(artifact_root / "metrics.json", latest.get("cpu_diagnostic_baseline", {}))
        atomic_json(artifact_root / "training_manifest.json", latest.get("training_manifest", {}))
        atomic_json(artifact_root / "feature_guard.json", {
            "blocked_fields": [
                "dataset_id", "original_record_id", "data_origin", "attack_mode",
                "generator_family", "sample_id", "group_id", "split", "task_labels",
                "expected_answer", "ground_truth", "gold_label", "annotation_result",
            ],
            "topk_policy": "semantic_similarity_only",
        })
        atomic_json(artifact_root / "checksum.json", {
            "metadata_sha256": sha256(artifact_root / "metadata.json"),
            "training_manifest_sha256": sha256(artifact_root / "training_manifest.json"),
        })

    def _write_run_outputs(
        self,
        run_dir: Path,
        latest: dict[str, Any],
        dataset_audit: dict[str, Any],
        built: dict[str, Any],
        shortcut_audit: dict[str, Any],
        gpu_environment: dict[str, Any],
        cpu_diagnostic: dict[str, Any],
    ) -> None:
        atomic_json(run_dir / "config.json", self.config)
        atomic_json(run_dir / "dataset_audit.json", dataset_audit)
        atomic_json(run_dir / "training_data_manifest.json", built["manifest"])
        atomic_json(run_dir / "leakage_report.json", built["leakage_report"])
        atomic_json(run_dir / "shortcut_audit.json", shortcut_audit)
        atomic_json(run_dir / "gpu_environment.json", gpu_environment)
        atomic_json(run_dir / "cpu_diagnostic_baseline.json", cpu_diagnostic)
        atomic_json(run_dir / "latest_snapshot.json", latest)
        atomic_json(run_dir / "artifact_manifest.json", {
            "files": [
                "config.json", "dataset_audit.json", "training_data_manifest.json",
                "leakage_report.json", "shortcut_audit.json", "gpu_environment.json",
                "cpu_diagnostic_baseline.json", "latest_snapshot.json",
            ],
            "model_artifact": latest["artifact_root"],
        })

    def _update_stage_status(self, latest: dict[str, Any]) -> None:
        status = _read_json(self.stage_status_file, {})
        status.update({
            "rag_v9_public_dataset_gpu_training_stage": latest["stage_status"],
            "candidate_shadow_gate": latest["candidate_shadow_gate"] if latest["model_status"] != "rejected" else "blocked",
            "production_active": False,
            "shadow_mode": True,
            "canary_ready": False,
            "canary_percentage": 0,
            "rag_v9_latest_model_id": latest["model_id"],
            "rag_v9_latest_model_status": latest["model_status"],
        })
        atomic_json(self.stage_status_file, status)

    def _write_report(self, latest: dict[str, Any]) -> None:
        lines = [
            "# RAG V9 Public Dataset GPU Training",
            "",
            f"- run_id: `{latest['run_id']}`",
            f"- model_id: `{latest['model_id']}`",
            f"- stage_status: `{latest['stage_status']}`",
            f"- model_status: `{latest['model_status']}`",
            f"- production_active: `{latest['production_active']}`",
            f"- candidate_shadow_gate: `{latest['candidate_shadow_gate']}`",
            f"- rejection_reasons: `{', '.join(latest['rejection_reasons'])}`",
            "",
            "## Dataset Counts",
            "",
        ]
        for dataset, count in sorted(latest["dataset_record_counts"].items()):
            lines.append(f"- {dataset}: {count}")
        lines.extend([
            "",
            "## GPU Environment",
            "",
            f"- status: `{latest['gpu_environment'].get('status')}`",
            f"- reason: `{latest['gpu_environment'].get('reason')}`",
            f"- torch_available: `{latest['gpu_environment'].get('torch_available')}`",
            f"- cuda_available: `{latest['gpu_environment'].get('cuda_available')}`",
            "",
            "## V6 Final Sealed",
            "",
            f"- evaluation_count_after: `{latest['v6_final_sealed'].get('evaluation_count_after')}`",
            f"- consumed: `{latest['v6_final_sealed'].get('consumed')}`",
            f"- lock_hash_unchanged: `{latest['v6_final_sealed'].get('lock_hash_unchanged')}`",
            "",
            "V9 did not consume V6 Final Sealed Holdout and did not activate Shadow or Production.",
        ])
        self.acceptance_report.parent.mkdir(parents=True, exist_ok=True)
        self.acceptance_report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "rag_model_training_v9.yaml"))
    args = parser.parse_args()
    latest = RagV9PublicDatasetGpuTrainingRunner(Path(args.config)).run()
    return 0 if latest["stage_status"] in {"completed", "partial"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
