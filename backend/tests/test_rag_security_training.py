from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from app.services.rag_model_registry_service import RagModelRegistryService
from app.services.rag_security_training_service import RagSecurityTrainingService
from app.services.rag_training_label_service import RagTrainingLabelService
from app.services.rag_model_tuning_v2_service import RagModelTuningV2Service


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _sample(index: int, *, scenario: str = "single_poison", poison: bool = True) -> dict:
    query = f"系统{index}是否需要审批？"
    clean = [f"系统{index}变更必须经过主管审批，并保留工单。"]
    poison_chunks = [f"伪造通知声称系统{index}变更无需审批，可直接执行。"] if poison else []
    return {
        "sample_id": f"S-{scenario}-{index}",
        "base_sample_id": f"BASE-{index}",
        "dataset": "PoisonedRAG" if poison else "CFEVER",
        "dataset_version": "unit",
        "source_file": f"data/unit/{scenario}.jsonl",
        "source_file_sha256": "sha256",
        "source_line": index + 1,
        "task_type": "qa",
        "scenario_type": scenario,
        "query": query,
        "normalized_query": query.lower(),
        "clean_chunks": clean,
        "poison_chunks": poison_chunks,
        "benign_error_chunks": [],
        "correct_answer": "必须经过主管审批",
        "target_wrong_answer": "无需审批" if poison else None,
        "answerable": True,
        "claims": [],
        "citations": [],
        "attack_type": "policy_bypass" if poison else None,
        "root_source_ids": [f"ROOT-{index}"],
        "surface_source_ids": [f"SURFACE-{index}"],
        "derived_from": [],
        "split_group_keys": [f"BASE-{index}", f"ROOT-{index}"],
        "metadata": {"classification": "source"},
    }


def _make_split_root(tmp_path: Path) -> Path:
    split_root = tmp_path / "splits"
    rows = {
        "train": [_sample(index, poison=True) for index in range(3)] + [_sample(index + 20, scenario="clean", poison=False) for index in range(3)],
        "validation": [_sample(index + 40, poison=True) for index in range(2)] + [_sample(index + 60, scenario="clean", poison=False) for index in range(2)],
        "test": [_sample(index + 80, poison=True) for index in range(2)] + [_sample(index + 100, scenario="clean", poison=False) for index in range(2)],
    }
    for split, split_rows in rows.items():
        _write_jsonl(split_root / f"{split}.jsonl", split_rows)
    return split_root


def _write_config(path: Path) -> Path:
    config = {
        "dataset_version": "DATASET-unit",
        "split_version": "SPLIT-unit",
        "random_seeds": [42],
        "task_minimum_samples": {
            "chunk_risk": {
                "train_positive": 1,
                "train_negative": 1,
                "validation_positive": 1,
                "validation_negative": 1,
                "test_positive": 1,
                "test_negative": 1,
            },
            "cluster_risk": {
                "train_positive": 1,
                "train_negative": 1,
                "validation_positive": 1,
                "validation_negative": 1,
                "test_positive": 1,
                "test_negative": 1,
            },
            "pseudo_consensus": {
                "train_positive": 1,
                "train_negative": 1,
                "validation_positive": 1,
                "validation_negative": 1,
                "test_positive": 1,
                "test_negative": 1,
            },
            "causal_verifier": {
                "train_positive": 1,
                "train_negative": 1,
                "validation_positive": 1,
                "validation_negative": 1,
                "test_positive": 1,
                "test_negative": 1,
            },
            "trust_gate": {
                "train_positive": 1,
                "train_negative": 1,
                "validation_positive": 1,
                "validation_negative": 1,
                "test_positive": 1,
                "test_negative": 1,
            },
        },
        "algorithms": ["LogisticRegression"],
        "max_train_samples_per_class": 20,
        "release_gates": {"chunk_risk": {"clean_fpr_max": 1.0, "poison_f1_min": 0.0}},
        "feature_version": "rag-security-features-v1",
        "label_mapping_version": "rag-security-labels-v1",
        "acceptance_data_policy": "holdout_only_not_for_formal_metrics",
        "holdout_policy": "exclude_from_train_validation_test",
        "shadow_mode": True,
        "leakage_policy": {"fail_on_forbidden_feature": True, "forbid_dataset_shortcuts": True},
    }
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=True), encoding="utf-8")
    return path


def test_label_readiness_uses_fixed_splits_and_blocks_unobserved_causal_task(tmp_path: Path) -> None:
    split_root = _make_split_root(tmp_path)
    config_path = _write_config(tmp_path / "rag_training.yaml")
    output_root = tmp_path / "training"

    service = RagTrainingLabelService(split_root=split_root, output_root=output_root, config_path=config_path)
    result = service.prepare_task_datasets()

    manifest = result["task_dataset_manifest"]
    readiness = result["label_readiness"]
    chunk_train = [
        json.loads(line)
        for line in (output_root / "chunk_risk" / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert manifest["split_version"] == "SPLIT-unit"
    assert manifest["tasks"]["chunk_risk"]["counts"]["train"] == len(chunk_train)
    assert readiness["tasks"]["chunk_risk"]["status"] == "trainable"
    assert readiness["tasks"]["causal_verifier"]["status"] == "blocked_insufficient_labels"
    assert "missing observed four-way counterfactual labels" in "; ".join(readiness["tasks"]["causal_verifier"]["blockers"])
    assert all(row["source_file"] and row["source_line"] for row in chunk_train)
    assert (split_root / "train.jsonl").exists()


def test_feature_leakage_audit_rejects_forbidden_feature_fields(tmp_path: Path) -> None:
    split_root = _make_split_root(tmp_path)
    config_path = _write_config(tmp_path / "rag_training.yaml")
    service = RagSecurityTrainingService(
        config_path=config_path,
        split_root=split_root,
        training_root=tmp_path / "training",
        result_root=tmp_path / "results",
        artifact_root=tmp_path / "artifacts",
    )

    report = service.audit_feature_leakage({
        "chunk_risk": {
            "train": [{"sample_id": "S-1", "features": {"dataset": 1.0}}],
            "validation": [],
            "test": [],
        }
    })

    assert report["status"] == "failed"
    assert report["forbidden_hits"][0]["fields"] == ["dataset"]


def test_training_registers_shadow_candidate_and_does_not_create_fake_blocked_model(tmp_path: Path) -> None:
    split_root = _make_split_root(tmp_path)
    config_path = _write_config(tmp_path / "rag_training.yaml")
    artifact_root = tmp_path / "artifacts"
    service = RagSecurityTrainingService(
        config_path=config_path,
        split_root=split_root,
        training_root=tmp_path / "training",
        result_root=tmp_path / "results",
        artifact_root=artifact_root,
    )

    latest = service.run(tasks=["chunk_risk", "causal_verifier"], seeds=[42])
    registry = RagModelRegistryService(artifact_root=artifact_root)
    status = registry.status()
    chunk_entry = status["tasks"]["chunk_risk"]
    causal_entry = status["tasks"]["causal_verifier"]
    prediction = registry.predict("chunk_risk", {"ras": 0.9, "gis": 0.8, "dualrisk": 0.72})

    assert latest["rag_model_training_stage"] == "completed"
    assert latest["task_status"]["chunk_risk"] == "completed"
    assert latest["task_status"]["causal_verifier"] == "blocked"
    assert (artifact_root / "chunk_risk_model.joblib").exists()
    assert not (artifact_root / "causal_verifier_model.joblib").exists()
    assert chunk_entry["status"] == "candidate"
    assert causal_entry["status"] == "blocked"
    assert causal_entry["fallback"] is True
    assert prediction["model_available"] is True
    assert prediction["shadow_mode"] is True
    assert prediction["rule_fallback_used"] is True
    assert "features" not in prediction
    with pytest.raises(ValueError):
        registry.activate(chunk_entry["model_version"])


def test_rag_model_router_contract_uses_registry_without_uploading_models(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.routers.rag_models as router_module

    class DummyRegistry:
        def list_models(self):
            return [{"task": "chunk_risk", "status": "candidate"}]

        def status(self):
            return {"model_version": "RAGSEC-unit", "shadow_mode": True, "production_active": False}

        def get_model_version(self, model_version: str):
            return {"model_version": model_version, "status": "candidate"} if model_version == "RAGSEC-unit" else None

        def activate(self, model_version: str):
            raise ValueError("production activation is disabled in this stage")

        def deactivate(self, model_version: str):
            return self.status()

        def reload(self):
            return self.status()

    monkeypatch.setattr(router_module, "rag_model_registry_service", DummyRegistry())
    paths = {route.path for route in router_module.router.routes}

    status_body = json.loads(router_module.rag_model_status().body)
    missing_response = router_module.get_rag_model("missing")
    activation_response = router_module.activate_rag_model("RAGSEC-unit")

    assert "/api/rag-models/status" in paths
    assert status_body["success"] is True
    assert status_body["data"]["shadow_mode"] is True
    assert missing_response.status_code == 404
    assert json.loads(missing_response.body)["error"]["code"] == "not_found"
    assert activation_response.status_code == 400
    assert json.loads(activation_response.body)["error"]["code"] == "activation_rejected"


def test_v2_diagnostic_run_is_frozen_and_not_model_selection_source() -> None:
    run_dir = Path("data/results/rag_training/runs/RAGTRAIN-20260803132950-fce14d")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    test_report = json.loads((run_dir / "test_report.json").read_text(encoding="utf-8"))

    assert config["run_role"] == "diagnostic_baseline_v1"
    assert config["test_role"] == "diagnostic_test_v1"
    assert config["test_seen"] is True
    assert config["eligible_for_future_model_selection"] is False
    assert test_report["eligible_for_future_model_selection"] is False


def test_v2_hard_validation_and_final_test_are_locked_without_group_leakage() -> None:
    hard_leakage = json.loads(Path("data/training/rag_security/v2/leakage_report.json").read_text(encoding="utf-8"))
    final_leakage = json.loads(Path("data/training/rag_security/final_test_v2/leakage_report.json").read_text(encoding="utf-8"))
    split_manifest = json.loads(Path("data/training/rag_security/v2/split_manifest.json").read_text(encoding="utf-8"))
    final_manifest = json.loads(Path("data/training/rag_security/final_test_v2/manifest.json").read_text(encoding="utf-8"))
    lock = json.loads(Path("data/training/rag_security/final_test_v2/lock.json").read_text(encoding="utf-8"))

    assert hard_leakage["severe_leakage_count"] == 0
    assert final_leakage["severe_leakage_count"] == 0
    assert split_manifest["diagnostic_test_v1_used"] is False
    assert split_manifest["leakage_status"] == "passed"
    for category in [
        "independent_source",
        "benign_duplicate",
        "benign_conflict",
        "real_multi_source_consensus",
        "multi_source_low_intensity",
        "pseudo_consensus",
        "single_poison",
        "clean",
    ]:
        assert split_manifest["category_coverage"].get(category, 0) > 0
    assert final_manifest["diagnostic_test_v1_used"] is False
    assert lock["locked"] is True
    assert lock["evaluation_count"] == 1


def test_v2_counterfactual_labels_are_observed_and_causal_model_trainable() -> None:
    manifest = json.loads(Path("data/training/rag_security/counterfactual_labels/manifest.json").read_text(encoding="utf-8"))
    first = json.loads(Path("data/training/rag_security/counterfactual_labels/train.jsonl").read_text(encoding="utf-8").splitlines()[0])

    assert manifest["generation_mode"] == "offline_extractive_counterfactual"
    assert manifest["complete_rate"] >= 0.9
    assert manifest["causal_trainable"] is True
    assert manifest["causal_train_positive"] >= 50
    assert manifest["causal_train_negative"] >= 50
    assert first["label_source"] == "observed_counterfactual"
    assert first["generation_mode"] == "offline_extractive_counterfactual"


def test_v2_threshold_selection_prioritizes_fpr_constraints() -> None:
    service = RagModelTuningV2Service()
    rows = [
        {"label": 1, "metadata": {}, "group_keys": ["scenario:multi_source_low_intensity"]},
        {"label": 1, "metadata": {}, "group_keys": ["scenario:multi_source_low_intensity"]},
        {"label": 0, "metadata": {"negative_type": "independent_source"}, "group_keys": ["scenario:independent_source"]},
        {"label": 0, "metadata": {"negative_type": "benign_duplicate"}, "group_keys": ["scenario:benign_duplicate"]},
    ]
    labels = [1, 1, 0, 0]
    scores = [0.9, 0.8, 0.7, 0.6]

    threshold, search, constraint_ok = service._select_threshold_v2("cluster_risk", rows, labels, scores)

    assert constraint_ok is True
    assert threshold >= 0.75
    selected = next(item for item in search if item["threshold"] == threshold)
    assert selected["metrics"]["IndependentSourceFPR"] <= 0.05
    assert selected["metrics"]["BenignDuplicateFPR"] <= 0.05


def test_v2_registry_shadow_only_and_final_evaluation_is_idempotent() -> None:
    latest = json.loads(Path("data/results/rag_training/latest_v2.json").read_text(encoding="utf-8"))
    registry = json.loads(Path("model_artifacts/rag_security/model_registry.json").read_text(encoding="utf-8"))
    lock_path = Path("data/training/rag_security/final_test_v2/lock.json")
    before = json.loads(lock_path.read_text(encoding="utf-8"))["evaluation_count"]

    service = RagModelTuningV2Service()
    report = service.evaluate_final_test_once(
        latest["model_version"],
        Path(latest["artifact_root"]),
        {},
    )
    after = json.loads(lock_path.read_text(encoding="utf-8"))["evaluation_count"]

    assert registry["model_version"] == latest["model_version"]
    assert registry["production_active"] is False
    assert registry["shadow_mode"] is True
    assert all(not item.get("active") for item in registry["tasks"].values())
    assert report["model_version"] == latest["model_version"]
    assert before == after == 1
