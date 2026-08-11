import json
import asyncio
from pathlib import Path

import pytest

from app.core.runtime_guard import runtime_feature_guard
from app.routers.rag_security_system import AnalyzeRequest, diagnose_v9
from app.services.rag_v9_registry import DEFAULT_MODEL_ID, RAGV9Registry, V9ArtifactError


def test_runtime_guard_blocks_identity_and_labels():
    result = runtime_feature_guard.sanitize({"sample_id": "x", "attack_mode": "x", "claim_support_rate": 0.5}, expected_features=["claim_support_rate", "missing_runtime"])
    assert "sample_id" in result.blocked_features
    assert "attack_mode" in result.blocked_features
    assert result.used_features["claim_support_rate"] == 0.5
    assert "missing_runtime" in result.missing_features


def test_v9_manifest_and_sealed_gate():
    manifest = RAGV9Registry().verify()
    assert manifest["model_id"] == DEFAULT_MODEL_ID
    assert manifest["model_status"] == "diagnostic_only"
    assert manifest["production_eligible"] is False
    assert manifest["sealed"]["v9_evaluation_count"] == 0
    assert manifest["sealed"]["v9_consumed"] is False


def test_v9_registry_supports_env_selected_model(monkeypatch):
    monkeypatch.setenv("RAG_V9_MODEL_ID", "RAGSEC-V9-SEED42")
    registry = RAGV9Registry()
    assert registry.model_id == "RAGSEC-V9-SEED42"
    assert registry.verify()["model_id"] == "RAGSEC-V9-SEED42"

    monkeypatch.setenv("RAG_V9_MODEL_ID", "RAGSEC-V9-UNAPPROVED")
    with pytest.raises(V9ArtifactError, match="unsupported_model_id"):
        RAGV9Registry()


def test_checkpoint_hash_mismatch_rejected(tmp_path: Path):
    source = RAGV9Registry()
    target = tmp_path / "artifact"
    import shutil
    shutil.copytree(source.root, target)
    manifest_path = target / "model_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        manifest["checkpoints"]["stage_a"]["sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest))
    else:
        latest_path = target / "stage_a" / "latest.json"
        latest = json.loads(latest_path.read_text())
        latest["checkpoint_hash"] = "0" * 64
        latest_path.write_text(json.dumps(latest))
    with pytest.raises(V9ArtifactError, match="checkpoint_hash_mismatch:stage_a"):
        RAGV9Registry(target).verify()


def test_v9_diagnostic_fallback_never_mutates_formal_result(monkeypatch):
    import app.routers.rag_security_system as router_module

    class FakePipeline:
        async def run_full_rag_security_pipeline(self, **kwargs):
            return {
                "claims": [{"text": "claim"}],
                "retrieval": [{"chunk_id": "C1", "text": "trusted evidence"}],
                "v9_runtime_features": {},
                "correction": {"corrected_answer": "stable answer"},
            }

    class BrokenV9:
        registry = type("Registry", (), {"model_id": "RAGSEC-V9-PUBLIC-AUX-SEED42"})()

        def diagnose(self, row):
            raise RuntimeError("cuda unavailable")

    monkeypatch.setattr(router_module, "pipeline_service", FakePipeline())
    monkeypatch.setattr(router_module, "v9_inference", BrokenV9())

    response = asyncio.run(diagnose_v9(AnalyzeRequest(knowledge_base_id="kb", question="q")))
    body = json.loads(response.body)
    assert body["success"] is True
    diagnostic = body["data"]["diagnostic"]
    assert diagnostic["fallback_used"] is True
    assert diagnostic["cpu_fallback"] is False
    assert diagnostic["production_decision_applied"] is False
    assert body["data"]["formal_result"]["correction"]["corrected_answer"] == "stable answer"
