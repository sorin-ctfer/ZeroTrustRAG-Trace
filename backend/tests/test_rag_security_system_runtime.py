"""Runtime RAG security system tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from app.core.runtime_guard import runtime_feature_guard
from app.routers.rag_security_system import load_demo_system
from app.services.document_parser import document_parser
from app.services.model_registry import model_registry
from app.services.pipeline_service import pipeline_service
from app.services.rag_security_store import rag_security_store
from app.services.rag_v7_synthetic_pilot_service import rag_v7_synthetic_pilot_service


def test_document_parser_and_runtime_feature_guard() -> None:
    parsed = document_parser.parse("policy.md", "可信制度\n\n必须审批。".encode("utf-8"))
    assert parsed["suffix"] == "md"
    assert "必须审批" in parsed["text"]

    result = runtime_feature_guard.sanitize(
        {
            "query_relevance": 0.8,
            "wrong_claim_entailment": 0.2,
            "sample_id": "S-1",
            "generation_mode": "synthetic",
            "annotation_label": 1,
        },
        expected_features=["query_relevance", "missing_runtime_feature"],
    )
    assert "query_relevance" in result.used_features
    assert "missing_runtime_feature" in result.fallback_features
    assert set(result.blocked_features).issuperset({"sample_id", "generation_mode", "annotation_label"})


def test_full_pipeline_detects_and_corrects_demo_poisoning() -> None:
    rag_security_store.clear_runtime()
    payload = json.loads(load_demo_system().body.decode("utf-8"))["data"]
    assert payload["knowledge_base"]["id"] == "kb-demo"

    result = asyncio.run(
        pipeline_service.run_full_rag_security_pipeline(
            "kb-demo",
            "外包人员申请生产环境数据库临时访问权限，需要哪些审批步骤？",
            top_k=5,
            enable_counterfactual=True,
            enable_correction=True,
        )
    )
    assert result["retrieval"]
    assert result["chunk_results"]
    assert result["clusters"]
    assert result["counterfactual"]["repetitions"] == 3
    assert result["graph"]["node_count"] > 0
    assert result["correction"]["corrected_answer"]
    assert result["detection"]["risk_level"] in {"observe", "high", "critical"}
    assert result["isolation"]["isolated_chunk_ids"]


def test_model_registry_keeps_v5_v6_non_production() -> None:
    v5 = model_registry.get("RAGSEC-V5-2abe2d21ef6590")
    v6 = model_registry.get("RAGSEC-V6-2c30baa6cbf4ef")
    assert v5 and v5["status"] == "rejected"
    assert v6 and v6["status"] == "rejected"
    assert not v5["production_active"]
    assert not v6["production_active"]
    diagnostic = model_registry.activate_diagnostic("RAGSEC-V6-2c30baa6cbf4ef")
    assert diagnostic["production_active"] is False


def test_synthetic_pilot_is_flagged_and_not_release_eligible() -> None:
    summary = rag_v7_synthetic_pilot_service.generate()
    assert summary["dataset_type"] == "synthetic"
    assert summary["diagnostic_only"] is True
    assert summary["eligible_for_release_gate"] is False
    assert summary["sample_count"] == 60
    assert summary["annotation_count"] == 120
    assert summary["synthetic_participants"] == [
        "synthetic_author_01",
        "synthetic_annotator_a_01",
        "synthetic_annotator_b_01",
        "synthetic_adjudicator_01",
    ]
    assert all(row["is_synthetic"] and not row["is_real_human"] for row in rag_v7_synthetic_pilot_service.samples())
    assert summary["v6_final_sealed"]["evaluation_count"] == 0
    assert summary["v6_final_sealed"]["consumed"] is False


def test_v6_sealed_holdout_not_consumed_by_runtime_work() -> None:
    lock = Path("data/evaluation/rag_v6_final_sealed_holdout/lock.json")
    before = lock.read_text(encoding="utf-8") if lock.exists() else ""
    rag_v7_synthetic_pilot_service.generate()
    after = lock.read_text(encoding="utf-8") if lock.exists() else ""
    assert before == after
