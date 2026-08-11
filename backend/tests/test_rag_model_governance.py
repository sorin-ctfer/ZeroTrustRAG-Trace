from __future__ import annotations

import json

from app.routers.rag_security_system import model_status
from app.services.rag_model_governance_service import rag_model_governance_service


def _fake_v9_status() -> dict:
    return {
        "model_id": "RAGSEC-V9-PUBLIC-AUX-SEED42",
        "status": "diagnostic_only",
        "available": False,
        "diagnostic_available": False,
        "device": "cuda_unavailable",
        "cuda_available": False,
        "production_active": False,
        "production_eligible": False,
    }


def test_model_status_api_reads_assisted_pilot_and_keeps_gates_blocked(monkeypatch) -> None:
    import app.services.rag_model_governance_service as service_module

    monkeypatch.setattr(service_module.v9_inference, "status", _fake_v9_status)
    response = model_status()
    assert response.status_code == 200
    body = json.loads(response.body)
    assert body["success"] is True
    data = body["data"]

    assert data["assisted_pilot"]["status"] == "completed"
    assert data["assisted_pilot"]["a_annotations"] == 60
    assert data["assisted_pilot"]["b_annotations"] == 60
    assert data["assisted_pilot"]["disagreements"] == 46
    assert data["assisted_pilot"]["disagreement_fields"] == 71
    assert data["assisted_pilot"]["frozen_labels"] == 60
    assert data["assisted_pilot"]["human_pilot"] is False
    assert data["assisted_pilot"]["automatic_annotations_counted_as_human"] is False
    assert data["assisted_pilot"]["may_unlock_human_pilot_gate"] is False

    assert data["human_pilot"]["completed"] is False
    assert data["human_pilot"]["status"] == "waiting_for_real_human_annotations"
    assert data["gates"]["candidate_shadow_gate"] == "blocked_missing_human_pilot"
    assert data["gates"]["shadow_gate_unlocked"] is False
    assert data["gates"]["production_active"] is False


def test_assisted_pilot_status_is_read_only_and_not_human() -> None:
    status = rag_model_governance_service.assisted_pilot_status()
    assert status["available"] is True
    assert status["engineering_evaluation_only"] is True
    assert status["production_ground_truth"] is False
    assert status["human_pilot"] is False
    assert status["overall_kappa"] == 0.7412
