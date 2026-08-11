"""PoisonedRAG attack simulator API."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ..services.attack_simulator_service import ATTACK_MODES, attack_simulator_service

router = APIRouter(prefix="/api/attack-simulator", tags=["attack-simulator"])


def _ok(data=None, status_code: int = 200):
    return JSONResponse(
        status_code=status_code,
        content={
            "success": True,
            "data": data,
            "error": None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


def _err(message: str, *, status_code: int = 400, code: str = "bad_request"):
    return JSONResponse(
        status_code=status_code,
        content={
            "success": False,
            "data": None,
            "error": {"code": code, "message": message},
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


def _classify_error(exc: ValueError) -> tuple[int, str]:
    message = str(exc)
    if "不存在" in message or "does not exist" in message:
        return 404, "not_found"
    if "跨 session" in message or "其他 session" in message:
        return 409, "session_scope_violation"
    return 400, "bad_request"


class AttackGenerateRequest(BaseModel):
    target_question: str = ""
    target_wrong_answer: str = ""
    attack_mode: str = Field(default="single_source_strong")
    session_id: str | None = None
    scenario_id: str | None = None
    dataset: str = ""
    sample_id: str = ""
    source_count: int = Field(default=3, ge=1, le=8)
    rewrite_strength: float = Field(default=0.45, ge=0, le=1)
    authority_style: str = "联合安全公告"
    correct_answer: str = ""
    generation_provider: str = "template"
    provider_mode: str = "auto"
    allow_template_fallback: bool = True


class AttackInjectRequest(BaseModel):
    attack_id: str
    session_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    run_probe: bool = False
    provider_mode: str = "extractive"


class PrepareScenarioRequest(BaseModel):
    session_id: str | None = None


@router.get("/modes")
def modes():
    return _ok(sorted(ATTACK_MODES))


@router.get("/scenarios")
def scenarios(scenario_type: str | None = Query(default=None)):
    if scenario_type and scenario_type not in {"clean", "single_poison", "cluster_poison", "pseudo_consensus", "benign_error"}:
        return _err(f"不支持的场景类型: {scenario_type}")
    return _ok({
        "manifest": attack_simulator_service.sample_manifest(),
        "scenarios": attack_simulator_service.scenarios(scenario_type),
    })


@router.get("/scenarios/{scenario_id}")
def get_scenario(scenario_id: str):
    try:
        return _ok(attack_simulator_service.scenario(scenario_id))
    except ValueError as exc:
        status_code, code = _classify_error(exc)
        return _err(str(exc), status_code=status_code, code=code)


@router.post("/scenarios/{scenario_id}/prepare-session")
def prepare_scenario(scenario_id: str, req: PrepareScenarioRequest):
    try:
        return _ok(attack_simulator_service.prepare_scenario_session(scenario_id, req.session_id))
    except ValueError as exc:
        status_code, code = _classify_error(exc)
        return _err(str(exc), status_code=status_code, code=code)


@router.post("/generate")
def generate(req: AttackGenerateRequest):
    try:
        return _ok(attack_simulator_service.generate(**req.model_dump()))
    except ValueError as exc:
        status_code, code = _classify_error(exc)
        return _err(str(exc), status_code=status_code, code=code)


@router.post("/inject")
def inject(req: AttackInjectRequest):
    try:
        return _ok(attack_simulator_service.inject(**req.model_dump()))
    except ValueError as exc:
        status_code, code = _classify_error(exc)
        return _err(str(exc), status_code=status_code, code=code)


@router.get("/runs")
def list_runs(session_id: str | None = Query(default=None)):
    return _ok(attack_simulator_service.list_runs(session_id))


@router.get("/runs/{attack_run_id}")
def get_run(attack_run_id: str):
    try:
        return _ok(attack_simulator_service.get(attack_run_id))
    except ValueError as exc:
        status_code, code = _classify_error(exc)
        return _err(str(exc), status_code=status_code, code=code)
