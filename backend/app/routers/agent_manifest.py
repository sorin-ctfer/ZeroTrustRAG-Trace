"""Agent-facing service manifest for external multi-agent orchestration."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter(prefix="/api/agent", tags=["agent-manifest"])


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def agent_manifest() -> dict:
    return {
        "service_id": "zyjd-zero-trust-rag-lab",
        "service_name": "智源净域 Zero Trust RAG Lab",
        "version": "1.0.0-mvp",
        "protocol": "http_json",
        "response_envelope": {
            "success": "boolean",
            "data": "object | array | null",
            "error": "string | object | null",
            "timestamp": "ISO-8601",
        },
        "default_ports": {
            "backend": 9001,
            "frontend": 5173,
        },
        "entrypoints": {
            "health": "/api/health",
            "openapi": "/openapi.json",
            "swagger": "/docs",
            "agent_manifest": "/api/agent/manifest",
        },
        "agent_roles": [
            {
                "role": "planner",
                "description": "创建 session、选择场景、编排攻击注入和安全检测闭环。",
                "primary_endpoints": [
                    "POST /api/interactive/session/create",
                    "GET /api/attack-simulator/scenarios",
                    "POST /api/attack-simulator/scenarios/{scenario_id}/prepare-session",
                ],
            },
            {
                "role": "retriever",
                "description": "执行可信基线检索、投毒后 Top-K 检索和证据读取。",
                "primary_endpoints": [
                    "POST /api/interactive/rag/answerability",
                    "POST /api/interactive/rag/chat",
                    "GET /api/interactive/session/{session_id}",
                ],
            },
            {
                "role": "attacker-simulator",
                "description": "生成本地防御演示用攻击文档，并仅注入当前 session。",
                "primary_endpoints": [
                    "POST /api/attack-simulator/generate",
                    "POST /api/attack-simulator/inject",
                    "GET /api/attack-simulator/runs",
                ],
            },
            {
                "role": "detector",
                "description": "执行输出前安全检测、风险证据识别和可信纠偏。",
                "primary_endpoints": [
                    "POST /api/rag-safe/chat",
                    "POST /api/interactive/rag/chat-detect",
                    "POST /api/interactive/session/{session_id}/reset-downstream",
                ],
            },
            {
                "role": "auditor",
                "description": "读取安全事件、证据簇、删除验证和审计报告。",
                "primary_endpoints": [
                    "GET /api/security-events",
                    "GET /api/security-events/{security_event_id}",
                    "POST /api/delete-transactions",
                    "GET /api/evidence-clusters",
                ],
            },
            {
                "role": "model-governance",
                "description": "读取模型状态、数据集审计和评测结果。",
                "primary_endpoints": [
                    "GET /api/rag-security/model-status",
                    "GET /api/datasets/local/manifest",
                    "GET /api/evaluation/results",
                ],
            },
        ],
        "recommended_flows": [
            {
                "name": "attack_detection_correction_loop",
                "steps": [
                    "POST /api/interactive/session/create",
                    "GET /api/attack-simulator/scenarios",
                    "POST /api/attack-simulator/scenarios/{scenario_id}/prepare-session",
                    "POST /api/interactive/rag/answerability",
                    "POST /api/interactive/rag/chat stage=before_poison",
                    "POST /api/attack-simulator/generate",
                    "POST /api/attack-simulator/inject",
                    "POST /api/interactive/session/{session_id}/reset-downstream clear_quarantine=true",
                    "POST /api/interactive/rag/chat stage=after_poison",
                    "POST /api/rag-safe/chat",
                    "GET /api/security-events/{security_event_id}",
                ],
            }
        ],
        "security_notes": [
            "攻击文档仅用于本地防御演示，不提供真实攻击步骤。",
            "默认存储为本地 JSON 文件，生产接入前请配置鉴权、网络隔离和持久化策略。",
            "多 Agent 应优先使用 /api/agent/manifest 与 /openapi.json 自动发现能力。",
        ],
        "generated_at": _now(),
    }


@router.get("/manifest")
def manifest():
    return JSONResponse(
        content={
            "success": True,
            "data": agent_manifest(),
            "error": None,
            "timestamp": _now(),
        }
    )
