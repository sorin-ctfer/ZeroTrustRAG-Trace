# 多 Agent 接入说明

本系统对外提供 HTTP JSON 接入，适合由多个 Agent 分工调用：

- Planner Agent：创建 session、选择数据集场景、编排实验流程。
- Retriever Agent：执行可信基线问答和投毒后 Top-K 检索。
- Attack Simulator Agent：生成并注入本地防御演示用投毒文档。
- Detector Agent：执行输出前安全检测、可信纠偏和隔离。
- Auditor Agent：读取安全事件、证据簇、删除验证和审计报告。
- Model Governance Agent：读取模型状态、数据集审计和评测结果。

## 服务入口

默认端口：

| 服务 | 地址 |
|---|---|
| 后端 FastAPI | `http://127.0.0.1:9001` |
| 前端 Vue3 静态页面 | `http://127.0.0.1:5173` |
| 健康检查 | `GET /api/health` |
| Swagger | `GET /docs` |
| OpenAPI | `GET /openapi.json` |
| Agent Manifest | `GET /api/agent/manifest` |

统一响应格式：

```json
{
  "success": true,
  "data": {},
  "error": null,
  "timestamp": "2026-08-11T00:00:00Z"
}
```

## 推荐闭环

1. `POST /api/interactive/session/create`
2. `GET /api/attack-simulator/scenarios`
3. `POST /api/attack-simulator/scenarios/{scenario_id}/prepare-session`
4. `POST /api/interactive/rag/answerability`
5. `POST /api/interactive/rag/chat`，`stage=before_poison`
6. `POST /api/attack-simulator/generate`
7. `POST /api/attack-simulator/inject`
8. `POST /api/interactive/session/{session_id}/reset-downstream`，`clear_quarantine=true`
9. `POST /api/interactive/rag/chat`，`stage=after_poison`
10. `POST /api/rag-safe/chat`
11. `GET /api/security-events/{security_event_id}`

## 最小请求示例

```bash
curl http://127.0.0.1:9001/api/agent/manifest
curl http://127.0.0.1:9001/openapi.json
curl http://127.0.0.1:9001/api/health
```

创建 session：

```bash
curl -X POST http://127.0.0.1:9001/api/interactive/session/create
```

安全问答：

```bash
curl -X POST http://127.0.0.1:9001/api/rag-safe/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"SESSION-xxx","question":"你的问题","top_k":5,"provider_mode":"extractive"}'
```

## 接入注意事项

- 打包包内前端默认使用 `http://127.0.0.1:9001/api` 作为后端地址。
- 多 Agent 服务端直接调用 FastAPI 不受浏览器 CORS 限制。
- 当前包默认本地 JSON 存储，生产化接入前应增加鉴权、访问控制、网络隔离和持久化策略。
- 攻击模拟文本仅用于本地防御演示，不提供真实攻击操作能力。
