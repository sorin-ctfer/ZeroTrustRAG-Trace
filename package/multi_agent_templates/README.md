# 智源净域多 Agent 接入服务包

本包包含：

- FastAPI 后端源码与运行依赖说明。
- Vue3 前端源码与已构建的 `dist` 静态产物。
- 公开数据集攻击模拟场景、核心 manifest、模型与运行配置。
- `openapi.json` 与 `agent_manifest.json`，用于多 Agent 自动发现接口能力。
- Linux/macOS 与 Windows PowerShell 启动脚本。

## 默认端口

| 服务 | 地址 |
|---|---|
| 后端 API | `http://127.0.0.1:9001` |
| 前端页面 | `http://127.0.0.1:5173` |
| Swagger | `http://127.0.0.1:9001/docs` |
| Agent Manifest | `http://127.0.0.1:9001/api/agent/manifest` |

## Linux / macOS

首次安装依赖：

```bash
./install_backend_deps.sh
```

启动全部服务：

```bash
./start_all.sh
```

停止全部服务：

```bash
./stop_all.sh
```

健康检查：

```bash
./health_check.sh
```

## Windows PowerShell

首次安装依赖：

```powershell
.\install_backend_deps.ps1
```

启动全部服务：

```powershell
.\start_all.ps1
```

停止全部服务：

```powershell
.\stop_all.ps1
```

## 多 Agent 接入

Agent 优先读取：

- `agent_manifest.json`
- `openapi.json`
- `docs/multi_agent_integration.md`

推荐运行时读取：

```text
GET http://127.0.0.1:9001/api/agent/manifest
GET http://127.0.0.1:9001/openapi.json
```

## 环境变量

可在启动前覆盖：

```bash
export BACKEND_HOST=127.0.0.1
export BACKEND_PORT=9001
export FRONTEND_HOST=127.0.0.1
export FRONTEND_PORT=5173
```

如需真实大模型，复制 `backend/.env.example` 为 `backend/.env` 并填入 provider 配置。默认 `extractive` 模式可不依赖外部 API Key。
