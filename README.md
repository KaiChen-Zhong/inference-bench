# InferenceBench

面向流式 LLM 推理和多步 Agent 的压测、容量评估与 SLO 门禁。支持 OpenAI 兼容 SSE，包括 vLLM、SGLang 和仓库自带的 CPU 模拟器。

| 功能 | 产物 |
| --- | --- |
| 固定速率、Poisson、脱敏流量回放 | 逐请求执行记录、负载指纹、长度分布、调度抖动和客户端丢弃 |
| 流式指标 | TTFT、TPOT、SSE 间隔、P50/P95/P99、tokens/s、goodput 与 SLO 门禁 |
| 推理配置对比 | 同流量重复试验、容量曲线、单卡容量与目标峰值副本估算 |
| Agent 链路 | LLM → 工具 → LLM、逐阶段 P99、长尾样本归因与失败阶段 |
| 故障恢复 | 503、延迟、Pod/网络故障和故障前中后对比 |
| 部署和观测 | Prometheus/Grafana、K8s GPU 部署、队列 HPA、Chaos Mesh 和 GitHub Actions |

[需求与技术设计](docs/REQUIREMENTS.md) · [GPU 与 Kubernetes 运行指南](docs/OPERATIONS.md) · [CPU 复现实验](benchmarks/REPORT.md)

## 快速复现

需要 Python 3.11+ 和 uv。CPU 实验无需模型权重或 API 密钥。

```bash
uv sync --locked --extra fixture
uv run inference-bench demo --smoke --out results/smoke
uv run inference-bench demo --smoke --fault-kind delay --out results/delay
uv run pytest -q
```

默认完整实验采用两次容量重复。每次运行使用新输出目录。报告记录逐请求状态与分阶段耗时，提示词、工具正文、模型输出和鉴权头只在执行请求时使用。

单独运行各入口时，先在一个终端运行 `uv run inference-bench mock`，再执行以下命令。

```bash
uv run inference-bench run examples/inference.toml --gate --out results/inference
uv run inference-bench run examples/replay.toml --gate --out results/replay
uv run inference-bench run examples/agent.toml --gate --out results/agent
uv run inference-bench agent-report results/agent/samples.jsonl --out results/agent-report.json
```

`run` 写出 `summary.json`、`samples.jsonl` 与可选 `warmup.jsonl`。`--gate` 失败返回 2，配置或命令错误返回 1。`matrix` 写出 `matrix.json` 和每次运行的完整产物。`recovery` 从已有运行的时间锚点与故障 JSON 生成分期及稳态恢复报告。

## 接入流量和 Trace

- 分布回放支持联合采样的 `input_units`、`max_output_tokens`、`history_turns`，以及独立的前缀共享比例。JSONL 回放从脱敏数据导出每次请求的相对到达秒数、长度和可选的匿名会话、前缀组。相同 offset 表示突发。输入是各次请求的完整历史快照。可用 `trace_speed` 按比例压缩或拉伸到达间隔。见 [JSONL 样例](examples/traffic.jsonl)。
- 外部 Agent 将串行 trace 转换为与 `samples.jsonl` 相同的形状。一行是一条请求，核心字段是唯一的 `id`、`scheduled_s`、`dispatch_ms`、`e2e_ms` 和 `stages`。Stage 用相对请求发出的 `started_ms`、`duration_ms`、`name`、`kind` 描述时序。失败标记放在最后一个 stage 及请求顶层的 `error`。见 [数据模型](src/inference_bench/records.py)。
- `target.base_url` 填到 `/v1`，`token_env` 填 Bearer Token 的环境变量名。发送 `stream_options.include_usage` 的服务能够输出服务端 token 数。对缺少该扩展的网关设置 `stream_usage = false`，同时按实际可用指标配置 SLO。
- 内置 Agent 是固定依赖链。HTTP 工具阶段执行用户配置的 GET，将不超过 4 KiB 的响应内容传给后续 LLM。可改用 `delay_ms` 模拟工具。接入真实编排 Agent 时，从其 trace 进入 `agent-report`。

## 看板

```bash
docker compose -f deploy/observability/compose.yaml up -d --build
uv run inference-bench run examples/inference.toml --out results/observability
```

Grafana 使用本地 Compose 默认账号 `admin/admin`，看板展示队列、运行中请求、KV Cache、前缀命中、TTFT 和输出速度。[Grafana 看板](http://localhost:3000/d/inference-bench) · [Prometheus](http://localhost:9090)

## GitHub Actions

[工作流模板](deploy/github-actions/ci.yml) 包含 Python 3.11/3.12 静态检查、单测、打包、CPU 冒烟、产物上传，以及 Compose 的 Prometheus 采集与 Grafana 看板验证。用具有工作流写权限的 GitHub 凭据将模板提交到 `.github/workflows/ci.yml` 后即可启用。

```bash
mkdir -p .github/workflows
cp deploy/github-actions/ci.yml .github/workflows/ci.yml
```
