# InferenceBench 需求与技术设计

## 目标与交付

把项目 6 落地为独立的 Python CLI。测开工程师可以回放推理流量、定位 Agent 链路长尾、判断配置在 SLO 下的容量、量化故障恢复，并把同一组阈值接入 CI。提供本地模拟器、可复现实验、vLLM/SGLang 部署示例和 Kubernetes 观测配置。

## 数据流

```mermaid
flowchart LR
    A[分布配置或脱敏 JSONL] --> B[生成带时间戳的请求计划]
    B --> C[开环调度器]
    C --> D[OpenAI SSE 客户端]
    C --> E[多步 Agent 测试链路]
    E --> D
    D --> F[逐请求 JSONL]
    E --> F
    F --> G[SLO 门禁与容量矩阵]
    F --> H[阶段长尾与故障恢复报告]
    I[vLLM / SGLang / 模拟器] -. /metrics .-> J[Prometheus 与 Grafana]
    J -. vLLM 等待队列 .-> K[Prometheus Adapter / HPA]
```

## 功能规格

| 编号 | 行为 | 验收 |
|---|---|---|
| R1 | OpenAI 兼容 chat completions 流式客户端。支持环境变量 Bearer Token、自定义基 URL、请求超时、连接复用和可选流式 usage | 消费多行 SSE、注释、空 role 帧、usage-only 帧和 DONE。分开记录 HTTP、传输、协议、空输出、断流和超时 |
| R2 | 支持带种子的固定间隔或 Poisson 到达，也支持匿名 JSONL 精确回放相对时间。用联合分桶保留输入长度、输出上限和历史轮数相关性，支持按请求共享稳定系统前缀 | 同 seed 同计划，同 offset 可突发，换速保持相对到达形态。多轮快照保留用户/助手交替。上下文使用合成词元近似，真实 token 数来自服务 usage |
| R3 | 基于单调时钟开环调度，热身后清空在途请求并开始测量。达到客户端在途上限时计为载荷端丢弃 | 慢服务下计划到达数稳定，所有计划样本都落盘。报告给出漏发、调度延迟、热身失败和用时 |
| R4 | 输出逐请求 JSONL 和版本化 JSON 汇总，按 SLO 判定每条请求并计算可用于 CI 的门禁 | 指标带样本数，缺测以 null 表示。失败样本和丢弃计入错误率与达标率。测量产物保留 workload 指纹、target 名称、引擎元数据与时间锚点 |
| R5 | 容量矩阵对照已部署的运行配置，覆盖 batch token 上限、并发序列数、KV Cache 预算、前缀缓存、量化及不同流量速率 | 变体与每个 rate 可重复试验。取从低到高连续通过的最大实测速率，重复样本都通过且压测端健康。输出每种配置容量，已知 GPU 数时计算每卡归一化值，单卡部署产出按目标峰值与余量计算的副本建议 |
| R6 | 两种链路入口。内置串行工作流实测 LLM → 工具 → LLM，支持多个命名阶段。外部 Agent 可把分阶段 trace 转成同形状样本单独分析 | 对成功且完整的 Agent 样本，在同一批请求上计算各阶段与全链路 P99。给出最慢 1% 请求的阶段耗时占比与失败阶段计数。并行 trace 通过时间重叠检测并拒绝套用串行归因 |
| R7 | 本地注入 503、额外延迟。Chaos Mesh 可单独执行副本 Pod 故障和网络延迟。根据故障注入与解除时间分析故障前、中、后 | 每相位记录样本数、成功率、SLO 达标率及延迟 P99。恢复定义为解除后首组连续达标整窗，窗口不足或样本不足时保持未确认。提供 Kubernetes 操作步骤与时钟对齐方式 |
| R8 | Prometheus/Grafana 展示引擎队列、KV 缓存、前缀命中、TTFT 和生成速率。提供 vLLM 单 GPU Deployment、Service、独立 HPA 及 Prometheus Adapter 规则示例 | 本地能跑模拟器和冒烟 CI。部署配置与仪表板可解析，GPU/Chaos 集群级指标在实际环境验证后另行记入报告 |

## 时间和指标契约

- 计划 offset 和测量用时基于单调时钟。报告保留测量起点的 Unix 秒供故障窗口对齐。暖机样本独立统计。测量分母是声明的到达窗口与末个样本完成时间中的较大值。请求率另报 offered RPS。
- E2E 从发出请求到完成，另保留计划到发出的调度延迟。Agent E2E 从第一阶段开始到链路结束。TTFT 从 HTTP 请求发出到首个可见文本增量。首字前的 role、usage 与 reasoning 事件独立识别。
- TPOT 使用 `(最后可见文本 - 首个可见文本) / (completion_tokens - 1)`，要求完整流、usage 与两个以上可见文本事件。模型有单独 reasoning 时关闭 TPOT，除非后续适配器能拆分可见输出 token 数。ITL 默认保留为客户端看到的文本 SSE 事件间隔，只有逐事件 token 证据才能进一步解读为逐 token 时延。
- 延迟的 P50/P95/P99 以 nearest rank 聚合成功样本，含有效样本数。输出吞吐只累计成功请求的服务端已报告 token，并同时报告 usage 覆盖率。覆盖率不足时 token 速率是已观测下界，零样本为 null。
- goodput 同时报告达标请求/秒和达标输出 token/秒。SLO 可按 E2E、TTFT 和 TPOT 设阈值。Agent 模式的流式阈值逐 LLM 阶段检查，延迟阈值用链路总时长。必需指标缺失即该请求未达标。门禁总计最小样本、错误率、达标率、P99 和最大调度延迟 P99。
- 容量以早先连续通过的实测 offered RPS 为依据。延长稳态、记录硬件和模型版本后可用于真实容量结论。多 GPU 部署的每卡归一化值用于描述，单卡测量才生成单卡扩容估算。该估算按 `ceil(峰值 RPS / (单卡容量 × 目标利用系数))` 计算。
- 故障分期按计划到达时刻归组。恢复窗口以故障解除时间为边界，要求最少样本，受已配置的稳态 SLO 达标率约束。恢复同时保留达标段起点和验证完成时间。

## 配置、数据和运行约束

- TOML 保存 target、load、workload、SLO、Agent stages 和 matrix。相对路径从配置文件位置解析。并发连接上限与最大在途数一致，全程总超时覆盖 SSE 和 Agent 串行步骤。
- 回放 JSONL 每行含 `at_s`、`input_units`、`max_output_tokens`，可附 `history_turns`、`prefix_group` 和匿名 `session_id`。历史轮数是完整的 user/assistant 对数。输入长度是除共享前缀外的合成文本单元。只接收元数据和合成文本。Prefix 共享率用已安排带组请求数占比呈现，真实缓存命中率读取引擎指标。
- 模拟器默认绑定环回地址，模拟排队、prefill、逐 token decode、共享前缀命中和分时故障。容量实验使用相同请求计划与两个独立进程或实例。命中交替或重测时按实验目标清理缓存或执行等价热身。
- 目标服务由测试环境提供。模板在独立命名空间下运行并使用专用标签。真实 GPU 实验记录 GPU、模型 revision、引擎版本、采样配置、SLO、流量来源与重复次数。
- 本仓库的默认验收用 CPU 模拟器。真实 GPU 容量、线上分布和实际集群故障时间由部署环境测得后填写。

## 外部接口参考

- [SSE 解析规则](https://html.spec.whatwg.org/multipage/server-sent-events.html#parsing-an-event-stream)
- [vLLM serve 参数](https://docs.vllm.ai/en/stable/cli/serve/) · [vLLM 指标](https://docs.vllm.ai/en/stable/usage/metrics/)
- [SGLang Server Arguments](https://docs.sglang.io/docs/advanced_features/server_arguments)
- [Chaos Mesh PodChaos](https://chaos-mesh.org/docs/simulate-pod-chaos-on-kubernetes/) · [Chaos Mesh NetworkChaos](https://chaos-mesh.org/docs/simulate-network-chaos-on-kubernetes/)
- [Kubernetes HPA](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale-walkthrough/) · [Prometheus Adapter 外部指标](https://github.com/kubernetes-sigs/prometheus-adapter/blob/master/docs/externalmetrics.md)
