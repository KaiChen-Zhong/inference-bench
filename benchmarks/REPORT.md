# CPU 模拟器复现实验

实测环境为 macOS arm64 和 Python 3.11.15。fixture 提供两个执行槽位，通过可控队列、前缀命中和 decode 间隔验证压测方法与报表。文中容量来自模拟器。GPU 上的 vLLM/SGLang 容量和集群故障数据需要在对应环境采集。

```bash
uv sync --locked --extra fixture
uv run inference-bench demo --out results/full
uv run inference-bench demo --smoke --fault-kind delay --out results/delay
```

## 1. 流式指标

固定 8 RPS，3 秒，24 条请求，全部成功且达标。TTFT P50 / P99 为 39.73 / 120.27 ms，E2E P50 / P99 为 65.44 / 144.72 ms，TPOT P50 / P99 为 3.52 / 3.56 ms，输出 56.67 tokens/s，usage 覆盖率 100%。[本次汇总](evidence/inference.json)

## 2. 缓存配置容量

每档 3 秒，每组两次重复，每次 24、60 或 105 条请求。相同 rate 使用相同 workload 指纹，重复间交换配置顺序。SLO 要求 E2E ≤ 240 ms、TTFT ≤ 210 ms、TPOT ≤ 25 ms 且请求达标率 ≥ 90%。表内两列 goodput 和 P99 均列出两次重复的范围。

| 负载 RPS | 缓存 | goodput RPS | E2E P99 (ms) | 门禁 |
| ---: | --- | ---: | ---: | --- |
| 8 | 关 | 7.99 | 145.4–157.8 | 两次通过 |
| 8 | 开 | 8.00 | 67.0–67.1 | 两次通过 |
| 20 | 关 | 1.84 | 859.0–862.1 | 两次失败 |
| 20 | 开 | 20.00 | 67.3–67.4 | 两次通过 |
| 35 | 关 | 0.62 | 3377.4–3383.7 | 两次失败 |
| 35 | 开 | 34.69–34.71 | 70.3–85.7 | 两次通过 |

关缓存的最高达标测试档为 8 RPS，已观察到 20 RPS 档位退化。开启缓存后最高达标测试档为 35 RPS，拐点仍在测量范围之外。图表的参数与逐次结果保存在 [矩阵 JSON](evidence/matrix.json)。

## 3. Agent 链路

同批 24 条成功请求中，链路 P99 为 149.82 ms，最慢单阶段 P99 为 68.22 ms，二者比值为 2.20。最慢的 1 条链路中，回答阶段实际占用 44.5%，规划占 35.0%，工具占 20.3%。小样本下该比值用作阶段诊断。[Agent 汇总](evidence/agent.json)

## 4. 故障与恢复

503 实验持续 2 秒。故障前 16 条全达标，故障中 16 条全部失败，故障后 40 条全达标。解除后第一个窗口进入达标状态，连续两个 1 秒窗口在解除后 2 秒确认恢复。[503 恢复 JSON](evidence/recovery-503.json)

延迟实验为故障窗内进入模拟推理服务的调用增加 450 ms prefill 延迟。请求积压跨过故障解除点，解除后 4 秒进入持续达标区间，在解除后 6 秒确认恢复。[延迟恢复 JSON](evidence/recovery-delay.json)
