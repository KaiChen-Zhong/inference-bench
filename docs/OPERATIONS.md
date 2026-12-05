# GPU 引擎、容量与故障实验

## vLLM 和配置矩阵

示例使用 CUDA 主机上的 vLLM 0.11.2。基线与前缀缓存组使用同一模型、批处理预算和 GPU 型号。矩阵的端口由测试环境的部署映射提供，每个服务单独占用同型号的 GPU。单卡顺序实验可对每个配置单独运行相同速率并保留原始产物。测量前确定具体模型 revision、GPU 型号、驱动、运行时、并行度及引擎版本，记录到 `target.parameters`。

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct --served-model-name bench-model \
  --port 8000 --max-model-len 4096 --max-num-seqs 32 --max-num-batched-tokens 2048 \
  --gpu-memory-utilization .85 --no-enable-prefix-caching

uv run inference-bench run examples/gpu.toml --gate --out results/gpu-baseline
uv run inference-bench matrix examples/gpu-matrix.toml --out results/gpu-matrix
```

按矩阵同名字段部署其他端口。前缀组只切换 `--enable-prefix-caching`。调度组将 `--max-num-batched-tokens` 调到 4096、`--max-num-seqs` 调到 64，显存比例调到 0.90。量化组在调度组基础上切换到同源 AWQ 权重并使用 `--quantization awq`。比较单项边际贡献时，为每项拆出独立同基线变体。量化部署另用上游 Agent/RAG 质量集验证准确性。

矩阵按每个配置所有重复均通过的最高连续测试档位计算容量，再按 `utilization` 预留波动余量。Poisson 报告同时给出配置档位和实测到达速率。若最高档均通过，可继续提高档位直到观察到 SLO 拐点。所有重复使用等价负载，服务端冷启动实验需重置缓存。扩容时用压测流量重新验证实际多副本容量和 GPU 启动时长。[vLLM 参数参考](https://docs.vllm.ai/en/v0.11.2/cli/serve/)

## SGLang

```bash
python -m sglang.launch_server --model-path Qwen/Qwen2.5-1.5B-Instruct \
  --served-model-name bench-model --port 8004 --enable-metrics \
  --chunked-prefill-size 2048 --max-running-requests 32 --mem-fraction-static .85

uv run inference-bench run examples/sglang.toml --gate --out results/sglang
```

以 `--disable-radix-cache` 建立无前缀缓存组。用同一工作负载、相近的输出实测长度和相同 GPU 比较。观察 SGLang 的 `/metrics` 并按部署版本将相应指标配置到 Prometheus。仓库提供的集群 HPA 用 vLLM 队列指标。[SGLang 参数参考](https://docs.sglang.io/docs/advanced_features/server_arguments)

## Kubernetes HPA

1. 在配置了 GPU 驱动及 NVIDIA device plugin 的实验集群中部署 `deploy/kubernetes/vllm.yaml`，确认 `kubectl -n inference-bench rollout status deployment/vllm`。
2. 在使用 Prometheus Operator 的集群应用 `servicemonitor.yaml`，让 Prometheus selector 选择这个 ServiceMonitor。检查 `vllm:num_requests_waiting{job="inference-vllm",namespace="inference-bench"}` 有实际样本。
3. 配置 Prometheus Adapter Helm chart 的 `prometheus.url` 与 `prometheus.port`，合并 `adapter-values.yaml`。检查 `kubectl get --raw /apis/external.metrics.k8s.io/v1beta1/namespaces/inference-bench/inference_waiting_requests` 有值，再部署 `hpa.yaml`。
4. HPA 以总等待请求数 / 目标每副本队列计算副本数。示例目标是每副本 2 条，结合单卡压测和等待时间 SLO 实测校准。固定容量对照应先固定副本数。测试扩缩容时，负载经过 ClusterIP 内的 Service，确保替换或新增的 Pod 可继续接流。短期本地接入可以 `kubectl -n inference-bench port-forward service/vllm 8000:8000` 测单副本。

## Chaos Mesh

需要同一实验集群中的 Chaos Mesh 2.8 和业务流量测量客户端，二者时钟须同步。使用持续 120 秒或以上的稳态 Agent 负载。先运行 benchmark，等待测量开始且已有基线样本，再从另一个终端执行以下命令。

```bash
python3.11 deploy/chaos/record.py network-delay --out results/network.json
uv run inference-bench recovery results/cluster-agent results/network.json \
  --window-s 5 --min-samples 10 --stable-windows 3 --out results/network-recovery.json
```

- `network-delay` 给一个 vLLM 实验副本注入 30 秒网络延迟。
- `pod-failure` 暂停一个 vLLM 实验副本 30 秒。
- `node-replica-failure` 暂停标记为 `inference-bench/chaos-target=true` 的专用测试节点上所有带本项目标签的 vLLM Pod，模拟一个实验节点的推理容量丢失。执行前确认匹配的节点及 Pod 集合，保留其他节点的副本作为故障转移目标。

脚本等待控制器确认全部目标注入及解除，从成功 Apply/Recover 事件提取绝对时间，最后删除自身创建的资源。对已有实验，可将实际事件写为 `{"source":"chaos-mesh","start_epoch_s":123.0,"end_epoch_s":153.0}` 后直接调用 `recovery`。报告的确认时间需覆盖持续达标所需的完整时间窗。 [Chaos Mesh 实验文档](https://chaos-mesh.org/docs/run-a-chaos-experiment/)
