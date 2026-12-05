from pathlib import Path

import pytest

from inference_bench.config import SLO, Load, Matrix, Target, load_scenario
from inference_bench.experiment import capacity
from inference_bench.records import FaultWindow, Sample, StageResult
from inference_bench.report import agent_summary, recovery, summarize
from inference_bench.workload import fingerprint, messages, plan

ROOT = Path(__file__).resolve().parents[1]


def sample(i, offset=0, ms=15, *, error=None, tokens=4, ttft=3):
    return Sample(
        id=i,
        scheduled_s=offset,
        e2e_ms=ms,
        dispatch_ms=0.1,
        error=error,
        stages=[
            StageResult(
                name="llm",
                kind="llm",
                started_ms=0,
                duration_ms=ms,
                error=error,
                ttft_ms=ttft,
                completion_tokens=tokens,
            )
        ],
    )


def test_seeded_joint_distribution_and_actual_trace_replay():
    generated = load_scenario(ROOT / "examples/inference.toml")
    generated.load = Load(duration_s=4, rate=10, arrival="poisson", seed=17)
    first = plan(generated)
    assert first == plan(generated)
    assert fingerprint(first, generated) == fingerprint(plan(generated), generated)
    combos = {(item.input_units, item.max_output_tokens, item.history_turns) for item in first}
    assert combos == {(24, 6, 0), (48, 8, 2)}

    trace = load_scenario(ROOT / "examples/replay.toml")
    trace.workload.trace_speed = 2
    rows = plan(trace)
    assert rows[1].at_s == rows[2].at_s == 0.1
    earlier, later = (
        messages(item, seed=42, index=index, prefix_units=128)
        for index, item in [(0, rows[0]), (4, rows[4])]
    )
    assert earlier[0] == later[0]
    assert [message["role"] for message in later] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert sum(len(message["content"].split()) for message in later[1:]) == rows[4].input_units


def test_missing_usage_drops_and_metrics_denominators():
    samples = [
        sample(0),
        sample(1, tokens=None, ttft=None),
        sample(2, error="http_503"),
        Sample(id=3, scheduled_s=0, error="client_drop"),
    ]
    slo = SLO(max_e2e_ms=100, max_ttft_ms=10, min_samples=1, max_error_fraction=1)
    result = summarize(samples, slo, 1, 2)
    assert result["offered_rps"] == 4
    assert result["goodput_rps"] == 0.5
    assert result["goodput_output_tokens_per_s"] == 2
    assert result["reported_output_tokens_per_s"] == 2
    assert result["usage_coverage"] == 0.5
    assert result["error_fraction"] == 0.5
    assert result["e2e_ms"]["n"] == 2
    assert set(result["gate"]["failures"]) == {"client_drops", "min_good_fraction"}


def test_capacity_does_not_skip_over_failed_rate():
    target = Target(name="replica", base_url="http://test/v1", model="test", gpus=1)
    matrix = Matrix(targets=[target], rates=[10, 20, 30], peak_rps=33, utilization=0.8)
    rows = [
        {"target": target.name, "rate": rate, "passed": rate != 20 or repeat == 0}
        for rate in matrix.rates
        for repeat in range(matrix.repeats)
    ]
    result = capacity(matrix, rows, target.name)
    assert result["tested_capacity_rps"] == result["normalized_rps_per_gpu"] == 10
    assert result["first_failed_rate"] == 20
    assert result["suggested_single_gpu_replicas"] == 5


def test_recovery_requires_contiguous_full_windows_and_healthy_baseline():
    fault = FaultWindow(source="test", start_epoch_s=101, end_epoch_s=102)
    slo = SLO(max_e2e_ms=50, min_good_fraction=0.95)
    rows = [
        sample(i, offset, error="http_503" if offset in (1.5, 3.1) else None)
        for i, offset in enumerate((0.2, 1.5, 2.1, 3.1, 4.1, 5.0))
    ]
    options = dict(epoch=100, window_s=1, min_samples=1, stable_windows=2)
    result = recovery(rows, slo, fault, duration_s=5.2, **options)
    assert result["fault_degraded"]
    assert result["recovered"] is None
    assert len(result["timeline"]) == 3
    result = recovery(rows, slo, fault, duration_s=6, **options)
    assert result["recovered"] == {"recovery_s": 2, "confirmed_s": 4}
    assert recovery(rows[1:], slo, fault, duration_s=6, **options)["recovered"] is None


def test_stage_tail_contribution_uses_actual_slowest_chains():
    tail = Sample(
        id=2,
        scheduled_s=0,
        dispatch_ms=0,
        e2e_ms=200,
        stages=[
            StageResult(name="llm", kind="llm", started_ms=0, duration_ms=120),
            StageResult(name="tool", kind="tool", started_ms=120, duration_ms=75),
        ],
    )
    failure = sample(3, error="timeout")
    result = agent_summary([tail, failure])
    assert result["tail_stage_fractions"] == {"llm": 0.6, "tool": 0.375}
    assert result["failed_stage_counts"] == {"llm": 1}
    with pytest.raises(ValueError, match="overlapping"):
        Sample.model_validate(
            tail.model_dump()
            | {
                "stages": [tail.stages[0], tail.stages[1].model_copy(update={"started_ms": 100})],
            }
        )
