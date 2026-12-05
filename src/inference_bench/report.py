import math
from collections import Counter, defaultdict
from collections.abc import Iterable

from .config import SLO
from .records import FaultWindow, Sample

SCHEMA_VERSION = 1


def rank(sorted_values: list[float], percentile: float) -> float | None:
    if not sorted_values:
        return None
    return sorted_values[math.ceil(len(sorted_values) * percentile) - 1]


def distribution(values: Iterable[float | None]) -> dict:
    ordered = sorted(value for value in values if value is not None)
    return {"n": len(ordered)} | {
        f"p{percentile}": rank(ordered, percentile / 100) for percentile in (50, 95, 99)
    }


def meets(value: float | None, limit: float | None) -> bool:
    return limit is None or (value is not None and value <= limit)


def good(sample: Sample, slo: SLO) -> bool:
    if sample.error or not meets(sample.e2e_ms, slo.max_e2e_ms):
        return False
    llm = [stage for stage in sample.stages if stage.kind == "llm"]
    if not llm and (slo.max_ttft_ms is not None or slo.max_tpot_ms is not None):
        return False
    return all(
        meets(stage.ttft_ms, slo.max_ttft_ms) and meets(stage.tpot_ms, slo.max_tpot_ms)
        for stage in llm
    )


def counts(samples: list[Sample], slo: SLO) -> dict:
    size = len(samples)
    success = [sample for sample in samples if sample.error is None]
    qualified = [sample for sample in success if good(sample, slo)]
    return {
        "n": size,
        "success": len(success),
        "good": len(qualified),
        "success_fraction": len(success) / size if size else None,
        "good_fraction": len(qualified) / size if size else None,
        "e2e_ms": distribution(sample.e2e_ms for sample in success),
    }


def summarize(samples: list[Sample], slo: SLO, duration: float, elapsed: float) -> dict:
    total = counts(samples, slo)
    errors = Counter(sample.error for sample in samples if sample.error is not None)
    dispatch = distribution(sample.dispatch_ms for sample in samples)
    success = [sample for sample in samples if sample.error is None]
    llm = [stage for sample in success for stage in sample.stages if stage.kind == "llm"]
    usage = [stage for stage in llm if stage.completion_tokens is not None]
    qualified = [sample for sample in success if good(sample, slo)]
    qualified_llm = [
        stage for sample in qualified for stage in sample.stages if stage.kind == "llm"
    ]
    good_usage = [stage for stage in qualified_llm if stage.completion_tokens is not None]
    cache_stages = [
        stage
        for stage in llm
        if stage.cached_tokens is not None and stage.prompt_tokens is not None
    ]
    cache_input = sum(stage.prompt_tokens for stage in cache_stages)
    error_fraction = sum(errors.values()) / len(samples) if samples else None
    failed = [
        label
        for label, passed in {
            "min_samples": total["n"] >= slo.min_samples,
            "min_good_fraction": (
                total["good_fraction"] is not None
                and total["good_fraction"] >= slo.min_good_fraction
            ),
            "max_error_fraction": meets(error_fraction, slo.max_error_fraction),
            "max_p99_ms": meets(total["e2e_ms"]["p99"], slo.max_p99_ms),
            "max_dispatch_p99_ms": meets(dispatch["p99"], slo.max_dispatch_p99_ms),
            "client_drops": not errors.get("client_drop", 0),
        }.items()
        if not passed
    ]
    return total | {
        "offered_rps": len(samples) / duration,
        "completed_rps": len(success) / elapsed,
        "error_fraction": error_fraction,
        "errors": dict(errors),
        "dispatch_ms": dispatch,
        "ttft_ms": distribution(stage.ttft_ms for stage in llm),
        "tpot_ms": distribution(stage.tpot_ms for stage in llm),
        "sse_itl_ms": distribution(gap for stage in llm for gap in stage.sse_gaps_ms),
        "usage_stages": len(usage),
        "prompt_tokens": distribution(stage.prompt_tokens for stage in llm),
        "completion_tokens": distribution(stage.completion_tokens for stage in llm),
        "cache_usage_stages": len(cache_stages),
        "reported_cached_prompt_fraction": (
            sum(stage.cached_tokens for stage in cache_stages) / cache_input
            if cache_input
            else None
        ),
        "successful_llm_stages": len(llm),
        "usage_coverage": len(usage) / len(llm) if llm else None,
        "reported_output_tokens": sum(stage.completion_tokens for stage in usage)
        if usage
        else None,
        "reported_output_tokens_per_s": (
            sum(stage.completion_tokens for stage in usage) / elapsed if usage else None
        ),
        "goodput_rps": len(qualified) / elapsed,
        "good_usage_coverage": len(good_usage) / len(qualified_llm) if qualified_llm else None,
        "goodput_output_tokens_per_s": (
            sum(stage.completion_tokens for stage in good_usage) / elapsed
            if good_usage or not qualified
            else None
        ),
        "gate": {"passed": not failed, "failures": failed},
    }


def agent_summary(samples: list[Sample]) -> dict:
    success = [sample for sample in samples if sample.error is None]
    failures = Counter(
        sample.stages[-1].name for sample in samples if sample.error and sample.stages
    )
    signatures = {tuple((stage.name, stage.kind) for stage in sample.stages) for sample in success}
    if len(signatures) > 1:
        raise ValueError("successful Agent traces must share a sequence of stages")
    if not success:
        return {"n": 0, "stages": {}, "failed_stage_counts": dict(failures)}

    stage_values = defaultdict(list)
    for sample in success:
        for stage in sample.stages:
            stage_values[stage.name].append(stage.duration_ms)
    tail_size = max(1, math.ceil(len(success) * 0.01))
    tail = sorted(success, key=lambda sample: (-sample.e2e_ms, sample.id))[:tail_size]
    tail_duration = sum(sample.e2e_ms for sample in tail)
    contributions = Counter()
    for sample in tail:
        for stage in sample.stages:
            contributions[stage.name] += stage.duration_ms
    e2e = distribution(sample.e2e_ms for sample in success)
    by_stage = {name: distribution(values) for name, values in stage_values.items()}
    peak_step = max(values["p99"] for values in by_stage.values())
    return {
        "n": len(success),
        "e2e_ms": e2e,
        "stages": by_stage,
        "p99_over_slowest_stage_p99": e2e["p99"] / peak_step if peak_step else None,
        "tail_n": tail_size,
        "tail_stage_fractions": {
            name: duration / tail_duration for name, duration in contributions.items()
        }
        if tail_duration
        else {},
        "failed_stage_counts": dict(failures),
    }


def recovery(
    samples: list[Sample],
    slo: SLO,
    fault: FaultWindow,
    *,
    epoch: float,
    duration_s: float,
    window_s: float,
    min_samples: int,
    stable_windows: int,
) -> dict:
    start, end = fault.start_epoch_s - epoch, fault.end_epoch_s - epoch
    if not 0 < start < end < duration_s:
        raise ValueError("fault must be wholly inside the measured arrival window")
    if not math.isfinite(window_s) or window_s <= 0 or min_samples < 1 or stable_windows < 1:
        raise ValueError("use positive recovery window, minimum samples and stable windows")
    full_windows = math.floor((duration_s - end) / window_s)
    if full_windows > 20000:
        raise ValueError("too many recovery windows; choose a longer window")
    phases = {"before": [], "fault": [], "after": []}
    bins = defaultdict(list)
    for sample in samples:
        arrival = sample.scheduled_s
        if arrival < start:
            phases["before"].append(sample)
        elif arrival < end:
            phases["fault"].append(sample)
        else:
            phases["after"].append(sample)
            index = int((arrival - end) / window_s)
            if index < full_windows:
                bins[index].append(sample)

    timeline = []
    streak = 0
    recovered = None
    for index in range(full_windows):
        metrics = counts(bins[index], slo)
        passed = metrics["n"] >= min_samples and metrics["good_fraction"] >= slo.min_good_fraction
        timeline.append(
            {"index": index, "start_after_fault_s": index * window_s, "passed": passed} | metrics
        )
        streak = streak + 1 if passed else 0
        if streak == stable_windows and recovered is None:
            recovered = {
                "recovery_s": (index + 1 - stable_windows) * window_s,
                "confirmed_s": (index + 1) * window_s,
            }
    by_phase = {name: counts(rows, slo) for name, rows in phases.items()}
    baseline = by_phase["before"]
    baseline_met = (
        baseline["n"] >= min_samples and baseline["good_fraction"] >= slo.min_good_fraction
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "fault": fault.model_dump(),
        "phases": by_phase,
        "fault_degraded": (
            by_phase["fault"]["good_fraction"] < slo.min_good_fraction
            if by_phase["fault"]["n"] >= min_samples
            else None
        ),
        "baseline_met": baseline_met,
        "window_s": window_s,
        "min_samples_per_window": min_samples,
        "stable_windows": stable_windows,
        "recovered": recovered if baseline_met else None,
        "timeline": timeline,
    }
