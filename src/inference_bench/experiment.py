import asyncio
import json
import math
from collections.abc import Iterable
from pathlib import Path

from .config import Matrix, Scenario
from .records import Sample
from .report import SCHEMA_VERSION, agent_summary, distribution, summarize
from .runner import run
from .workload import fingerprint, plan


def write_json(path: Path, document: dict) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(document, file, indent=2, allow_nan=False)
        file.write("\n")


def write_samples(path: Path, samples: Iterable[Sample]) -> None:
    with path.open("x", encoding="utf-8") as file:
        for sample in samples:
            file.write(sample.model_dump_json() + "\n")


def read_samples(path: Path) -> list[Sample]:
    samples = []
    ids = set()
    with path.open(encoding="utf-8") as file:
        for lineno, line in enumerate(file, 1):
            if line.strip():
                try:
                    sample = Sample.model_validate_json(line)
                except ValueError as error:
                    raise ValueError(f"invalid sample at line {lineno}: {error}") from error
                if sample.id in ids:
                    raise ValueError(f"duplicate sample ID at line {lineno}")
                ids.add(sample.id)
                samples.append(sample)
    if not samples:
        raise ValueError("samples file is empty")
    return samples


async def benchmark(scenario: Scenario, output: Path) -> dict:
    rows = plan(scenario)
    output.mkdir(parents=True, exist_ok=False)
    samples, epoch, elapsed, warmup = await run(scenario, rows)
    write_samples(output / "samples.jsonl", samples)
    if warmup:
        write_samples(output / "warmup.jsonl", warmup)
    target = scenario.target.model_dump(exclude={"token_env", "base_url"})
    workloads = {
        "fingerprint": fingerprint(rows, scenario),
        "source": "trace" if scenario.workload.trace else scenario.load.arrival,
        "seed": scenario.load.seed,
        "shared_prefix_fraction": sum(item.prefix_group is not None for item in rows) / len(rows),
        "input_units": distribution(item.input_units for item in rows),
        "max_output_tokens": distribution(item.max_output_tokens for item in rows),
        "history_turns": distribution(item.history_turns for item in rows),
    }
    result = {
        "schema_version": SCHEMA_VERSION,
        "target": target,
        "workload": workloads,
        "load": scenario.load.model_dump(),
        "slo": scenario.slo.model_dump(),
        "mode": "agent" if scenario.stages else "inference",
        "stages": [stage.model_dump(exclude={"url"}) for stage in scenario.stages],
        "arrival_start_epoch_s": epoch,
        "arrival_duration_s": scenario.load.duration_s,
        "measurement_duration_s": elapsed,
        "warmup": {
            "n": len(warmup),
            "failures": sum(sample.error is not None for sample in warmup),
        },
        "metrics": summarize(samples, scenario.slo, scenario.load.duration_s, elapsed),
    }
    if scenario.stages:
        result["agent"] = agent_summary(samples)
    write_json(output / "summary.json", result)
    return result


def capacity(matrix: Matrix, rows: list[dict], target_name: str) -> dict:
    target = next(target for target in matrix.targets if target.name == target_name)
    best = None
    first_failed = None
    for rate in sorted(matrix.rates):
        runs = [row for row in rows if row["target"] == target.name and row["rate"] == rate]
        if len(runs) != matrix.repeats or not all(run["passed"] for run in runs):
            first_failed = rate
            break
        best = rate
    per_gpu = best / target.gpus if best is not None and target.gpus else None
    replicas = None
    if best is not None and target.gpus == 1 and matrix.peak_rps is not None:
        replicas = math.ceil(matrix.peak_rps / (best * matrix.utilization))
    return {
        "target": target.name,
        "tested_capacity_rps": best,
        "first_failed_rate": first_failed,
        "design_rps_per_replica": best * matrix.utilization if best is not None else None,
        "normalized_rps_per_gpu": per_gpu,
        "suggested_single_gpu_replicas": replicas,
    }


async def sweep(matrix: Matrix, scenario: Scenario, output: Path) -> dict:
    if scenario.workload.trace is not None:
        raise ValueError("a rate matrix requires generated arrivals; use one run per scaled trace")
    rates = sorted(matrix.rates)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for repeat in range(matrix.repeats):
        shift = repeat % len(matrix.targets)
        ordered = matrix.targets[shift:] + matrix.targets[:shift]
        for rate_index, rate in enumerate(rates):
            for target in ordered:
                path = output / f"repeat-{repeat + 1:02d}" / f"rate-{rate_index:03d}" / target.name
                derived = scenario.model_copy(
                    update={
                        "target": target,
                        "load": scenario.load.model_copy(update={"rate": rate}),
                    }
                )
                report = await benchmark(derived, path)
                metrics = report["metrics"]
                rows.append(
                    {
                        "target": target.name,
                        "rate": rate,
                        "repeat": repeat + 1,
                        "passed": metrics["gate"]["passed"],
                        "failures": metrics["gate"]["failures"],
                        "offered_rps": metrics["offered_rps"],
                        "goodput_rps": metrics["goodput_rps"],
                        "good_fraction": metrics["good_fraction"],
                        "p99_ms": metrics["e2e_ms"]["p99"],
                        "workload_fingerprint": report["workload"]["fingerprint"],
                        "report": str(path.relative_to(output) / "summary.json"),
                    }
                )
                if matrix.cooldown_s:
                    await asyncio.sleep(matrix.cooldown_s)
    result = {
        "schema_version": SCHEMA_VERSION,
        "utilization": matrix.utilization,
        "peak_rps": matrix.peak_rps,
        "rates": rates,
        "repeats": matrix.repeats,
        "targets": [
            target.model_dump(exclude={"base_url", "token_env"}) for target in matrix.targets
        ],
        "capacity": [capacity(matrix, rows, target.name) for target in matrix.targets],
        "runs": rows,
    }
    write_json(output / "matrix.json", result)
    return result
