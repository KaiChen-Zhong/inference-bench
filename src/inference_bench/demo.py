from pathlib import Path

from .config import SLO, Bucket, Load, Matrix, Scenario, Stage, Target, Workload
from .experiment import benchmark, read_samples, sweep, write_json
from .fixture import live_fixture
from .report import recovery


async def demo(output: Path, *, smoke: bool, fault_kind: str) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    async with live_fixture() as (fixture, url), live_fixture(cache=False) as (_, no_cache_url):
        variants = [
            Target(
                name=name,
                base_url=base + "/v1",
                model="fixture",
                engine="mock",
                parameters={"prefix_cache": cached},
            )
            for name, base, cached in [("cache-off", no_cache_url, False), ("cache-on", url, True)]
        ]
        load = Load(duration_s=1.5 if smoke else 3.0, rate=8, max_inflight=128, timeout_s=4)
        workload = Workload(
            prefix_fraction=0.9,
            prefix_groups=2,
            prefix_units=128,
            buckets=[
                Bucket(input_units=24, max_output_tokens=6),
                Bucket(input_units=40, max_output_tokens=8, history_turns=2),
            ],
        )
        slo = SLO(
            max_e2e_ms=240,
            max_ttft_ms=210,
            max_tpot_ms=25,
            max_p99_ms=450,
            min_good_fraction=0.9,
            min_samples=8,
        )
        scenario = Scenario(target=variants[1], load=load, workload=workload, slo=slo)
        base = await benchmark(scenario, output / "inference")
        matrix = Matrix(targets=variants, rates=[8, 20, 35], repeats=1 if smoke else 2)
        comparisons = await sweep(matrix, scenario, output / "matrix")

        agent = Scenario(
            target=variants[1],
            load=Load(
                duration_s=12 if fault_kind == "delay" else (7 if smoke else 9),
                rate=8,
                max_inflight=96,
                timeout_s=3,
            ),
            workload=workload,
            slo=SLO(max_e2e_ms=400, max_ttft_ms=270, min_samples=8, min_good_fraction=0.9),
            stages=[
                Stage(name="plan", kind="llm", max_output_tokens=4),
                Stage(name="inventory", kind="tool", url=url + "/tool"),
                Stage(name="answer", kind="llm", max_output_tokens=7),
            ],
        )
        nominal = await benchmark(agent.model_copy(update={"load": load}), output / "agent")
        fault = fixture.inject(fault_kind, after=2, duration=2)
        write_json(output / "fault.json", fault.model_dump())
        fault_run = await benchmark(agent, output / "fault-run")
        result = recovery(
            read_samples(output / "fault-run" / "samples.jsonl"),
            agent.slo,
            fault,
            epoch=fault_run["arrival_start_epoch_s"],
            duration_s=fault_run["arrival_duration_s"],
            window_s=1,
            min_samples=5,
            stable_windows=2,
        )
        write_json(output / "recovery.json", result)
        return {
            "inference_gate": base["metrics"]["gate"],
            "agent_gate": nominal["metrics"]["gate"],
            "capacity": comparisons["capacity"],
            "fault_degraded": result["fault_degraded"],
            "recovered": result["recovered"],
        }
