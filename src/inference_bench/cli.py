import argparse
import asyncio
import json
import sys
from pathlib import Path

from .config import SLO, load_matrix, load_scenario
from .experiment import benchmark, read_samples, sweep, write_json
from .records import FaultWindow
from .report import SCHEMA_VERSION, agent_summary, recovery


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="inference-bench", description="Streaming inference load tests"
    )
    commands = root.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run an inference or Agent benchmark")
    run.add_argument("scenario", type=Path)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--gate", action="store_true", help="exit 2 when the SLO gate fails")
    matrix = commands.add_parser("matrix", help="sweep rates across deployed variants")
    matrix.add_argument("config", type=Path)
    matrix.add_argument("--out", type=Path, required=True)
    agent = commands.add_parser("agent-report", help="analyze serial Agent sample JSONL")
    agent.add_argument("samples", type=Path)
    agent.add_argument("--out", type=Path, required=True)
    recover = commands.add_parser("recovery", help="evaluate recovery from a recorded fault window")
    recover.add_argument("run_dir", type=Path)
    recover.add_argument("fault", type=Path)
    recover.add_argument("--out", type=Path, required=True)
    recover.add_argument("--window-s", type=float, default=5)
    recover.add_argument("--min-samples", type=int, default=10)
    recover.add_argument("--stable-windows", type=int, default=2)
    mock = commands.add_parser("mock", help="serve the CPU simulation")
    mock.add_argument("--host", default="127.0.0.1")
    mock.add_argument("--port", type=int, default=8000)
    mock.add_argument("--slots", type=int, default=2)
    mock.add_argument("--no-prefix-cache", action="store_true")
    local = commands.add_parser("demo", help="reproduce the CPU inference, matrix and fault suite")
    local.add_argument("--out", type=Path, required=True)
    local.add_argument("--smoke", action="store_true")
    local.add_argument("--fault-kind", choices=("unavailable", "delay"), default="unavailable")
    return root


def dispatch(args: argparse.Namespace) -> tuple[dict, int]:
    if args.command == "run":
        result = asyncio.run(benchmark(load_scenario(args.scenario), args.out))
        return result["metrics"], 2 if args.gate and not result["metrics"]["gate"]["passed"] else 0
    if args.command == "matrix":
        matrix = load_matrix(args.config)
        result = asyncio.run(sweep(matrix, load_scenario(matrix.scenario), args.out))
        return {"capacity": result["capacity"]}, 0
    if args.command == "agent-report":
        result = {"schema_version": SCHEMA_VERSION} | agent_summary(read_samples(args.samples))
        write_json(args.out, result)
        return result, 0
    if args.command == "recovery":
        run = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))
        if run.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported run schema version")
        result = recovery(
            read_samples(args.run_dir / "samples.jsonl"),
            SLO.model_validate(run["slo"]),
            FaultWindow.model_validate_json(args.fault.read_text(encoding="utf-8")),
            epoch=run["arrival_start_epoch_s"],
            duration_s=run["arrival_duration_s"],
            window_s=args.window_s,
            min_samples=args.min_samples,
            stable_windows=args.stable_windows,
        )
        write_json(args.out, result)
        return {key: value for key, value in result.items() if key != "timeline"}, 0
    if args.command == "mock":
        from .fixture import serve

        if args.slots < 1 or not 1 <= args.port <= 65535:
            raise ValueError("use a positive slot count and a valid TCP port")
        serve(args.host, args.port, args.slots, not args.no_prefix_cache)
        return {}, 0

    from .demo import demo

    result = asyncio.run(demo(args.out, smoke=args.smoke, fault_kind=args.fault_kind))
    passed = (
        result["inference_gate"]["passed"]
        and result["agent_gate"]["passed"]
        and result["fault_degraded"]
        and result["recovered"] is not None
    )
    return result, 0 if passed else 2


def main() -> int:
    args = parser().parse_args()
    try:
        result, code = dispatch(args)
    except ModuleNotFoundError as error:
        if args.command not in {"mock", "demo"}:
            raise
        print(f"Install the fixture extra for this command: {error}", file=sys.stderr)
        return 1
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if result:
        print(json.dumps(result, indent=2, allow_nan=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
