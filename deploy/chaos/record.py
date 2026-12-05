"""Create a bundled Chaos Mesh experiment and record successful controller events."""

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

NAMESPACE = "inference-bench"
MANIFESTS = {"network-delay", "pod-failure", "node-replica-failure"}


def kubectl(*args, timeout=180):
    return subprocess.check_output(
        ["kubectl", "-n", NAMESPACE, *args],
        text=True,
        timeout=timeout,
    ).strip()


def event_time(document: dict, operation: str) -> float:
    records = document["status"]["experiment"]["containerRecords"]
    timestamps = [
        datetime.fromisoformat(event["timestamp"]).timestamp()
        for record in records
        for event in record.get("events", [])
        if event.get("operation") == operation and event.get("type") == "Succeeded"
    ]
    if not timestamps:
        raise RuntimeError(f"No successful Chaos Mesh events for {operation}")
    return min(timestamps) if operation == "Apply" else max(timestamps)


def transition(resource: str, condition: str, operation: str) -> float:
    kubectl("wait", f"--for=condition={condition}=True", "--timeout=150s", resource)
    document = json.loads(kubectl("get", resource, "-o", "json"))
    return event_time(document, operation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=sorted(MANIFESTS))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out already exists")
    manifest = Path(__file__).with_name(f"{args.experiment}.yaml")
    resource = kubectl("create", "-f", str(manifest), "-o", "name")
    try:
        started = transition(resource, "AllInjected", "Apply")
        ended = transition(resource, "AllRecovered", "Recover")
        if ended <= started or ended > time.time() + 5:
            raise RuntimeError("inconsistent Chaos Mesh condition timestamps")
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(
                {
                    "source": f"chaos-mesh-{args.experiment}",
                    "start_epoch_s": started,
                    "end_epoch_s": ended,
                },
                file,
                indent=2,
            )
            file.write("\n")
    finally:
        kubectl("delete", resource, "--ignore-not-found", "--timeout=45s", timeout=55)


if __name__ == "__main__":
    main()
