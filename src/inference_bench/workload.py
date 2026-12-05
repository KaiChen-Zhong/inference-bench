import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from itertools import count

from pydantic import model_validator

from .config import InputUnits, Label, Model, Nonnegative, Scenario, TokenLimit, Turns

WORDS = ("amber", "birch", "cedar", "daisy", "elm", "fern", "grove", "hazel", "iris", "jade")


class TraceRow(Model):
    at_s: Nonnegative
    input_units: InputUnits
    max_output_tokens: TokenLimit
    history_turns: Turns = 0
    prefix_group: Label | None = None
    session_id: Label | None = None

    @model_validator(mode="after")
    def history_fits(self):
        if self.input_units < 2 * self.history_turns + 1:
            raise ValueError("input_units must allow at least one unit per message")
        return self


@dataclass(frozen=True, slots=True)
class Planned:
    at_s: float
    input_units: int
    max_output_tokens: int
    history_turns: int
    prefix_group: str | None
    session_id: str | None


def plan(scenario: Scenario, *, warmup: bool = False) -> list[Planned]:
    load, workload = scenario.load, scenario.workload
    if workload.trace is not None and not warmup:
        rows = []
        with workload.trace.open(encoding="utf-8") as file:
            for lineno, line in enumerate(file, 1):
                if not line.strip():
                    continue
                try:
                    row = TraceRow.model_validate_json(line)
                except ValueError as error:
                    raise ValueError(f"invalid trace line {lineno}: {error}") from error
                offset = row.at_s / workload.trace_speed
                if not math.isfinite(offset) or offset >= load.duration_s:
                    raise ValueError(
                        f"trace line {lineno} falls outside the declared arrival window"
                    )
                if rows and offset < rows[-1].at_s:
                    raise ValueError(f"trace offsets must be ordered (line {lineno})")
                if row.prefix_group and not workload.prefix_units:
                    raise ValueError("trace prefix_group requires nonzero prefix_units")
                rows.append(Planned(**(row.model_dump() | {"at_s": offset})))
                if len(rows) > load.max_samples:
                    raise ValueError("trace exceeds max_samples")
        if not rows:
            raise ValueError("empty trace")
        return rows

    duration = load.warmup_s if warmup else load.duration_s
    seed = load.seed + int(warmup)
    arrivals = random.Random(seed)
    samples = random.Random(seed)
    weights = [bucket.weight for bucket in workload.buckets]
    offset = 0.0
    rows = []
    for index in count():
        if load.arrival == "poisson":
            offset += arrivals.expovariate(load.rate)
        else:
            offset = index / load.rate
        if offset >= duration:
            break
        if index >= load.max_samples:
            raise ValueError("arrival plan exceeds max_samples")
        bucket = samples.choices(workload.buckets, weights=weights, k=1)[0]
        group = None
        if samples.random() < workload.prefix_fraction:
            group = f"prefix-{samples.randrange(workload.prefix_groups)}"
        rows.append(
            Planned(
                offset,
                bucket.input_units,
                bucket.max_output_tokens,
                bucket.history_turns,
                group,
                None,
            )
        )
    if not rows and not warmup:
        raise ValueError("arrival plan is empty; increase duration or rate")
    return rows


def fingerprint(rows: list[Planned], scenario: Scenario) -> str:
    data = {
        "plan": [asdict(row) for row in rows],
        "seed": scenario.load.seed,
        "prefix_units": scenario.workload.prefix_units,
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def messages(item: Planned, *, seed: int, index: int, prefix_units: int) -> list[dict[str, str]]:
    rng = random.Random(f"{seed}/{item.session_id or index}")
    conversation = []
    if item.prefix_group is not None:
        prefix_seed = random.Random(f"{seed}/prefix/{item.prefix_group}")
        text = " ".join(prefix_seed.choices(WORDS, k=prefix_units - 1))
        conversation.append({"role": "system", "content": f"{item.prefix_group} {text}".strip()})
    message_count = 2 * item.history_turns + 1
    size, remainder = divmod(item.input_units, message_count)
    for turn in range(message_count):
        role = "assistant" if turn % 2 else "user"
        units = size + int(turn < remainder)
        content = " ".join(rng.choices(WORDS, k=units))
        conversation.append({"role": role, "content": content})
    return conversation
