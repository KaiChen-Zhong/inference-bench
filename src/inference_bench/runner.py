import asyncio
import os
from time import perf_counter, time

import httpx

from .config import Scenario, Stage
from .records import Sample, StageResult
from .sse import StreamFailure, chat
from .workload import Planned, messages, plan

INFERENCE = Stage(name="inference", kind="llm")


def auth_headers(scenario: Scenario) -> dict[str, str]:
    env = scenario.target.token_env
    if env is None:
        return {}
    token = os.environ.get(env, "").strip()
    if not token:
        raise ValueError(f"missing credential environment variable {env}")
    return {"Authorization": f"Bearer {token}"}


async def execute(
    scenario: Scenario,
    client: httpx.AsyncClient,
    headers: dict[str, str],
    item: Planned,
    index: int,
    scheduled: float,
) -> Sample:
    start = perf_counter()
    conversation = messages(
        item, seed=scenario.load.seed, index=index, prefix_units=scenario.workload.prefix_units
    )
    stages = []
    observations = []
    error = None
    sequence = scenario.stages or [INFERENCE]
    for position, stage in enumerate(sequence):
        stage_start = perf_counter()
        stream = None
        try:
            async with asyncio.timeout(max(0, start + scenario.load.timeout_s - stage_start)):
                if stage.kind == "llm":
                    if position:
                        continuation = "\n".join(["Continue the task.", *observations])
                        conversation.append({"role": "user", "content": continuation})
                        observations.clear()
                    stream = await chat(
                        client,
                        scenario.target,
                        conversation,
                        stage.max_output_tokens or item.max_output_tokens,
                        headers,
                        started=stage_start,
                        capture_text=position < len(sequence) - 1,
                    )
                elif stage.url is not None:
                    # Tool endpoints are explicitly configured and receive no inference credentials.
                    async with client.stream("GET", stage.url) as response:
                        response.raise_for_status()
                        body = bytearray()
                        async for block in response.aiter_bytes():
                            body.extend(block[: 4096 - len(body)])
                            if len(body) == 4096:
                                break
                        observations.append(f"{stage.name}: {body.decode(errors='replace')}")
                else:
                    await asyncio.sleep((stage.delay_ms or 0) / 1000)
                    observations.append(f"{stage.name}: synthetic tool completed.")
        except (TimeoutError, httpx.TimeoutException):
            error = "timeout"
        except httpx.HTTPStatusError as failure:
            error = f"http_{failure.response.status_code}"
        except httpx.TransportError:
            error = "transport"
        except httpx.RequestError:
            error = "request_error"
        except StreamFailure as failure:
            error = str(failure)
        end = perf_counter()
        usage = stream.usage if stream else None
        cached = usage.prompt_tokens_details if usage else None
        stages.append(
            StageResult(
                name=stage.name,
                kind=stage.kind,
                started_ms=(stage_start - start) * 1000,
                duration_ms=(end - stage_start) * 1000,
                error=error,
                ttft_ms=stream.ttft_ms if stream else None,
                tpot_ms=stream.tpot_ms if stream else None,
                sse_gaps_ms=stream.sse_gaps_ms if stream else [],
                prompt_tokens=usage.prompt_tokens if usage else None,
                completion_tokens=usage.completion_tokens if usage else None,
                cached_tokens=cached.cached_tokens if cached else None,
            )
        )
        if error is not None:
            break
        if position < len(sequence) - 1 and stream:
            conversation.append({"role": "assistant", "content": stream.text})
    return Sample(
        id=index,
        scheduled_s=item.at_s,
        dispatch_ms=max(0, (start - scheduled) * 1000),
        e2e_ms=(perf_counter() - start) * 1000,
        error=error,
        stages=stages,
    )


async def phase(
    scenario: Scenario,
    client: httpx.AsyncClient,
    headers: dict[str, str],
    rows: list[Planned],
    duration: float,
) -> tuple[list[Sample], float, float]:
    base = perf_counter()
    epoch = time()
    active = 0
    results: list[Sample] = []

    async def collect(item: Planned, index: int, scheduled: float) -> None:
        nonlocal active
        try:
            results.append(await execute(scenario, client, headers, item, index, scheduled))
        finally:
            active -= 1

    async with asyncio.TaskGroup() as tasks:
        for index, item in enumerate(rows):
            scheduled = base + item.at_s
            delay = scheduled - perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            if active == scenario.load.max_inflight:
                results.append(
                    Sample(
                        id=index,
                        scheduled_s=item.at_s,
                        error="client_drop",
                        dispatch_ms=max(0, (perf_counter() - scheduled) * 1000),
                    )
                )
            else:
                active += 1
                tasks.create_task(collect(item, index, scheduled))
    elapsed = max(duration, perf_counter() - base)
    if (remaining := base + duration - perf_counter()) > 0:
        await asyncio.sleep(remaining)
    return sorted(results, key=lambda sample: sample.id), epoch, elapsed


async def run(
    scenario: Scenario,
    rows: list[Planned],
) -> tuple[list[Sample], float, float, list[Sample]]:
    headers = auth_headers(scenario)
    limits = httpx.Limits(
        max_connections=scenario.load.max_inflight,
        max_keepalive_connections=scenario.load.max_inflight,
    )
    warmup = []
    async with httpx.AsyncClient(limits=limits, timeout=None, trust_env=False) as client:
        if scenario.load.warmup_s:
            warmup, _, _ = await phase(
                scenario,
                client,
                headers,
                plan(scenario, warmup=True),
                scenario.load.warmup_s,
            )
        results, epoch, elapsed = await phase(
            scenario,
            client,
            headers,
            rows,
            scenario.load.duration_s,
        )
    return results, epoch, elapsed, warmup
