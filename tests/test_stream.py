import asyncio
import json
from time import perf_counter

import httpx
import pytest

from inference_bench.config import SLO, Load, Scenario, Stage, Target
from inference_bench.runner import phase
from inference_bench.sse import StreamFailure, chat
from inference_bench.workload import Planned

TARGET = Target(name="fixture", base_url="http://fixture/v1", model="test")


def frame(delta, finish=None):
    return (
        "data: "
        + json.dumps(
            {
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
        )
        + "\r\n\r\n"
    )


ROLE = frame({"role": "assistant"})
TEXT = frame({"content": "one"})
END = frame({}, "stop")
USAGE = (
    'data: {"choices": [],\r\ndata: "usage": {"prompt_tokens": 5, "completion_tokens": 2}}\r\n\r\n'
)
DONE = "data: [DONE]\r\n\r\n"
MIME = {"Content-Type": "text/event-stream; charset=utf-8"}


def run_stream(body):
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, headers=MIME, text=body))
        ) as client:
            return await chat(
                client,
                TARGET,
                [],
                4,
                {},
                started=perf_counter(),
                capture_text=True,
            )

    return asyncio.run(run())


def test_blank_role_heartbeat_split_data_and_usage():
    result = run_stream("\ufeff: start\r\n\r\n" + ROLE + TEXT + TEXT + END + USAGE + DONE)
    assert result.text == "oneone"
    assert result.usage.completion_tokens == 2
    assert len(result.sse_gaps_ms) == 1
    assert result.tpot_ms == result.sse_gaps_ms[0]
    assert result.ttft_ms >= 0


@pytest.mark.parametrize(
    "body",
    [
        ROLE + TEXT + END,
        TEXT + END + "data: [DONE]\r\n",
    ],
)
def test_disconnect_is_not_a_success(body):
    with pytest.raises(StreamFailure, match="incomplete_stream"):
        run_stream(body)


def test_missing_usage_and_reasoning_do_not_invent_tpot():
    assert run_stream(TEXT + TEXT + END + DONE).tpot_ms is None
    result = run_stream(frame({"reasoning_content": "reason"}) + TEXT + TEXT + END + USAGE + DONE)
    assert result.tpot_ms is None
    assert result.ttft_ms is not None


@pytest.mark.parametrize(
    ("body", "failure"),
    [
        ("data: invalid\r\n\r\n" + DONE, "invalid_chunk"),
        ('data: {"error": {"message": "upstream"}}\r\n\r\n' + DONE, "upstream_sse_error"),
        (ROLE + END + DONE, "empty_output"),
        (TEXT + DONE, "invalid_finish_reason"),
    ],
)
def test_failure_categories(body, failure):
    with pytest.raises(StreamFailure, match=failure):
        run_stream(body)


def test_open_loop_accounts_for_all_drops_and_timeout():
    async def check():
        async def slow(_):
            await asyncio.sleep(0.2)
            return httpx.Response(200, text=TEXT + END + DONE, headers=MIME)

        scenario = Scenario(
            target=TARGET,
            load=Load(duration_s=0.01, max_inflight=1, timeout_s=0.03),
            slo=SLO(max_e2e_ms=100),
        )
        rows = [Planned(0, 1, 1, 0, None, None) for _ in range(4)]
        async with httpx.AsyncClient(transport=httpx.MockTransport(slow)) as client:
            samples, _, elapsed = await phase(scenario, client, {}, rows, 0.01)
        assert [sample.error for sample in samples] == ["timeout"] + ["client_drop"] * 3
        assert len({sample.id for sample in samples}) == 4
        assert elapsed >= 0.01

    asyncio.run(check())


def test_agent_propagates_observations_and_only_inference_gets_auth():
    async def check():
        calls = []

        async def handler(request):
            calls.append(request)
            if request.method == "GET":
                return httpx.Response(200, text="inventory: 4")
            return httpx.Response(200, text=TEXT + END + DONE, headers=MIME)

        scenario = Scenario(
            target=TARGET,
            slo=SLO(max_e2e_ms=100),
            stages=[
                Stage(name="plan", kind="llm"),
                Stage(name="inventory", kind="tool", url="http://tool/inventory"),
                Stage(name="answer", kind="llm"),
            ],
        )
        rows = [Planned(0, 1, 1, 0, None, None)]
        auth = {"Authorization": "Bearer test-secret"}
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            samples, _, _ = await phase(scenario, client, auth, rows, 0.01)
        assert samples[0].error is None
        assert all("Authorization" in calls[index].headers for index in (0, 2))
        assert "Authorization" not in calls[1].headers
        messages = json.loads(calls[2].content)["messages"]
        assert [message["role"] for message in messages] == ["user", "assistant", "user"]
        assert "inventory: 4" in messages[-1]["content"]
        assert "inventory: 4" not in samples[0].model_dump_json()

    asyncio.run(check())
