import asyncio
import json
import socket
from collections import OrderedDict
from contextlib import asynccontextmanager
from time import perf_counter, time
from typing import Literal

import uvicorn
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .records import FaultWindow


def frame(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


class Fixture:
    def __init__(self, *, slots: int = 2, cache: bool = True):
        self.slots = asyncio.Semaphore(slots)
        self.cache = cache
        self.prefixes: OrderedDict[str, None] = OrderedDict()
        self.fault: FaultWindow | None = None
        self.fault_kind = "unavailable"
        self.registry = CollectorRegistry()
        self.waiting = Gauge("fixture_waiting_requests", "Queued", registry=self.registry)
        self.running = Gauge("fixture_running_requests", "Executing", registry=self.registry)
        self.cache_use = Gauge("fixture_prefix_entries", "Cached prefixes", registry=self.registry)
        self.prefix_seen = Counter("fixture_prefix_lookups", "Lookups", registry=self.registry)
        self.prefix_hits = Counter("fixture_prefix_hits", "Hits", registry=self.registry)
        self.tokens = Counter("fixture_generation_tokens", "Generated", registry=self.registry)
        self.ttft = Histogram("fixture_ttft_seconds", "First text", registry=self.registry)
        self.app = Starlette(
            routes=[
                Route("/v1/chat/completions", self.completions, methods=["POST"]),
                Route("/metrics", self.metrics),
                Route("/tool", self.tool),
                Route("/health", self.health),
            ]
        )

    def inject(self, kind: Literal["unavailable", "delay"], after: float, duration: float):
        self.fault_kind = kind
        start = time() + after
        self.fault = FaultWindow(
            source=f"fixture-{kind}", start_epoch_s=start, end_epoch_s=start + duration
        )
        return self.fault

    async def health(self, _: Request) -> Response:
        return JSONResponse({"status": "ready"})

    async def tool(self, _: Request) -> Response:
        await asyncio.sleep(0.025)
        return JSONResponse({"source": "synthetic inventory", "available": 4})

    async def metrics(self, _: Request) -> Response:
        return Response(generate_latest(self.registry), media_type="text/plain; version=0.0.4")

    async def completions(self, request: Request) -> Response:
        start = perf_counter()
        now = time()
        active = self.fault and self.fault.start_epoch_s <= now < self.fault.end_epoch_s
        if active and self.fault_kind == "unavailable":
            return JSONResponse({"error": "fixture unavailable"}, status_code=503)

        try:
            payload = await request.json()
            conversation = payload["messages"]
            output = payload["max_tokens"]
            if not isinstance(output, int) or not 1 <= output <= 16384 or not conversation:
                raise ValueError("invalid request")
            lengths = [len(item["content"].split()) for item in conversation]
            prefix = conversation[0]
            prefix_key = prefix["content"] if prefix["role"] == "system" else None
            include_usage = (payload.get("stream_options") or {}).get("include_usage", False)
        except (KeyError, ValueError, AttributeError, TypeError):
            return JSONResponse({"error": "invalid fixture request"}, status_code=400)

        async def stream():
            yield ": fixture\n\n"
            yield frame({"choices": [{"index": 0, "delta": {"role": "assistant"}}]})
            with self.waiting.track_inprogress():
                await self.slots.acquire()
            try:
                with self.running.track_inprogress():
                    cached = 0
                    if prefix_key is not None:
                        self.prefix_seen.inc()
                    if self.cache and prefix_key is not None:
                        if prefix_key in self.prefixes:
                            cached = lengths[0]
                            self.prefix_hits.inc()
                        self.prefixes[prefix_key] = None
                        self.prefixes.move_to_end(prefix_key)
                        if len(self.prefixes) > 256:
                            self.prefixes.popitem(last=False)
                        self.cache_use.set(len(self.prefixes))

                    prompt_tokens = sum(lengths)
                    extra_delay = 0.45 if active and self.fault_kind == "delay" else 0
                    await asyncio.sleep(0.008 + (prompt_tokens - cached) * 0.0006 + extra_delay)
                    for index in range(output):
                        await asyncio.sleep(0.003)
                        if index == 0:
                            self.ttft.observe(perf_counter() - start)
                        self.tokens.inc()
                        yield frame({"choices": [{"index": 0, "delta": {"content": " oak"}}]})
                    yield frame({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]})
                    if include_usage:
                        yield frame(
                            {
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": output,
                                    "prompt_tokens_details": {"cached_tokens": cached},
                                },
                            }
                        )
                    yield "data: [DONE]\n\n"
            finally:
                self.slots.release()

        return StreamingResponse(stream(), media_type="text/event-stream")


def serve(host: str, port: int, slots: int, cache: bool) -> None:
    uvicorn.run(Fixture(slots=slots, cache=cache).app, host=host, port=port, access_log=False)


@asynccontextmanager
async def live_fixture(*, cache: bool = True):
    fixture = Fixture(cache=cache)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        server = uvicorn.Server(
            uvicorn.Config(
                fixture.app,
                log_level="warning",
                access_log=False,
                lifespan="off",
            )
        )
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("fixture server stopped before startup")
                    await asyncio.sleep(0.01)
            yield fixture, f"http://127.0.0.1:{listener.getsockname()[1]}"
        finally:
            server.should_exit = True
            await task
