import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from time import perf_counter
from typing import Annotated

import httpx
from pydantic import BaseModel, Field

from .config import Target


class StreamFailure(Exception):
    pass


async def events(lines: AsyncIterator[str]) -> AsyncIterator[str]:
    data = []
    first_line = True
    async for line in lines:
        if first_line:
            line = line.removeprefix("\ufeff")
            first_line = False
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
            continue
        field_name, _, value = line.partition(":")
        if field_name == "data":
            data.append(value.removeprefix(" "))


TokenCount = Annotated[int, Field(ge=0, strict=True)]


class TokenDetails(BaseModel):
    cached_tokens: TokenCount | None = None


class OutputDetails(BaseModel):
    reasoning_tokens: TokenCount | None = None


class Usage(BaseModel):
    prompt_tokens: TokenCount
    completion_tokens: TokenCount
    prompt_tokens_details: TokenDetails | None = None
    completion_tokens_details: OutputDetails | None = None


class Delta(BaseModel):
    content: str | None = None
    reasoning_content: str | None = None
    reasoning: str | None = None


class Choice(BaseModel):
    index: int
    delta: Delta
    finish_reason: str | None = None


class Chunk(BaseModel):
    choices: list[Choice]
    usage: Usage | None = None


@dataclass
class Stream:
    ttft_ms: float | None = None
    last_content_ms: float | None = None
    sse_gaps_ms: list[float] = field(default_factory=list)
    usage: Usage | None = None
    reasoning: bool = False
    finish_reason: str | None = None
    text: str = ""

    @property
    def tpot_ms(self) -> float | None:
        if (
            self.usage is not None
            and self.usage.completion_tokens > 1
            and not self.reasoning
            and self.sse_gaps_ms
            and self.ttft_ms is not None
            and self.last_content_ms is not None
        ):
            details = self.usage.completion_tokens_details
            if details is None or not details.reasoning_tokens:
                return (self.last_content_ms - self.ttft_ms) / (self.usage.completion_tokens - 1)
        return None

    def accept(self, chunk: Chunk, elapsed_ms: float, capture_text: bool) -> None:
        if chunk.usage is not None:
            self.usage = chunk.usage
        for choice in chunk.choices:
            if choice.index != 0:
                continue
            delta = choice.delta
            self.reasoning |= bool(delta.reasoning or delta.reasoning_content)
            if delta.content:
                if self.last_content_ms is None:
                    self.ttft_ms = elapsed_ms
                else:
                    self.sse_gaps_ms.append(elapsed_ms - self.last_content_ms)
                self.last_content_ms = elapsed_ms
                if capture_text:
                    self.text += delta.content[: max(0, 16384 - len(self.text))]
            if choice.finish_reason is not None:
                self.finish_reason = choice.finish_reason


async def chat(
    client: httpx.AsyncClient,
    target: Target,
    messages: list[dict[str, str]],
    max_tokens: int,
    headers: dict[str, str],
    *,
    started: float,
    capture_text: bool,
) -> Stream:
    payload = {
        "model": target.model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": 0,
    }
    if target.stream_usage:
        payload["stream_options"] = {"include_usage": True}
    if target.ignore_eos:
        payload["ignore_eos"] = True
    result = Stream()
    async with client.stream(
        "POST",
        f"{target.base_url}/chat/completions",
        json=payload,
        headers=headers | {"Accept": "text/event-stream"},
    ) as response:
        response.raise_for_status()
        media_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if media_type != "text/event-stream":
            raise StreamFailure("wrong_content_type")
        done = False
        async for event in events(response.aiter_lines()):
            elapsed_ms = (perf_counter() - started) * 1000
            if event.strip() == "[DONE]":
                done = True
                break
            try:
                data = json.loads(event)
                if isinstance(data, dict) and data.get("error") is not None:
                    raise StreamFailure("upstream_sse_error")
                chunk = Chunk.model_validate(data)
            except ValueError as error:
                raise StreamFailure("invalid_chunk") from error
            result.accept(chunk, elapsed_ms, capture_text)
    if not done:
        raise StreamFailure("incomplete_stream")
    if result.finish_reason not in {"stop", "length"}:
        raise StreamFailure("invalid_finish_reason")
    if result.ttft_ms is None:
        raise StreamFailure("empty_output")
    return result
