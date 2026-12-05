from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .config import Label, Model, Nonnegative

TokenCount = Annotated[int, Field(ge=0)]


class StageResult(Model):
    name: Label
    kind: Literal["llm", "tool"]
    started_ms: Nonnegative
    duration_ms: Nonnegative
    error: str | None = None
    ttft_ms: Nonnegative | None = None
    tpot_ms: Nonnegative | None = None
    sse_gaps_ms: list[Nonnegative] = Field(default_factory=list)
    prompt_tokens: TokenCount | None = None
    completion_tokens: TokenCount | None = None
    cached_tokens: TokenCount | None = None


class Sample(Model):
    id: TokenCount
    scheduled_s: Nonnegative
    dispatch_ms: Nonnegative | None = None
    e2e_ms: Nonnegative | None = None
    error: str | None = None
    stages: list[StageResult] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_sample(self) -> Self:
        if self.error == "client_drop":
            if self.e2e_ms is not None or self.stages:
                raise ValueError("dropped requests must have no execution data")
            return self
        if self.e2e_ms is None or self.dispatch_ms is None:
            raise ValueError("dispatched samples require E2E and dispatch latency")
        if not self.stages:
            raise ValueError("dispatched samples require a stage")
        if self.error != self.stages[-1].error or any(
            stage.error is not None for stage in self.stages[:-1]
        ):
            raise ValueError("failed stage must be last and match sample error")
        if len({stage.name for stage in self.stages}) != len(self.stages):
            raise ValueError("stage names must be unique")
        end = 0.0
        for stage in self.stages:
            if stage.started_ms < end - 0.001:
                raise ValueError("overlapping or unordered stages in a serial trace")
            end = stage.started_ms + stage.duration_ms
        if end > self.e2e_ms + 0.001:
            raise ValueError("stage ends after request")
        return self


class FaultWindow(Model):
    source: Label
    start_epoch_s: Nonnegative
    end_epoch_s: Nonnegative

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.start_epoch_s >= self.end_epoch_s:
            raise ValueError("fault end must follow fault start")
        return self
