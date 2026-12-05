import tomllib
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, HttpUrl, model_validator


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


Positive = Annotated[float, Field(gt=0)]
Fraction = Annotated[float, Field(ge=0, le=1)]
Nonnegative = Annotated[float, Field(ge=0)]
Label = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")]
TokenLimit = Annotated[int, Field(ge=1, le=16384)]
InputUnits = Annotated[int, Field(ge=1, le=32768)]
Turns = Annotated[int, Field(ge=0, le=16)]
Param = str | bool | int | float


def endpoint_url(raw: str) -> str:
    url = HttpUrl(raw)
    if url.username or url.password or url.query is not None or url.fragment is not None:
        raise ValueError("endpoint must omit credentials, query and fragment")
    return str(url).rstrip("/")


Endpoint = Annotated[str, AfterValidator(endpoint_url)]
EnvName = Annotated[str, Field(pattern=r"^[A-Z_][A-Z0-9_]*$")]
Arrival = Literal["fixed", "poisson"]


class Target(Model):
    name: Label
    base_url: Endpoint
    model: Annotated[str, Field(min_length=1)]
    token_env: EnvName | None = None
    stream_usage: bool = True
    ignore_eos: bool = False
    engine: Literal["mock", "vllm", "sglang", "other"] = "other"
    gpus: Annotated[int, Field(ge=1)] | None = None
    parameters: dict[str, Param] = Field(default_factory=dict)


class Load(Model):
    duration_s: Positive = 10
    rate: Positive = 10
    arrival: Arrival = "fixed"
    max_inflight: Annotated[int, Field(ge=1, le=4096)] = 128
    timeout_s: Positive = 30
    warmup_s: Nonnegative = 0
    seed: int = 42
    max_samples: Annotated[int, Field(ge=1, le=200000)] = 20000


class Bucket(Model):
    weight: Positive = 1
    input_units: InputUnits
    max_output_tokens: TokenLimit
    history_turns: Turns = 0

    @model_validator(mode="after")
    def history_fits(self) -> Self:
        if self.input_units < 2 * self.history_turns + 1:
            raise ValueError("input_units must allow at least one unit per message")
        return self


class Workload(Model):
    buckets: list[Bucket] = Field(
        default_factory=lambda: [Bucket(input_units=64, max_output_tokens=12)]
    )
    trace: Path | None = None
    trace_speed: Positive = 1
    prefix_fraction: Fraction = 0
    prefix_groups: Annotated[int, Field(ge=1, le=10000)] = 1
    prefix_units: Annotated[int, Field(ge=0, le=32768)] = 64

    @model_validator(mode="after")
    def validate_workload(self) -> Self:
        if not self.buckets:
            raise ValueError("buckets need at least one entry for generated traffic or warmup")
        if self.prefix_fraction and not self.prefix_units:
            raise ValueError("prefix_fraction requires a nonzero prefix_units")
        return self


class SLO(Model):
    max_e2e_ms: Positive
    max_ttft_ms: Positive | None = None
    max_tpot_ms: Positive | None = None
    min_good_fraction: Fraction = 0.95
    max_error_fraction: Fraction = 0.05
    max_p99_ms: Positive | None = None
    max_dispatch_p99_ms: Positive = 25
    min_samples: Annotated[int, Field(ge=1)] = 10


class Stage(Model):
    name: Label
    kind: Literal["llm", "tool"]
    max_output_tokens: TokenLimit | None = None
    url: Endpoint | None = None
    delay_ms: Nonnegative | None = None

    @model_validator(mode="after")
    def validate_stage(self) -> Self:
        if self.kind == "llm" and (self.url is not None or self.delay_ms is not None):
            raise ValueError("LLM stages use target configuration")
        if self.kind == "tool":
            if self.max_output_tokens is not None:
                raise ValueError("max_output_tokens applies only to LLM stages")
            if (self.url is None) == (self.delay_ms is None):
                raise ValueError("tool stage requires exactly one of url and delay_ms")
        return self


class Scenario(Model):
    target: Target
    load: Load = Field(default_factory=Load)
    workload: Workload = Field(default_factory=Workload)
    slo: SLO
    stages: list[Stage] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_stages(self) -> Self:
        if self.stages and (
            self.stages[0].kind != "llm"
            or self.stages[-1].kind != "llm"
            or len({stage.name for stage in self.stages}) != len(self.stages)
        ):
            raise ValueError("Agent requires unique stages with LLM first and last")
        return self


class Matrix(Model):
    targets: list[Target] = Field(min_length=1)
    rates: list[Positive] = Field(min_length=1)
    repeats: Annotated[int, Field(ge=1, le=30)] = 2
    utilization: Annotated[float, Field(gt=0, le=1)] = 0.7
    peak_rps: Positive | None = None
    cooldown_s: Nonnegative = 0

    @model_validator(mode="after")
    def validate_matrix(self) -> Self:
        if len(set(self.rates)) != len(self.rates):
            raise ValueError("matrix rates must be unique")
        if len({target.name for target in self.targets}) != len(self.targets):
            raise ValueError("matrix target names must be unique")
        return self


class MatrixFile(Matrix):
    scenario: Path


def load_scenario(path: Path) -> Scenario:
    with path.open("rb") as file:
        scenario = Scenario.model_validate(tomllib.load(file))
    if scenario.workload.trace is not None:
        scenario.workload.trace = path.parent / scenario.workload.trace
    return scenario


def load_matrix(path: Path) -> MatrixFile:
    with path.open("rb") as file:
        matrix = MatrixFile.model_validate(tomllib.load(file))
    matrix.scenario = path.parent / matrix.scenario
    return matrix
