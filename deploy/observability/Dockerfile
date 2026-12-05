FROM ghcr.io/astral-sh/uv:0.11.16 AS uv
FROM python:3.11-slim
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --extra fixture
USER 65534:65534
ENTRYPOINT ["/app/.venv/bin/inference-bench"]
CMD ["mock", "--host", "0.0.0.0"]
