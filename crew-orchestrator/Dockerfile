FROM python:3.12.16-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

ARG CREW_UID=1000
ARG CREW_GID=1000

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    TIKTOKEN_CACHE_DIR=/app/.tiktoken_cache \
    CREWAI_DISABLE_TELEMETRY=true \
    CREWAI_TRACING_ENABLED=false \
    OTEL_SDK_DISABLED=true \
    ANONYMIZED_TELEMETRY=false

COPY pyproject.toml ./
RUN uv sync --no-dev && \
    mkdir -p /app/.tiktoken_cache && \
    /app/.venv/bin/python -c "import tiktoken; tiktoken.get_encoding('cl100k_base'); tiktoken.get_encoding('o200k_base')"

COPY --from=node:22-bookworm-slim@sha256:c88745c2d38bc82ba20d2bdfdb18423b1d2b8968dbcfc6dbae140044ed14b31e /usr/local/bin/node /usr/local/bin/node
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates ffmpeg chromium fonts-dejavu-core fonts-liberation libgl1 libegl1 libgles2 libatomic1 && rm -rf /var/lib/apt/lists/* \
 && curl -fsSL -o /usr/local/bin/lightpanda https://github.com/lightpanda-io/browser/releases/download/1.0.10/lightpanda-x86_64-linux \
 && chmod +x /usr/local/bin/lightpanda
COPY app.py web_quality.py autonomous_loop.py ast_intel.py domain_skills.py universal_agent.py universal_preview.py vision_engine.py browser_qa.py site_cloner.py self_learning.py cyber_shield.py streaming_sre.py nova_support.py nova_delivery.py nova_context.py nova_quality.py ./

RUN groupadd -g ${CREW_GID} crew && \
    useradd -m -u ${CREW_UID} -g ${CREW_GID} crew && \
    chown -R crew:crew /app

USER crew
EXPOSE 8100
CMD ["/app/.venv/bin/uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8100"]
