FROM ghcr.io/astral-sh/uv:0.13.12@sha256:9a080616fc96583cc7014041433121eec66b0e00d255a25b4d9ba81397716fbb AS uv
FROM node:24-trixie-slim@sha256:83079001d4ca6bf276035aa1c7b819b9542fc87a858a4fdc52ccc014bbf92143 AS node

FROM python:3.14-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604 AS base
RUN apt-get update \
    && apt-get install -y --no-install-recommends fd-find git ripgrep \
    && rm -rf /var/lib/apt/lists/*

FROM base AS builder
ARG SAGENT_VERSION=0.0.0+docker
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --no-install-project
COPY .gitignore LICENSE ./
COPY sagent/ ./sagent/
# The build context has no .git, so hatch-vcs takes the version from here.
RUN SETUPTOOLS_SCM_PRETEND_VERSION=$SAGENT_VERSION \
    uv sync --frozen --no-default-groups --no-editable

FROM base AS runtime-base
# WebFetch's browser transport and WebBrowser drive this Chromium. Docker's default
# seccomp profile denies the namespaces its sandbox needs, so the container is the
# boundary; without --no-sandbox Chromium refuses to start.
RUN apt-get update \
    && apt-get install -y --no-install-recommends chromium \
    && rm -rf /var/lib/apt/lists/* \
    && echo 'export CHROMIUM_FLAGS="$CHROMIUM_FLAGS --no-sandbox"' > /etc/chromium.d/no-sandbox
RUN groupadd --gid 1000 sagent \
    && useradd --uid 1000 --gid sagent --home-dir /var/lib/sagent/home --no-create-home sagent \
    && install -d -m 0700 -o sagent -g sagent /var/lib/sagent/home \
    && install -d -o sagent -g sagent /workspace
COPY --from=uv /uv /uvx /usr/local/bin/
COPY --from=builder /app/.venv/ /app/.venv/
ENV HOME=/var/lib/sagent/home \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
WORKDIR /workspace
USER sagent
ENTRYPOINT ["sagent"]

FROM runtime-base AS with-node
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libatomic1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules/npm/ /usr/local/lib/node_modules/npm/
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx
USER sagent

FROM runtime-base AS runtime
