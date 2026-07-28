# syntax=docker/dockerfile:1

# GPU userspace libs matching this project's declared requirement
# (pixi.toml's [system-requirements] cuda = "12.8"). Only needs to be
# compatible with the *host's* NVIDIA driver via nvidia-container-toolkit --
# pixi installs its own CUDA-toolchain packages (cuda-nvcc, tensorrt, torch's
# cu128 wheels, ...) on top of this, so a full CUDA "devel" image isn't
# required, just the base runtime libs.
FROM nvidia/cuda:12.8.0-base-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates git ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PIXI_HOME=/opt/pixi
ENV PATH="${PIXI_HOME}/bin:${PATH}"
RUN curl -fsSL https://pixi.sh/install.sh | bash

WORKDIR /app

# Package installation defaults to reflink/copy-on-write ("ref link") cloning
# into the env, which some overlay/network filesystems either don't support
# or support inconsistently (observed: EAGAIN on one file, EINVAL on
# another, both under pixi's own install-into-env step as well as uv's
# PyPI build-isolation step). Forcing plain copies avoids both.
ENV PIXI_NO_REF_LINKS=true
ENV UV_LINK_MODE=copy

# Manifests first so `pixi install` layers stay cached across source-only
# changes; `avtr1-renderer` is installed editable from the repo root though,
# so pixi still needs the rest of the source before it can resolve either
# environment -- the full `COPY . .` right after is unavoidable here.
COPY pixi.toml pixi.lock pyproject.toml ./
COPY . .

# `streamer` runs the WebRTC/FastAPI demo server and orchestrates the
# renderer as a subprocess (scripts/run_local_stream.py, invoked here via the
# `interactive-demo` task) using `pixi run -e default` -- "default" is pixi's
# implicit environment made up of just the top-level (unfeatured)
# dependencies, which is a *smaller, separate* set of packages than the
# `renderer` named environment (default + the "dev"/"build" features used for
# TensorRT-engine building). Both must be pre-installed here, or `pixi run`
# falls back to installing (or, worse, building from source) "default" the
# first time the container actually starts the renderer.
RUN pixi install -e default && pixi install -e renderer && pixi install -e streamer

# Model weights and compiled TensorRT engines ($AVTR1_LOCAL_STORAGE, defaults
# to <repo root>/artifacts) are NOT baked into the image -- they're
# GPU-specific and expensive to rebuild, so docker-compose.yml bind-mounts a
# host directory over /app/artifacts instead. On a directory that isn't
# already populated, run once per machine before `docker compose up`:
#   docker compose run --rm avatar pixi run download
#   docker compose run --rm avatar pixi run build-trt-engines
# See README.md's Docker section.

EXPOSE 7860

CMD ["pixi", "run", "-e", "streamer", "interactive-demo"]
