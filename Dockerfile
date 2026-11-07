# Distill GPU worker: PyTorch with CUDA, plus the prebuilt Rust NAM renderer.
# No teacher models are baked in: .dockerignore only lets distill/ and the renderer
# source into the build, so the repo's amp packs never reach the image.
#
#   docker build -t distill-worker .
#   docker run --gpus all -e DISTILL_API_URL=... distill-worker     # RunPod Serverless worker
#   docker run --gpus all distill-worker python -m distill bench    # benchmark instead
#
# CUDA 12.8 covers everything from T4/A4000 up to Blackwell cards (RTX 50xx, B200).
# Pinned by digest as well as tag, so a re-pushed tag can't change the worker under us.
ARG BASE=pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime@sha256:c16f4c749e2d9e96878875cdf6cc45cddda1d1a36fddd371dd6f2360f1b6e2a2

# Build the renderer on the same base image, so the binary links against the same glibc.
FROM ${BASE} AS renderer
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates build-essential \
 && rm -rf /var/lib/apt/lists/*
# rust-toolchain.toml in qualification/runner pins the exact compiler; rustup fetches it.
RUN curl -sSfL https://sh.rustup.rs -o /tmp/rustup.sh \
 && sh /tmp/rustup.sh -y --profile minimal --default-toolchain none && rm /tmp/rustup.sh
ENV PATH=/root/.cargo/bin:$PATH
WORKDIR /src
COPY qualification/pinned-core qualification/pinned-core
COPY qualification/runner qualification/runner
RUN cd qualification/runner && cargo build --release --locked

FROM ${BASE}
WORKDIR /app
# torch comes with the base image; numpy and the RunPod SDK (and what they need) are locked here.
COPY distill/worker-requirements.txt /tmp/worker-requirements.txt
RUN pip install --no-cache-dir -r /tmp/worker-requirements.txt && pip check
COPY --from=renderer /src/qualification/runner/target/release/nam-qualification /usr/local/bin/nam-qualification
# Jobs and the render cache live on the container's local disk; the cache survives while
# the worker stays warm. DISTILL_API_URL (the API's base URL) is set on the endpoint.
ENV DISTILL_RUNNER=/usr/local/bin/nam-qualification PYTHONUNBUFFERED=1 \
    DISTILL_SCRATCH=/tmp/distill DISTILL_CACHE=/tmp/distill/cache
COPY distill distill
# One job at a time: the RunPod handler downloads, trains, uploads, reports (distill/worker.py).
CMD ["python", "-m", "distill", "worker"]
