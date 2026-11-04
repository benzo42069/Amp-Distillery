# Distill GPU worker: PyTorch with CUDA, plus the prebuilt Rust NAM renderer.
# No teacher models are baked in: .dockerignore only lets distill/ and the renderer
# source into the build, so the repo's amp packs never reach the image.
#
#   docker build -t distill-worker .
#   docker run --gpus all distill-worker               # runs the benchmark, then idles
#
# CUDA 12.8 covers everything from T4/A4000 up to Blackwell cards (RTX 50xx, B200).
ARG BASE=pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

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
# torch comes with the base image; numpy is the only other dependency.
RUN pip install --no-cache-dir "numpy>=1.26"
COPY --from=renderer /src/qualification/runner/target/release/nam-qualification /usr/local/bin/nam-qualification
ENV DISTILL_RUNNER=/usr/local/bin/nam-qualification PYTHONUNBUFFERED=1
COPY distill distill
# For now the container runs the benchmark, prints the table to the pod's logs, then
# stays up so the logs remain readable (stop the pod when done). The serverless job
# handler will replace this.
CMD ["sh", "-c", "python -m distill bench --out /app/bench-output; echo 'Benchmark finished. Stop the pod.'; sleep infinity"]
