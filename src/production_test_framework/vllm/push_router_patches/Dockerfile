# BASE, a vllm-router image, with its binary rebuilt from vllm-project/router at REF with the
# NIXL learning-turn patch for REF: the router learns a prefill's transfer mode from one request
# before sending it more, so NIXL push never mixes sequential and concurrent requests.
ARG BASE=vllm/vllm-router:v0.1.17
FROM rustlang/rust:nightly-bookworm AS build
ARG REF=v0.1.17
RUN apt-get update && apt-get install -y --no-install-recommends build-essential pkg-config libssl-dev git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /router
RUN git clone --quiet --depth 1 --branch "${REF}" https://github.com/vllm-project/router.git .
COPY vllm-router-*-nixl-learning-turn.patch /tmp/patches/
RUN patch="/tmp/patches/vllm-router-${REF}-nixl-learning-turn.patch" \
    && if [ ! -f "$patch" ]; then \
         echo "No NIXL learning-turn patch for vllm-router ${REF}: have $(ls /tmp/patches)" >&2; exit 1; \
       fi \
    && git apply "$patch" \
    && cargo build --release

FROM ${BASE}
COPY --from=build /router/target/release/vllm-router /usr/local/bin/vllm-router
