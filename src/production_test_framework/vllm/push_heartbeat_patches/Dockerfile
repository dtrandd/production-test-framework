# BASE, a vLLM image, with the NIXL push heartbeat patch for its vLLM version applied. Fails for a
# version with no patch here. An image already patched is left as it is.
ARG BASE=vllm/vllm-openai:v0.34.0
FROM ${BASE}
COPY vllm-*-push-heartbeat.patch /tmp/push-heartbeat/
RUN cd "$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')" \
    && version="$(python3 -c 'import vllm; print(vllm.__version__)')" \
    && patch="/tmp/push-heartbeat/vllm-${version}-push-heartbeat.patch" \
    && if [ ! -f "$patch" ]; then \
         echo "No NIXL push heartbeat patch for vLLM ${version}: have $(ls /tmp/push-heartbeat)" >&2; exit 1; \
       fi \
    && if ! patch -p1 -R -s -f --dry-run < "$patch" > /dev/null 2>&1; then patch -p1 < "$patch"; fi \
    && rm -r /tmp/push-heartbeat
