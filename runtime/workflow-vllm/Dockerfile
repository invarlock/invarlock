# Build with an approved, locally materialized vLLM image and one candidate wheel.
ARG BASE
FROM $BASE
ARG WHEEL_SHA256
COPY *.whl /candidate/
RUN test "$(ls /candidate/*.whl | wc -l)" = 1 && \
    echo "$WHEEL_SHA256  $(ls /candidate/*.whl)" | sha256sum -c - && \
    python3 -m pip install --no-index --no-deps --force-reinstall /candidate/*.whl && \
    python3 -c "import invarlock.workflows, vllm" && \
    echo "sha256:$WHEEL_SHA256" > /candidate.sha256
USER 65532:65532
ENTRYPOINT ["python3","-I","-m","invarlock.runtime_providers.vllm_offline"]
