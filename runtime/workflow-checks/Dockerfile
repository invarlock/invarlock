# Use locally approved digest-pinned Debian images for every stage.
ARG NODE
ARG GO
ARG PYTHON
FROM $NODE AS node
FROM $GO AS go
FROM $PYTHON
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=go /usr/local/go /usr/local/go
# Prebuild the standard library for single functions and JSON project drivers.
# Each invocation gets a private copy.
RUN CGO_ENABLED=0 GOCACHE=/opt/go-cache GOPROXY=off GOSUMDB=off GOTOOLCHAIN=local /usr/local/go/bin/go build fmt encoding/json
COPY --chmod=0444 runner.py /runner.py
COPY --chmod=0444 project.py /project.py
USER 65532:65532
WORKDIR /tmp
ENTRYPOINT ["/usr/local/bin/python","-I","/runner.py"]
