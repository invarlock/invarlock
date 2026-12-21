#!/usr/bin/env python3
"""Record container builds and simulate image inspection without an engine."""

import json
import os
import pathlib
import sys


def _inspect(image: str) -> None:
    if os.environ.get("FAKE_INSPECT_EXIT") or image == os.environ.get(
        "FAKE_INSPECT_EXIT_IMAGE"
    ):
        print("inspection failed", file=sys.stderr)
        raise SystemExit(int(os.environ.get("FAKE_INSPECT_EXIT", "17")))
    output_image = os.environ.get("FAKE_OUTPUT_IMAGE", "candidate:local")
    commit = os.environ["FAKE_SOURCE_COMMIT"]
    digest = os.environ["FAKE_SOURCE_DIGEST"]
    base_layer = "sha256:" + "a" * 64
    layers = [base_layer]
    identity = "sha256:" + "a" * 64
    if image == output_image:
        identity = os.environ.get("FAKE_INSPECT_IMAGE_ID", os.environ["FAKE_IMAGE_ID"])
        layers.append("sha256:" + "c" * 64)
        if os.environ.get("FAKE_FINAL_BASE_MISMATCH"):
            layers[0] = "sha256:" + "b" * 64
    if image == os.environ.get("FAKE_MISMATCH_IMAGE"):
        commit = "0" * 40
    payload = {
        "Config": {
            "Labels": {
                "org.opencontainers.image.revision": commit,
                "dev.invarlock.source-bundle-sha256": digest,
            }
        },
        "RootFS": {"Layers": layers},
    }
    if not os.environ.get("FAKE_OMIT_INSPECT_IMAGE_ID"):
        payload["Id"] = identity
    if image == output_image and os.environ.get("FAKE_CONTAINERD_IMAGE_ID"):
        manifest = os.environ["FAKE_CONTAINERD_IMAGE_ID"]
        payload["Id"] = manifest
        payload["Descriptor"] = {
            "digest": manifest,
            "annotations": {"config.digest": os.environ["FAKE_IMAGE_ID"]},
        }
    print(json.dumps([payload]))


def _build(arguments: list[str]) -> None:
    if "FAKE_OBSERVED_DOCKERFILE" in os.environ:
        selected = pathlib.Path(arguments[arguments.index("--file") + 1])
        pathlib.Path(os.environ["FAKE_OBSERVED_DOCKERFILE"]).write_bytes(
            selected.read_bytes()
        )
    pathlib.Path(os.environ["FAKE_CONTEXT"]).write_bytes(sys.stdin.buffer.read())
    pathlib.Path(os.environ["FAKE_ARGUMENTS"]).write_text(
        json.dumps(arguments), encoding="utf-8"
    )
    image_identity = os.environ.get("FAKE_IMAGE_ID", "sha256:" + "c" * 64)
    pathlib.Path(arguments[arguments.index("--iidfile") + 1]).write_text(
        image_identity, encoding="ascii"
    )
    raise SystemExit(int(os.environ.get("FAKE_BUILD_EXIT", "0")))


def main() -> None:
    arguments = sys.argv[1:]
    calls = os.environ.get("FAKE_CALLS")
    if calls:
        with pathlib.Path(calls).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(arguments) + "\n")
    if arguments[:2] == ["image", "inspect"]:
        _inspect(arguments[2])
    elif arguments and arguments[0] == "build":
        _build(arguments)
    else:
        raise SystemExit(91)


if __name__ == "__main__":
    main()
