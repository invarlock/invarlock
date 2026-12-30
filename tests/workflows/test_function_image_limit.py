"""Exercise byte limits inside the approved offline function image."""

import os
import re

import pytest

from invarlock.workflows import software


def _increment(suffix=""):
    # The final digit of the unpadded function must reach the interpreter.
    comment = "# 単位 ".encode()
    body = ("\ndef solve(x): return x + 1" + suffix).encode()
    return comment.ljust(65536 - len(body), b"x") + body


@pytest.mark.manual
def test_isolated_function_image_utf8_boundary(monkeypatch):
    image = os.getenv("INVARLOCK_FUNCTION_IMAGE")
    if not image:
        pytest.skip("requires an approved local function runner image")
    assert re.fullmatch(r"(?:[a-z0-9][a-z0-9._/-]{0,150}@)?sha256:[0-9a-f]{64}", image)

    # Observe the real container exit before the wrapper translates failures.
    # A generic Docker error or a decoding failure must not satisfy the test.
    exchange = software.communicate_bounded
    observed = []

    def record(process, **options):
        result = exchange(process, **options)
        observed.append((len(options["input_bytes"]), result[0], result[1]))
        return result

    monkeypatch.setattr(software, "communicate_bounded", record)
    valid = _increment()
    assert software._run(image, "python", valid.decode(), 17) == {
        "status": "observed",
        "value": 18,
    }
    assert observed == [(65536, 0, b"18\n")]

    # The host must decline both oversized sources without launching a worker.
    # Exercise the image separately through the same isolated Docker wrapper.
    # An older image accepts the first payload and splits the last code point
    # of the second payload when it reads just one byte past the limit.
    for size, payload in (
        (65537, valid + b"\n"),
        (65538, _increment(" #") + "é".encode()),
    ):
        assert len(payload) == size
        prior = len(observed)
        with pytest.raises(ValueError, match="65536 UTF-8 bytes"):
            software._run(image, "python", payload.decode(), 17)
        assert len(observed) == prior
        with pytest.raises(ValueError, match="isolated worker infrastructure failure"):
            software._isolated(image, "python", payload, x=17)
        assert observed[prior:] == [(size, 44, b"")]
