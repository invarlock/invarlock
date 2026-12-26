"""Filesystem owners release resources when acquisition or cleanup fails."""

from __future__ import annotations

import errno
import hashlib
import io
import os
from functools import partial
from pathlib import Path

import pytest

from examples import generate_keys
from examples.integrations import modelkit_handoff, trust_material
from examples.qualification import k2_campaign
from tests._support_scripts import load_script


def _assert_closed(descriptors):
    leaked = []
    for descriptor in descriptors:
        try:
            os.fstat(descriptor)
        except OSError as exc:
            assert exc.errno == errno.EBADF
        else:
            leaked.append(descriptor)
            os.close(descriptor)
    assert not leaked, "file descriptors were leaked"


@pytest.mark.parametrize(
    "reader",
    [
        "native",
        "snapshot",
        "blob",
        "inventory",
        "key",
    ],
)
def test_stream_creation_failure_releases_owned_descriptor(
    tmp_path, monkeypatch, reader
):
    source = tmp_path / "source"
    source.write_bytes(b"input")
    opened = []
    error = OSError(errno.EMFILE, "cannot create stream")

    def fail_fdopen(descriptor, *args, **kwargs):
        opened.append(descriptor)
        raise error

    if reader == "native":
        native = load_script(
            "native_cleanup",
            Path(__file__).resolve().parents[2]
            / "examples/captured-results/native_handoff.py",
        )
        action = partial(native.read, source)
    elif reader == "snapshot":
        action = partial(
            k2_campaign.measure_snapshot,
            tmp_path,
            [{"path": "source", "size_bytes": 5, "sha256": "", "git_blob": ""}],
        )
    elif reader == "blob":
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        source.rename(tmp_path / digest)
        action = partial(
            modelkit_handoff._blob,
            tmp_path,
            "sha256:" + digest,
            io.BytesIO(),
            maximum=100,
        )
    elif reader == "inventory":
        action = partial(
            modelkit_handoff._inventory, tmp_path, modelkit_handoff.Limits()
        )
    else:
        action = partial(generate_keys._write_key, tmp_path / "key.pem")
    monkeypatch.setattr(os, "fdopen", fail_fdopen)
    with pytest.raises(OSError) as failure:
        action()
    assert failure.value is error
    assert opened
    _assert_closed(opened)
    assert not (tmp_path / "key.pem").exists()


def test_traversal_closes_new_child_when_previous_parent_close_fails(
    tmp_path, monkeypatch
):
    source = tmp_path / "source"
    source.write_bytes(b"input")
    original_open, original_close = os.open, os.close
    live = set()
    error = OSError(errno.EIO, "parent close failed")
    failed = False

    def track_open(*args, **kwargs):
        descriptor = original_open(*args, **kwargs)
        live.add(descriptor)
        return descriptor

    def fail_first_close(descriptor):
        nonlocal failed
        original_close(descriptor)
        live.discard(descriptor)
        if not failed:
            failed = True
            raise error

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", track_open)
        patch.setattr(os, "close", fail_first_close)
        with pytest.raises((OSError, ValueError)):
            trust_material.read_external_file(source, label="source")
    assert failed
    _assert_closed(live)


def test_trust_root_cleanup_continues_after_policy_directory_close_error(
    tmp_path, monkeypatch
):
    transaction = tmp_path / "transaction"
    transaction.mkdir()
    original_open, original_close = os.open, os.close
    live = set()
    policy_descriptor = None
    error = OSError(errno.EIO, "policy directory close failed")

    def track_open(name, *args, **kwargs):
        nonlocal policy_descriptor
        descriptor = original_open(name, *args, **kwargs)
        live.add(descriptor)
        if name == "policy":
            policy_descriptor = descriptor
        return descriptor

    def fail_policy_close(descriptor):
        original_close(descriptor)
        live.discard(descriptor)
        if descriptor == policy_descriptor:
            raise error

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", track_open)
        patch.setattr(os, "close", fail_policy_close)
        with pytest.raises(OSError) as failure:
            trust_material.create_trust_material(
                transaction_root=transaction,
                evidence_key=tmp_path / "signer.pem",
                verifier_key_bytes=b"key",
                evidence_fingerprint="evidence",
                verifier_fingerprint="verifier",
                trust_root=tmp_path / "trust",
                policy_bytes=b"{}\n",
                verifier_identity="recipient",
                anchors={},
            )
    assert failure.value is error
    _assert_closed(live)
