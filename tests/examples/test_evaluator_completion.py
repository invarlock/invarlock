"""Both evaluator bridges isolate caller-owned trust before reading keys."""

from pathlib import Path

import pytest

from examples.integrations.evaluator_transaction import transaction
from tests._support_scripts import load_script

_HARNESS = (
    Path(__file__).resolve().parents[2]
    / "examples/integrations/lm-evaluation-harness/example.py"
)


@pytest.mark.parametrize("bridge", ["evaluator", "harness"])
@pytest.mark.parametrize(
    "target, message",
    [
        ("linked_attestation", "build attestation must not be a symlink"),
        ("build_attestation", "build attestation must remain outside"),
        ("trust_root", "trust root must remain outside"),
        ("evidence_signing_key", "evidence signing key must remain outside"),
        ("verifier_signing_key", "verifier signing key must remain outside"),
        ("builder_public_key", "builder public key must remain outside"),
    ],
)
def test_trust_paths_rejected_before_reading_keys(tmp_path, bridge, target, message):
    root = tmp_path / "transaction"
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    module = (
        transaction
        if bridge == "evaluator"
        else load_script("lm_eval_example", _HARNESS)
    )
    paths = {
        "evidence_signing_key": tmp_path / "evidence.pem",
        "verifier_signing_key": tmp_path / "verifier.pem",
        "builder_public_key": tmp_path / "builder.pub",
        "trust_root": tmp_path / "trust",
        "build_attestation": tmp_path / "attestation.json",
    }
    if target == "linked_attestation":
        paths["build_attestation"].symlink_to(root / "attestation.json")
    else:
        paths[target] = root / paths[target].name

    with pytest.raises(module.BridgeError, match=message):
        module.complete(
            root,
            prepared,
            "sha256:" + "1" * 64,
            source_commit="2" * 40,
            base_image_id="sha256:" + "3" * 64,
            **paths,
            **({"selected": "inspect-ai"} if bridge == "evaluator" else {}),
        )

    assert not root.exists()
    assert not paths["trust_root"].exists()
