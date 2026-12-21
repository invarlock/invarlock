from __future__ import annotations

from invarlock.evaluation_oci import OciEvaluationLaunch, OciSideLaunch

_BASELINE_DIGEST = "sha256:" + "a" * 64
_SUBJECT_DIGEST = "sha256:" + "b" * 64


def _launch() -> OciEvaluationLaunch:
    return OciEvaluationLaunch(
        engine="docker",
        baseline=OciSideLaunch(
            image_ref=f"registry.example/hf@{_BASELINE_DIGEST}",
            image_digest=_BASELINE_DIGEST,
            device="cpu",
        ),
        subject=OciSideLaunch(
            image_ref=f"registry.example/trt@{_SUBJECT_DIGEST}",
            image_digest=_SUBJECT_DIGEST,
            device="cuda:3",
        ),
    )
