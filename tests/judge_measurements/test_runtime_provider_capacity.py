"""Collection admission must reserve the exact embedded JSON size."""

import pytest

from invarlock.judge_measurements import runtime_provider as runtime
from invarlock.judge_measurements._retained import RetainedTrials
from invarlock.judge_measurements.contracts import canonical_payload
from tests.judge_measurements.support import _plan


def test_each_admission_matches_full_serialization_including_count_rollovers():
    plan = _plan()
    plan["schedule"]["expected_trials"] = 14
    digest = "a" * 64
    retained = RetainedTrials(
        plan, digest, profile=runtime.RUNTIME_PROVIDER_SOURCE_FORMAT, cached=[]
    )
    for i in range(12):
        trial = {
            "status": "incomplete" if i == 1 else "complete",
            "attempts": [{"source": {"source_id": f"résultat-{i}"}}],
        }
        source = {"trials": [trial], "text": 'quoted "line"\n雪\\' * (i + 1)}
        retained.append(source, canonical_payload(source))
        expected = {
            **retained.result,
            "completeness": {
                "status": "incomplete",
                "expected_trials": 14,
                "recorded_trials": i + 1,
                "completed_trials": i + 1 - int(i >= 1),
            },
        }
        assert retained.encoded_size(incomplete=True) == len(
            canonical_payload(expected)
        )
        assert retained.encoded_size() == len(canonical_payload(retained.result))


def test_oversized_result_leaves_admission_without_a_checkpoint(tmp_path, monkeypatch):
    options = runtime.RuntimeProviderJudgeOptions(checkpoint_directory=tmp_path)
    runtime._admit_trial(options, 0, 0)
    monkeypatch.setattr(runtime, "_SOURCE_MAX_BYTES", 8)
    with pytest.raises(runtime.RuntimeProviderJudgeError, match="exceeds 8 bytes"):
        runtime._retain_trial(options, 0, {"trials": []})
    assert (tmp_path / "admission-000001.json").is_file()
    assert not (tmp_path / "result-000001.json").exists()
