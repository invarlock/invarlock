"""Resume preserves prior capture and rejects unsafe or changed workspaces."""

import base64
import json
from unittest.mock import Mock

import pytest

from invarlock.evidence_pack_contract import RuntimeSideEvidence
from invarlock.judge_measurements import native_capture
from invarlock.judge_measurements import native_workflow as workflow
from tests.judge_measurements._support_native import native as native


def test_lock_excludes_second_writer_and_detects_replacement(tmp_path):
    path = tmp_path / "workspace"
    with pytest.raises(workflow.JudgeWorkflowError, match="lock changed"):
        with workflow.locked_workspace(path) as unchanged:
            with pytest.raises(workflow.JudgeWorkflowError, match="another evaluation"):
                with workflow.locked_workspace(path):
                    pytest.fail("second workspace acquired")
            (path / ".evaluation.lock").unlink()
            unchanged()


def test_private_workspace_and_no_symlink_ancestry(tmp_path):
    public = tmp_path / "public"
    public.mkdir(mode=0o755)
    with pytest.raises(workflow.JudgeWorkflowError, match="private"):
        with workflow.locked_workspace(public):
            pass
    link = tmp_path / "link"
    link.symlink_to(public, target_is_directory=True)
    with pytest.raises(OSError):
        with workflow.locked_workspace(link):
            pass


def test_identity_is_compact_and_rejects_any_changed_decision(tmp_path):
    path = tmp_path / "identity.json"
    value = {"large": "a" * (5 * 1024 * 1024)}
    workflow._retain_identity(path, value)
    assert path.stat().st_size < 1024
    workflow._retain_identity(path, value)
    with pytest.raises(workflow.JudgeWorkflowError, match="different frozen request"):
        workflow._retain_identity(path, {"large": "different"})


def test_ambiguous_capture_is_never_reexecuted(native, monkeypatch):
    _, kwargs = native
    calls = []

    def interrupted():
        calls.append(1)
        raise RuntimeError("runtime stopped after admission")

    with pytest.raises(RuntimeError, match="stopped"):
        workflow.evaluate_native_judge(**kwargs, capture=interrupted)
    with pytest.raises(
        workflow.JudgeWorkflowError, match="Previous native answer capture"
    ):
        workflow.evaluate_native_judge(**kwargs, capture=interrupted)
    assert calls == [1]
    assert not kwargs["request"].output.evidence.exists()


def test_partial_collection_resumes_without_regenerating_answers(native, monkeypatch):
    frozen, kwargs = native
    captures = []
    runs = []

    def capture():
        captures.append(1)
        return tuple(
            RuntimeSideEvidence(
                **{
                    name: base64.b64decode(value)
                    for name, value in frozen[side].items()
                }
            )
            for side in ("baseline", "subject")
        )

    def timed_out(**kwargs):
        runs.append((kwargs["baseline_run"], kwargs["subject_run"]))
        kwargs["status"]["stop_reason"] = "deadline"
        return {"trials": [{"attempts": []}]}

    monkeypatch.setattr(workflow, "collect_frozen", timed_out)

    def attempt():
        with pytest.raises(workflow.JudgeWorkflowError) as error:
            workflow.evaluate_native_judge(**kwargs, capture=capture)
        assert error.value.payload["resumable"]

    attempt()
    validate = Mock(wraps=native_capture.validate_native_capture)
    monkeypatch.setattr(native_capture, "validate_native_capture", validate)
    attempt()
    assert validate.call_count == 1
    assert validate.call_args.args == (frozen,)
    assert len(runs) == 2 and runs[0] == runs[1]
    assert captures == [1]
    assert not kwargs["request"].output.evidence.exists()
    kwargs["expected_runtime_digests"]["subject"] = "sha256:" + "f" * 64
    with pytest.raises(workflow.JudgeWorkflowError, match="different frozen request"):
        workflow.evaluate_native_judge(**kwargs, capture=capture)


def test_malformed_retained_capture_is_controlled_error(native, monkeypatch):
    _, kwargs = native
    path = kwargs["request"].comparison.judge.workspace
    path.mkdir(mode=0o700)
    (path / "native_capture.json").write_text(json.dumps({}))
    with pytest.raises(ValueError, match="exactly the defined fields"):
        workflow.evaluate_native_judge(
            **kwargs, capture=lambda: pytest.fail("unexpected recapture")
        )


def test_resume_rejects_corrupt_side_before_request_mismatch(native, monkeypatch):
    frozen, kwargs = native
    workspace = kwargs["request"].comparison.judge.workspace
    workspace.mkdir(mode=0o700)
    frozen["subject"]["provider_receipt"] = "invalid!"
    (workspace / "native_capture.json").write_text(json.dumps(frozen))
    kwargs["normalized_request"] = {}
    monkeypatch.setattr(
        workflow, "collect_frozen", lambda **_: pytest.fail("unexpected collection")
    )

    with pytest.raises(
        ValueError, match="subject provider_receipt is not valid base64"
    ):
        workflow.evaluate_native_judge(
            **kwargs, capture=lambda: pytest.fail("unexpected recapture")
        )
