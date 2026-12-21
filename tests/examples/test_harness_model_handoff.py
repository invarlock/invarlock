"""Recipient handoff rejects substituted facts using synthetic bounded captures."""

import copy
import json
from operator import setitem

import pytest

from invarlock.engine import case_set_digest, freeze_case_set, load_run, run_digest
from tests.examples._support_handoff import ROOT, module

CAPTURE_SCRIPT = ROOT / "examples/captured-results/harness_model_comparison.py"


@pytest.fixture
def material(tmp_path):
    handoff, capture = module(), module(CAPTURE_SCRIPT)
    cases = [
        {
            "id": f"case-{i:04}",
            "input": f"Prompt {i}",
            "expected": " answer",
            "metadata": {
                "source_id": str(i),
                "source_sha256": handoff.object_digest(i),
            },
        }
        for i in range(400)
    ]
    models = {}
    for role, (name, revision) in handoff.MODELS.items():
        files = [
            {"path": path, "byte_size": 1, "sha256": handoff.object_digest(role + path)}
            for path in ("config.json", "model.safetensors", "tokenizer.json")
        ]
        models[role] = {
            "id": name,
            "revision": revision,
            "files": files,
            "artifact_digest": handoff.object_digest(files),
            "tokenizer_digest": handoff.object_digest(files[-1:]),
        }
    configuration = copy.deepcopy(capture.CONFIGURATION)
    policy = {
        "format": "invarlock/comparison-policy-v1",
        "expected_case_set_digest": case_set_digest(freeze_case_set(cases)),
        "metrics": [
            {
                "name": "reference_nll",
                "kind": "normalized_nll_per_utf8_byte",
                "configuration": {
                    "configuration_digest": handoff.object_digest(configuration),
                    "baseline_tokenizer_digest": models["baseline"]["tokenizer_digest"],
                    "subject_tokenizer_digest": models["subject"]["tokenizer_digest"],
                },
                "direction": "lower",
                "unit": "nats_per_utf8_byte",
                "aggregation": "mean",
                "minimum_count": 400,
                "ratio_max": 1.05,
                "maximum_interval_width": 0.1,
            }
        ],
        "slices": [],
    }
    protocol = {
        "format": "invarlock/harness-model-comparison-v1",
        "models": models,
        "source": handoff.SOURCE,
        "cases": cases,
        "configuration": configuration,
        "policy": policy,
        "dataset": {"name": "synthetic handoff fixture"},
        "source_implementations": capture.UPSTREAM_HASHES,
        "capture_script_sha256": handoff.digest(CAPTURE_SCRIPT.read_bytes()),
    }
    protocol_pin = handoff.object_digest(protocol)
    source_facts = [
        {
            "path": name.replace(".", "/") + ".py",
            "byte_size": 1,
            "sha256": "sha256:" + capture.UPSTREAM_HASHES[name]
            if name in capture.UPSTREAM_HASHES
            else handoff.object_digest(name),
        }
        for name in sorted(handoff.IMPLEMENTATIONS | handoff.RUNTIME_IMPLEMENTATIONS)
    ]
    directory = tmp_path / "capture"
    directory.mkdir()
    pins = {}
    for role in models:
        side = directory / role
        side.mkdir()
        tokenizations = [
            {
                "context_token_ids": [1],
                "continuation_token_ids": [2],
                "joined_token_ids": [1, 2],
                "decoded_context": case["input"],
                "decoded_joined": case["input"] + case["expected"],
                "decoded_continuation": case["expected"],
            }
            for case in cases
        ]
        records = [
            capture.capture_record(
                case,
                (-2.5, True),
                tokens,
                models[role],
                handoff.object_digest(configuration),
                index,
            )
            for index, (case, tokens) in enumerate(
                zip(cases, tokenizations, strict=True)
            )
        ]
        manifest = {
            "format": "invarlock/harness-model-comparison-manifest-v1",
            "protocol_sha256": protocol_pin,
            "role": role,
            "source": handoff.SOURCE,
            "model": models[role],
            "configuration": configuration,
            "configuration_digest": handoff.object_digest(configuration),
            "source_implementations": source_facts,
            "packages": {
                name: "0.4.12" if name == "lm-eval" else "1"
                for name in handoff.PACKAGES
            },
            "capture_script_sha256": protocol["capture_script_sha256"],
        }
        raw = {
            "format": "invarlock/harness-model-comparison-results-v1",
            "source": handoff.SOURCE,
            "protocol_sha256": protocol_pin,
            "role": role,
            "records": records,
            "metadata": {
                "status": "complete",
                "harness_loglikelihood_call_count": 400,
                "case_count": 400,
                "timings": {
                    "wall_seconds": 10,
                    "started_unix_ns": 1,
                    "finished_unix_ns": 2,
                },
            },
        }
        for name, value in (
            ("protocol", protocol),
            ("manifest", manifest),
            ("tokenizations", tokenizations),
            ("raw-results", raw),
        ):
            (side / f"{name}.json").write_bytes(handoff.canonical_json_bytes(value))
        pins[role] = handoff.object_digest(raw)
    return handoff, directory, tmp_path / "project", protocol_pin, pins


def project(material):
    handoff, capture, output, protocol, pins = material
    return handoff.project_capture(
        capture, output, protocol, pins["baseline"], pins["subject"]
    )


def change(material, name, mutate, role="baseline", repin=True):
    handoff, capture, _, _, pins = material
    path = capture / role / f"{name}.json"
    value = json.loads(path.read_bytes())
    mutate(value)
    path.write_bytes(handoff.canonical_json_bytes(value))
    if name == "raw-results" and repin:
        pins[role] = handoff.digest(path.read_bytes())


def test_public_sdk_handoff_preserves_frozen_policy_schedule_and_raw_source_pins(
    material,
):
    handoff, capture, output, protocol_pin, pins = material
    result = project(material)
    expected_files = {
        "protocol.json",
        "policy.json",
        "baseline.json",
        "subject.json",
        "request.yaml",
        "anchors.json",
    }
    assert {p.name for p in output.iterdir()} == expected_files
    protocol = json.loads((output / "protocol.json").read_bytes())
    assert json.loads((output / "policy.json").read_bytes()) == protocol["policy"]
    for role in ("baseline", "subject"):
        run = load_run(output / f"{role}.json")
        assert run["source_digest"] == pins[role]
        assert result[f"{role}_run_digest"] == run_digest(run)
        assert [
            {key: row[key] for key in ("id", "input", "expected", "metadata")}
            for row in run["records"]
        ] == protocol["cases"]
        assert run["records"][0]["likelihood"]["logprob_sum"] == -2.5
    assert result["protocol_sha256"] == protocol_pin
    assert result["source_assurance"] == "captured_inputs"
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    with pytest.raises((ValueError, OSError)):
        project(material)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before
    assert not list(output.parent.glob(".harness-handoff-*"))


@pytest.mark.parametrize(
    "kind",
    [
        "protocol-pin",
        "baseline-pin",
        "subject-pin",
        "invalid-pin",
        "extra-root",
        "missing-role",
        "extra-role",
        "missing-file",
        "linked-file",
        "linked-role",
        "oversized",
        "duplicate-json",
    ],
)
def test_snapshot_and_independent_hash_failures_publish_nothing(
    material, kind, monkeypatch
):
    handoff, capture, output, protocol, pins = material
    if kind == "protocol-pin":
        material = handoff, capture, output, "sha256:" + "f" * 64, pins
    elif kind in {"baseline-pin", "subject-pin"}:
        pins[kind.split("-")[0]] = "sha256:" + "f" * 64
    elif kind == "invalid-pin":
        pins["baseline"] = "A" * 64
    elif kind == "extra-root":
        (capture / "extra").mkdir()
    elif kind == "missing-role":
        (capture / "subject").rename(capture.parent / "moved")
    elif kind == "extra-role":
        (capture / "baseline" / "extra.json").write_text("{}")
    elif kind == "missing-file":
        (capture / "baseline" / "tokenizations.json").unlink()
    elif kind == "linked-file":
        path = capture / "baseline" / "tokenizations.json"
        path.rename(capture.parent / "tokens.json")
        path.symlink_to(capture.parent / "tokens.json")
    elif kind == "linked-role":
        path = capture / "baseline"
        path.rename(capture.parent / "moved")
        path.symlink_to(capture.parent / "moved", target_is_directory=True)
    elif kind == "oversized":
        monkeypatch.setattr(handoff, "MAX_FILE_BYTES", 1)
    else:
        (capture / "baseline" / "manifest.json").write_text('{"format":1,"format":2}')
    with pytest.raises((ValueError, OSError)):
        project(material)
    assert not output.exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("format", "other"),
        ("source", {"name": "other", "version": "1"}),
        ("protocol_sha256", "sha256:" + "f" * 64),
        ("role", "subject"),
    ],
)
def test_raw_declarations_cannot_drift_even_with_reapproved_raw_hash(
    material, field, value
):
    change(material, "raw-results", lambda raw: raw.__setitem__(field, value))
    with pytest.raises(ValueError, match="raw source or protocol"):
        project(material)


def _record_fault(name, match, mutate):
    return pytest.param(
        "raw-results", lambda raw: mutate(raw["records"][0]), match, id=name
    )


def _harness_fault(name, match, **changes):
    return _record_fault(
        name, match, lambda row: row["context"]["harness"].update(changes)
    )


def _likelihood_fault(name, match="typed likelihood", **changes):
    return _record_fault(name, match, lambda row: row["likelihood"].update(changes))


def _token_fault(name, match, field, value):
    def mutate(tokens):
        tokens[0][field] = value

    return pytest.param("tokenizations", mutate, match, id=name)


@pytest.mark.parametrize(
    "document,mutate,match",
    [
        pytest.param(
            "raw-results",
            lambda raw: raw["records"].pop(),
            "missing or extra",
            id="missing",
        ),
        pytest.param(
            "raw-results",
            lambda raw: raw["records"].append(copy.deepcopy(raw["records"][0])),
            "missing or extra",
            id="extra",
        ),
        pytest.param(
            "raw-results",
            lambda raw: raw["records"].reverse(),
            "record order",
            id="order",
        ),
        _record_fault(
            "input",
            "record order",
            lambda row: row.update(input=row["input"] + "other"),
        ),
        _record_fault(
            "reference",
            "record order",
            lambda row: row.update(expected=row["expected"] + "other"),
        ),
        _record_fault(
            "metadata",
            "record order",
            lambda row: row["metadata"].update(source_id="other"),
        ),
        _record_fault(
            "model",
            "record model context",
            lambda row: row["context"].update(model_id="other"),
        ),
        _record_fault(
            "generated-output",
            "generated answer",
            lambda row: row.update(output="answer"),
        ),
        _likelihood_fault("logprob", logprob_sum=-3),
        _record_fault(
            "positive-logprob",
            "invalid native",
            lambda row: setitem(row["context"]["harness"]["result"], 0, 1),
        ),
        _record_fault(
            "huge-logprob",
            "invalid native",
            lambda row: setitem(row["context"]["harness"]["result"], 0, -(10**400)),
        ),
        _harness_fault("greedy-bool", "invalid native", is_greedy=1),
        _harness_fault("greedy-value", "invalid native", is_greedy=False),
        _likelihood_fault("token-count", token_count=2),
        _likelihood_fault("byte-count", "utf8_byte_count", utf8_byte_count=2),
        _likelihood_fault("config", configuration_digest="sha256:" + "f" * 64),
        _likelihood_fault("tokenizer", tokenizer_digest="sha256:" + "f" * 64),
        _harness_fault("index-bool", "request index", request_index=False),
        _harness_fault("input-bytes", "context byte count", input_utf8_byte_count=1),
        _harness_fault(
            "token-row-drift", "retained tokenization", joined_token_ids=[3, 4]
        ),
        _token_fault("decode-context", "round trip", "decoded_context", "changed"),
        _token_fault("decode-joined", "round trip", "decoded_joined", "changed"),
        _token_fault(
            "decode-continuation", "round trip", "decoded_continuation", "changed"
        ),
        _token_fault("token-prefix", "token boundary", "joined_token_ids", [7]),
        _token_fault("truncation", "token sequence", "joined_token_ids", [1] * 514),
        _token_fault("token-bool", "token sequence", "context_token_ids", [True]),
    ],
)
def test_record_likelihood_and_contextual_token_boundaries_fail_closed(
    material, document, mutate, match
):
    change(material, document, mutate)
    with pytest.raises((ValueError, TypeError), match=match):
        project(material)
    assert not material[2].exists()


def _tokenizations_by_index(material):
    # Keep all 400 rows so a length check alone cannot reject the object.
    handoff, capture, _, _, _ = material
    path = capture / "baseline" / "tokenizations.json"
    rows = json.loads(path.read_bytes())
    by_index = {str(index): row for index, row in enumerate(rows)}
    path.write_bytes(handoff.canonical_json_bytes(by_index))


def _metadata_fault(name, **changes):
    def mutate(material):
        change(material, "raw-results", lambda raw: raw["metadata"].update(changes))

    return pytest.param(mutate, "did not complete every planned call", id=name)


def _timing_fault(name, **changes):
    def mutate(material):
        change(
            material,
            "raw-results",
            lambda raw: raw["metadata"]["timings"].update(changes),
        )

    return pytest.param(mutate, "invalid capture timing facts", id=name)


def _manifest_fault(name, match, mutate):
    return pytest.param(
        lambda material: change(material, "manifest", mutate), match, id=name
    )


@pytest.mark.parametrize(
    "mutate,match",
    [
        _metadata_fault("status", status="incomplete"),
        _metadata_fault("count-bool", case_count=True),
        _metadata_fault("calls", harness_loglikelihood_call_count=399),
        _timing_fault("wall", wall_seconds=-1),
        _timing_fault("start", started_unix_ns=False),
        _timing_fault("finish", finished_unix_ns=0),
        pytest.param(
            lambda material: change(material, "tokenizations", list.clear),
            "missing or extra likelihood records",
            id="tokenizations-count",
        ),
        pytest.param(
            _tokenizations_by_index,
            "missing or extra likelihood records",
            id="tokenizations-type",
        ),
        _manifest_fault(
            "format", "unsupported manifest", lambda m: m.update(format="other")
        ),
        _manifest_fault(
            "declarations",
            "manifest differs from protocol declarations",
            lambda m: m.update(configuration_digest="sha256:" + "f" * 64),
        ),
        _manifest_fault(
            "packages",
            "runtime packages fields differ",
            lambda m: m["packages"].update(extra="1"),
        ),
        _manifest_fault(
            "package-version",
            "invalid runtime package declarations",
            lambda m: m["packages"].update(torch=""),
        ),
        _manifest_fault(
            "sources-count",
            "incomplete source inventory",
            lambda m: m["source_implementations"].pop(),
        ),
        _manifest_fault(
            "source-path",
            "source inventory paths differ",
            lambda m: m["source_implementations"][0].update(path="../other"),
        ),
        _manifest_fault(
            "source-hash",
            "expected a lowercase SHA-256 digest",
            lambda m: m["source_implementations"][0].update(sha256="invalid"),
        ),
        _manifest_fault(
            "source-size",
            "invalid source byte count",
            lambda m: m["source_implementations"][0].update(byte_size=True),
        ),
        _manifest_fault(
            "runtime-drift",
            "declared runtime versions",
            lambda m: m["packages"].update(torch="other"),
        ),
    ],
)
def test_manifest_completeness_and_timing_failures(material, mutate, match):
    mutate(material)
    with pytest.raises(ValueError, match=match):
        project(material)
    assert not material[2].exists()


def _reuse_baseline_inventory(protocol):
    models = protocol["models"]
    for field in ("files", "artifact_digest", "tokenizer_digest"):
        models["subject"][field] = models["baseline"][field]


def _model_file_fault(name, match, **changes):
    def mutate(protocol):
        protocol["models"]["baseline"]["files"][0].update(changes)

    return pytest.param(mutate, match, id=name)


@pytest.mark.parametrize(
    "mutate,match",
    [
        pytest.param(lambda p: p.update(extra=1), "protocol fields", id="shape"),
        pytest.param(
            lambda p: p["source"].update(version="different"),
            "unsupported protocol",
            id="source",
        ),
        pytest.param(
            lambda p: p["models"].pop("subject"), "models fields", id="models"
        ),
        pytest.param(
            lambda p: p["models"]["baseline"].update(id="other"),
            "model identity",
            id="model-name",
        ),
        _model_file_fault("model-path", "inventory path", path="../config.json"),
        _model_file_fault("model-count", "byte count", byte_size=False),
        _model_file_fault("model-hash", "SHA-256", sha256="bad"),
        pytest.param(
            lambda p: p["models"]["baseline"]["files"].reverse(),
            "unordered model inventory",
            id="model-inventory",
        ),
        pytest.param(
            lambda p: p["models"]["baseline"].update(
                artifact_digest="sha256:" + "f" * 64
            ),
            "inventory digest",
            id="model-digest",
        ),
        pytest.param(
            _reuse_baseline_inventory, "artifacts must differ", id="same-models"
        ),
        pytest.param(
            lambda p: p["source_implementations"].update({"lm_eval.api.model": 2}),
            "SHA-256",
            id="implementations",
        ),
        pytest.param(
            lambda p: p.update(dataset={}), "dataset provenance", id="dataset"
        ),
        pytest.param(
            lambda p: p["configuration"].update(truncation=True),
            "context or cache",
            id="configuration",
        ),
        pytest.param(lambda p: p["cases"].pop(), "400-case", id="case-count"),
        pytest.param(
            lambda p: p["cases"][0].update(expected=""),
            "context or reference",
            id="case-reference",
        ),
        pytest.param(
            lambda p: p["cases"][0].update(input=p["cases"][0]["input"] + " "),
            "context or reference",
            id="case-context",
        ),
        pytest.param(
            lambda p: p["cases"][0].update(input="x" * 65536),
            "text exceeds",
            id="case-size",
        ),
        pytest.param(
            lambda p: p["cases"][0]["metadata"].update(source_id="changed"),
            "frozen schedule",
            id="case-metadata",
        ),
        pytest.param(
            lambda p: p["policy"].update(expected_case_set_digest="sha256:" + "f" * 64),
            "frozen schedule",
            id="schedule-pin",
        ),
        pytest.param(
            lambda p: p["policy"]["metrics"][0].update(minimum_count=399),
            "likelihood bindings",
            id="metric",
        ),
        pytest.param(
            lambda p: p["policy"]["metrics"][0]["configuration"].update(
                configuration_digest="sha256:" + "f" * 64
            ),
            "likelihood bindings",
            id="metric-configuration",
        ),
    ],
)
def test_protocol_requires_fixed_models_and_complete_frozen_case_policy(
    material, mutate, match
):
    handoff, capture, _, _, _ = material
    value = json.loads((capture / "baseline" / "protocol.json").read_bytes())
    mutate(value)
    with pytest.raises(ValueError, match=match):
        handoff.validate_protocol(value)


def progress(material):
    handoff, capture, _, protocol, _ = material
    side = capture / "baseline"
    rows = json.loads((side / "raw-results.json").read_bytes())["records"]
    directory = side / "progress"
    directory.mkdir()
    for index, row in enumerate(rows):
        (directory / f"{index:06}.attempt.json").write_bytes(
            handoff.canonical_json_bytes(
                {
                    "request_index": index,
                    "case_id": row["id"],
                    "protocol_sha256": protocol,
                }
            )
        )
        (directory / f"{index:06}.json").write_bytes(handoff.canonical_json_bytes(row))
    return directory


def test_complete_admissions_and_results_are_replayed_with_exact_byte_bounds(
    material, monkeypatch
):
    handoff = material[0]
    directory = progress(material)
    original = handoff.read_regular_file_bytes
    admitted = []

    def read(path, **kwargs):
        if path.parent == directory:
            admitted.append(kwargs["max_bytes"])
            assert kwargs["max_bytes"] == path.stat().st_size
        return original(path, **kwargs)

    monkeypatch.setattr(handoff, "read_regular_file_bytes", read)
    project(material)
    assert len(admitted) == 800
    assert sum(admitted) < 2 * handoff.MAX_FILE_BYTES


@pytest.mark.parametrize(
    "fault", ["missing", "admission", "row", "whitespace", "symlink"]
)
def test_changed_progress_is_rejected_without_unbounded_reads(material, fault):
    directory = progress(material)
    if fault == "missing":
        (directory / "000000.json").unlink()
    elif fault == "admission":
        (directory / "000000.attempt.json").write_text("{}\n")
    elif fault == "row":
        (directory / "000000.json").write_text("{}\n")
    elif fault == "whitespace":
        path = directory / "000000.json"
        path.write_bytes(path.read_bytes() + b" " * 1000)
    else:
        (directory / "000000.json").unlink()
        (directory / "000000.json").symlink_to(directory / "000001.json")
    with pytest.raises((ValueError, OSError)):
        project(material)
    assert not material[2].exists()


def test_cli_success_and_actionable_rejection(material, capsys):
    handoff, capture, output, protocol, pins = material
    args = [
        "--capture",
        str(capture),
        "--output",
        str(output),
        "--protocol-sha256",
        protocol,
        "--baseline-sha256",
        pins["baseline"],
        "--subject-sha256",
        pins["subject"],
    ]
    handoff.main(args)
    assert json.loads(capsys.readouterr().out)["source_assurance"] == "captured_inputs"
    with pytest.raises(SystemExit) as failure:
        handoff.main(args)
    assert failure.value.code == 2
    assert "Harness handoff rejected" in capsys.readouterr().err


@pytest.mark.parametrize("output_kind", ["inside", "parent"])
def test_projection_output_cannot_modify_its_capture_tree(material, output_kind):
    handoff, capture, _, protocol, pins = material
    output = capture / "project" if output_kind == "inside" else capture.parent
    with pytest.raises(ValueError, match="remain separate"):
        handoff.project_capture(
            capture, output, protocol, pins["baseline"], pins["subject"]
        )
    assert {path.name for path in capture.iterdir()} == {"baseline", "subject"}


def test_protocol_implementation_pin_cannot_be_replaced_by_manifest(material):
    def mutate(value):
        for fact in value["source_implementations"]:
            if fact["path"] == "lm_eval/models/huggingface.py":
                fact["sha256"] = "sha256:" + "f" * 64

    change(material, "manifest", mutate)
    with pytest.raises(ValueError, match="upstream implementation"):
        project(material)
    assert not material[2].exists()
