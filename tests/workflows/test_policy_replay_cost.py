"""Count work during replay without timing assertions or skipping diagnostics."""

from fractions import Fraction

import pytest

from examples.workflow_review.generate import generate
from invarlock.workflows import collect, policy, publish, ratings, verify_records
from invarlock.workflows.contracts import ROLES, encode


class Events(list):
    scans = 0

    def __iter__(self):
        self.scans += 1
        return super().__iter__()


def test_profile_accounts_for_each_transcript_in_one_scan(tmp_path):
    path, trust, key = generate(tmp_path, selection=["actions", "writing"])
    journal, pack = tmp_path / "journal", tmp_path / "pack"
    for role in ROLES:
        collect(path, trust, key, journal, role)
    publish(path, trust, key, journal, pack)
    signed, plan, rows = verify_records(pack, trust)
    transcripts = []
    for role in ("baseline", "subject", "judge"):
        for row in rows[role].values():
            row["events"] = Events(row["events"])
            transcripts.append(row["events"])
    replayed = policy.analyze(plan, rows)
    assert encode(replayed["workflows"]) == encode(signed["workflows"])
    assert all(events.scans == 1 for events in transcripts)
    actions, writing = replayed["workflows"]
    assert actions["counts"]["subject"]["turns"] == 8
    assert writing["counts"]["baseline"]["graded_trials"] == 4
    assert writing["counts"]["subject"]["judge_input_tokens"] > 0


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"rating":-0}', Fraction(0)),
        ('{"rating":1}', Fraction(1)),
        ('{"rating":2}', None),
        ('{"rating":false}', None),
        ('{"rating":1,"rating":1}', None),
        ('{"rating":1.00000000000000001}', None),
        ('{"rating":0.99999999999999999}', Fraction(10**17 - 1, 10**17)),
    ],
)
def test_integer_trials_need_no_decimal_recovery(monkeypatch, text, expected):
    calls = []
    recover = ratings.bounded_decimal

    def track(token, **kwargs):
        calls.append(token)
        return recover(token, **kwargs)

    monkeypatch.setattr(ratings, "bounded_decimal", track)
    assert ratings.trial_score(text, exact=True) == expected
    assert len(calls) == int("." in text)


@pytest.mark.parametrize("direction", ["higher", "lower"])
def test_one_exact_difference_per_complete_pair(monkeypatch, direction):
    tiny = Fraction(1, 10**324)
    near_one = 1 - tiny
    pairs = [(0, tiny), (1, near_one), (0.5, Fraction(1, 2))]
    pairs += [(None, 0.25), (1, None), (None, None)]
    subtract = Fraction.__sub__
    calls = []

    def count(left, right):
        calls.append((left, right))
        return subtract(left, right)

    monkeypatch.setattr(Fraction, "__sub__", count)
    result = policy.paired_summary(pairs, direction)
    assert result == {
        "pairs": 6,
        "matched": 3,
        "missing": 3,
        "gains": 1,
        "losses": 1,
        "ties": 1,
        "delta": None,
        "worst_drop": -float(tiny),
        "identification_bounds": [-2.75 / 6, 1.25 / 6],
    }
    assert len(calls) <= len(pairs)


def test_software_replay_decodes_one_submission(monkeypatch):
    from invarlock.workflows import software
    from invarlock.workflows.contracts import digest

    source = "def solve(x): return x"
    rule = {
        "kind": "defect",
        "language": "python",
        "starting": source,
        "faulty": False,
        "tests": [[1, 1]],
    }
    answer = '{"fault":false,"reason":"returns input","example":null}'
    fixture = {digest(["python", source]): {"1": 1}}
    record = software.observe(rule, answer, "synthetic", fixture)
    calls = []
    parse = software.parse

    def track(text):
        calls.append(text)
        return parse(text)

    monkeypatch.setattr(software, "parse", track)
    assert software.replay(rule, answer, "synthetic", record) == (1, "passed")
    assert calls == [answer]
    with pytest.raises(ValueError, match="test or submission binding differs"):
        software.replay(rule, answer + " ", "synthetic", record)


def test_fraction_scale_is_checked_before_rounding():
    tiny = Fraction(1, 10**324)
    for invalid in (-tiny, 1 + tiny):
        with pytest.raises(ValueError, match="incompatible measurement scale"):
            policy.paired_summary([(invalid, invalid)])
    mark = 1 - tiny
    assert policy._combine([mark] * 3, True) == mark
    assert policy._combine([mark, mark, None], True) is None
    assert policy._combine([mark, 1, mark], True) == 1 - 2 * tiny / 3
