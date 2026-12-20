"""Build captured reference-likelihood rows, runs and policies."""

from invarlock.evaluation_comparison.comparison import make_run
from invarlock.evaluation_record_contracts.contracts import digest

KIND = "normalized_nll_per_utf8_byte"
CONFIG = digest("configuration")
TOKENIZER = digest("tokenizer")
SOURCE = {"name": "external", "version": "1"}


def row(identifier="a", logprob=-4.0):
    value = {"id": identifier, "input": "prompt", "expected": "é", "output": None}
    value["likelihood"] = {
        "basis": "reference_continuation",
        "logprob_sum": logprob,
        "token_count": 1,
        "utf8_byte_count": 2,
        "input_digest": digest(value["input"]),
        "reference_digest": digest(value["expected"]),
        "artifact_digest": digest("model"),
        "configuration_digest": CONFIG,
        "tokenizer_digest": TOKENIZER,
        "source": SOURCE.copy(),
    }
    return value


def run(rows):
    return make_run(rows, source=SOURCE, run_id="test", artifact_digest=digest("model"))


def policy():
    return {
        "format": "invarlock/comparison-policy-v1",
        "metrics": [
            {
                "name": "nll",
                "kind": KIND,
                "configuration": {
                    "configuration_digest": CONFIG,
                    "baseline_tokenizer_digest": TOKENIZER,
                    "subject_tokenizer_digest": TOKENIZER,
                },
                "direction": "lower",
                "unit": "nats_per_utf8_byte",
                "aggregation": "mean",
                "minimum_count": 1,
                "ratio_max": 1.1,
                "maximum_interval_width": 10,
            }
        ],
        "slices": [],
    }
