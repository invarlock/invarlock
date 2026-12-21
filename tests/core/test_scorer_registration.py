"""Check explicit authorization before a scorer can replay any records."""

from unittest.mock import Mock

import pytest

from invarlock.core.scorer_extension import (
    ScorerExtensionError,
    ScorerExtensionRegistry,
    build_scorer_binding,
)
from tests._support_native import _CasefoldTextScorer


def test_authorized_scorer_must_return_a_typed_descriptor():
    scorer = Mock()
    scorer.descriptor.return_value = {"scorer_id": "example.casefold_exact"}
    with pytest.raises(ScorerExtensionError, match="authorized scorer descriptor"):
        ScorerExtensionRegistry(authorized=(scorer,))
    scorer.replay.assert_not_called()


def test_distinct_authorized_instances_cannot_claim_the_same_scorer_id():
    with pytest.raises(ScorerExtensionError, match="duplicate scorer extension ID"):
        ScorerExtensionRegistry(
            authorized=(_CasefoldTextScorer(), _CasefoldTextScorer())
        )


def test_schema_failure_preserves_the_original_extension_error(monkeypatch):
    scorer = _CasefoldTextScorer()
    binding = build_scorer_binding(scorer.descriptor(), {})
    registry = ScorerExtensionRegistry(allow_installed=False, authorized=(scorer,))
    failure = ScorerExtensionError("schema unavailable")
    monkeypatch.setattr(scorer, "configuration_schema", Mock(side_effect=failure))

    with pytest.raises(ScorerExtensionError) as caught:
        registry.validate_binding(
            binding, task="text_causal", input_kinds=("text",), output_kind="text"
        )
    assert caught.value is failure
