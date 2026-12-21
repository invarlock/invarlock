"""Run the published four-setting example against the public helper."""

from tests.docs.offline.commands import block


def test_four_matched_settings():
    source = block(
        "docs/user-guide/diagnostics.md",
        "from invarlock.diagnostics import paired_settings",
        "python",
    )
    exec(source, {})
