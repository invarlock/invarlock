"""Escaping, display labels and number formatting for recorded report values."""

from __future__ import annotations

import json
import re
from html import escape as html_escape
from typing import Any

_DISPLAY_CONTROL_RE = re.compile(
    r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069]"
)
_TERMINAL_CONTROL_RE = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069]"
)


def visible_controls(value: str) -> str:
    """Render control and bidirectional formatting characters visibly."""
    return _DISPLAY_CONTROL_RE.sub(
        lambda match: f"\\u{ord(match.group()):04x}",
        value,
    )


def terminal_text(value: str) -> str:
    """Make one dynamic terminal value unable to create or reorder lines."""
    return _TERMINAL_CONTROL_RE.sub(
        lambda match: f"\\u{ord(match.group()):04x}",
        value,
    )


def escape(value: str, quote: bool = True) -> str:
    """Show terminal control bytes literally before escaping report markup."""
    visible = visible_controls(value)
    return html_escape(visible, quote=quote)


def _detail_content(data: Any) -> str:
    # Preview text is intentionally not necessarily JSON: bounded walkers may
    # insert elision markers. Escape it directly rather than parsing it.
    if (
        isinstance(data, dict)
        and data.get("preview_only") is True
        and isinstance(data.get("text"), str)
    ):
        note = str(
            data.get("note", "Bounded preview; full values remain in the evidence.")
        )
        limits = data.get("limits", {})
        return (
            "<p>"
            + escape(note)
            + "</p><pre>"
            + escape(data["text"])
            + '</pre><p class="scope">Preview limits: '
            + escape(
                json.dumps(limits, ensure_ascii=False, sort_keys=True, allow_nan=False)
            )
            + "</p>"
        )
    return (
        "<pre>"
        + escape(
            json.dumps(
                data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
            )
        )
        + "</pre>"
    )


def markdown_text(value: str) -> str:
    """Keep untrusted fields on one line and out of Markdown syntax."""
    value = escape(value, quote=False).replace("\n", " ").replace("\r", " ")
    for ch in "|\\`*[]()":
        value = value.replace(ch, f"&#{ord(ch)};")
    return re.sub(r"(?<!\w)_|_(?!\w)", "&#95;", value)


def xml_text(value: str) -> str:
    """Render controls visibly and replace characters forbidden by XML 1.0."""
    return "".join(
        character
        if character in "\t\n\r"
        or "\u0020" <= character <= "\ud7ff"
        or "\ue000" <= character <= "\ufffd"
        or "\U00010000" <= character <= "\U0010ffff"
        else (
            f"\\u{ord(character):04x}"
            if ord(character) <= 0xFFFF
            else f"\\U{ord(character):08x}"
        )
        for character in visible_controls(value)
    )


def display_label(value: str) -> str:
    """Present metric/scope identifiers only; leave authored text unchanged."""
    prefix = ""
    for component in ("Deterministic · ", "Judge · "):
        if value.startswith(component):
            prefix, value = component, value[len(component) :]
            break
    acronyms = {
        "qa": "QA",
        "nll": "NLL",
        "utf8": "UTF-8",
        "utf-8": "UTF-8",
        "f1": "F1",
        "api": "API",
        "http": "HTTP",
    }
    if value.lower() in acronyms:
        return prefix + acronyms[value.lower()]
    tokens = re.split(r"[_-]", value)
    if len(tokens) < 2 or any(
        re.fullmatch(r"[A-Za-z0-9]+", token) is None for token in tokens
    ):
        return prefix + value
    words = []
    index = 0
    while index < len(tokens):
        word = tokens[index]
        if word.lower() == "utf" and tokens[index + 1 : index + 2] == ["8"]:
            word = "utf8"
            index += 1
        words.append(acronyms.get(word.lower(), word))
        index += 1
    words[0] = words[0][0].upper() + words[0][1:]
    return prefix + " ".join(words)


def display_explanation(text: str) -> str:
    """Use the same side labels for generated findings and summary sentences."""
    return (
        text.replace("a baseline or subject result", "a baseline or candidate result")
        .replace("subject's observed score", "candidate's observed score")
        .replace("subject's score interval", "candidate's score interval")
    )


def number(
    value: float,
    *,
    signed: bool = False,
    distinct_from: float | None = None,
    digits: int = 4,
) -> str:
    """Use more digits when rounding would make distinct values look equal."""
    spec = f"+.{digits}g" if signed and value != 0 else f".{digits}g"
    text = format(value, spec)
    if (
        distinct_from is not None
        and value != distinct_from
        and text == format(distinct_from, spec)
    ):
        from invarlock.report_reading import exact_number

        return ("+" if signed and value > 0 else "") + exact_number(value)
    return text
