"""Pure chat completion encoding and service observation checks."""

import re

from invarlock.evidence_pack_contract import sha256_digest
from invarlock.evidence_pack_json import parse_json_bytes
from invarlock.judge_measurements.openai_compatible_contract import has_credential_field

from .contracts import (
    CALL_METADATA_BYTES,
    Doc,
    _schema,
    call_metadata_bytes,
    digest,
    encode,
    fields,
    native_tools,
    require,
    validate_hosted_model,
)

_OUTPUT_FIELDS = (
    "choices",
    "message",
    "content",
    "delta",
    "text",
    "audio",
    "image",
    "image_url",
    "output",
    "output_text",
    "output_audio",
    "output_image",
    "tool_call",
    "tool_call_id",
    "function_call",
)


def _messages(messages: list[Doc], limit: int) -> None:
    """Allow only the opening and plain, alternating simulator exchanges."""
    require(type(messages) is list, "expected chat history")
    expected = "user"
    for index, message in enumerate(messages):
        fields(message, "role content")
        content = message["content"]
        require(
            type(content) is str
            and content
            and not re.search(r"[\ud800-\udfff]", content),
            "expected plain chat text",
        )
        limit -= len(content)
        require(limit >= 0, "hosted request exceeds byte limit")
        if index == 0 and message["role"] == "system":
            continue
        require(message["role"] == expected, "unexpected chat role")
        expected = "assistant" if expected == "user" else "user"
    require(expected == "assistant", "expected final user message")


def _call(message: Doc, metadata_limit: int) -> tuple[str, Doc]:
    calls = message.get("tool_calls")
    content = message.get("content")
    require(
        message.get("role") == "assistant"
        and (
            content is None
            or type(content) is str
            and not re.search(r"[\ud800-\udfff]", content)
        )
        and type(calls) is list
        and len(calls) == 1,
        "expected one tool call",
    )
    call = message["tool_calls"][0]
    indexed = isinstance(call, dict) and "index" in call
    fields(call, "id type function index" if indexed else "id type function")
    if indexed:
        require(
            type(call["index"]) is int and call["index"] == 0,
            "invalid serial tool index",
        )
    fn = call["function"]
    fields(fn, "name arguments")
    require(
        call["type"] == "function"
        and type(call["id"]) is str
        and re.fullmatch(r"[!-~]{1,256}", call["id"])
        and type(fn["name"]) is str
        and re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.-]{0,95}", fn["name"])
        and type(fn["arguments"]) is str
        and not re.search(r"[\ud800-\udfff]", fn["arguments"]),
        "invalid hosted function call",
    )
    marker = {
        "id": call["id"],
        "name": fn["name"],
        "content": content,
        **({"index": 0} if indexed else {}),
    }
    require(
        len(encode({"call": marker})) <= metadata_limit,
        "tool metadata exceeds reserve",
    )
    return fn["arguments"], marker


def assistant(call: Doc, arguments: str) -> Doc:
    """Preserve the provider's call identity and original argument spelling."""
    indexed = isinstance(call, dict) and "index" in call
    fields(call, "id name content index" if indexed else "id name content")
    return {
        "role": "assistant",
        "content": call["content"],
        "tool_calls": [
            {
                "id": call["id"],
                "type": "function",
                **({"index": call["index"]} if indexed else {}),
                "function": {"name": call["name"], "arguments": arguments},
            }
        ],
    }


def check_call(
    messages: list[Doc], call: Doc, arguments: str, *, model: Doc | None = None
) -> None:
    limit = CALL_METADATA_BYTES if model is None else call_metadata_bytes(model)
    _call(assistant(call, arguments), limit)
    require(
        not any(m.get("tool_call_id") == call["id"] for m in messages),
        "repeated tool call ID",
    )


def _native_messages(messages: list[Doc], limit: int, metadata_limit: int) -> None:
    require(
        type(messages) is list and messages and type(messages[0]) is dict,
        "expected chat history",
    )
    start = 2 if messages[0].get("role") == "system" else 1
    _messages(messages[:start], limit)
    require((len(messages) - start) % 2 == 0, "unpaired tool call")
    seen = set()
    for i in range(start, len(messages), 2):
        message, result = messages[i : i + 2]
        fields(message, "role content tool_calls")
        _, call = _call(message, metadata_limit)
        fields(result, "role content tool_call_id")
        require(
            call["id"] not in seen
            and result["role"] == "tool"
            and result["tool_call_id"] == call["id"]
            and type(result["content"]) is str
            and result["content"]
            and not re.search(r"[\ud800-\udfff]", result["content"]),
            "invalid tool observation or repeated call ID",
        )
        seen.add(call["id"])


def request(
    model: Doc, messages: list[Doc], functions: list[Doc] | None = None
) -> bytes:
    """Encode only the visible history, pinned routing and generation settings."""
    validate_hosted_model(model)
    settings = model["settings"]
    limit = settings["max_request_bytes"]
    body: Doc = {
        "model": settings["request_model"],
        "messages": messages,
        "stream": False,
    }
    if functions is not None:
        schema = _schema().schema
        assert isinstance(schema, dict)
        require(
            native_tools(model)
            and _schema()
            .evolve(schema=schema["$defs"]["typed_tools"]["properties"]["functions"])
            .is_valid(functions),
            "expected declared native functions",
        )
        # The transport inspects JSON keys. Refuse the same names here,
        # before the collector signs a start for an unsendable declaration.
        require(
            not has_credential_field(functions), "credential field in tool declaration"
        )
        _native_messages(messages, limit, call_metadata_bytes(model))
        body.update(tools=functions, tool_choice="auto", parallel_tool_calls=False)
    else:
        _messages(messages, limit)
        if native_tools(model):
            require(len(messages) <= 2, "unexpected native chat history")
    effort = settings["reasoning"]
    if settings["service"] == "openrouter":
        body["max_tokens"] = model["output"]
        body["provider"] = {
            "only": [settings["route"]],
            "allow_fallbacks": False,
            "require_parameters": True,
        }
        if native_tools(model):
            routing = settings["routing"]
            body["service_tier"] = "default"
            body["provider"].update(
                order=[settings["route"]],
                max_price={**routing["max_price"], "request": 0},
            )
            if routing["quantization"] is not None:
                body["provider"]["quantizations"] = [routing["quantization"]]
        if effort is not None:
            body["reasoning"] = {"effort": effort, "exclude": True}
    else:
        body["max_completion_tokens"] = model["output"]
        if effort is not None:
            body["reasoning_effort"] = effort
    wire = encode(body, newline=False)
    require(len(wire) <= limit, "hosted request exceeds byte limit")
    return wire


def admission(
    model: Doc, messages: list[Doc], functions: list[Doc] | None = None
) -> Doc:
    """Use bytes plus declared overhead as a local proxy for prompt tokens."""
    wire = request(model, messages, functions)
    return {
        "rendered": sha256_digest(wire),
        "input_tokens": len(wire) + model["settings"]["input_overhead"],
    }


def _single_output(part: Doc, expected: str) -> None:
    """Only choices → message → content may carry the returned answer."""
    require(
        part.get("error") is None
        and part.get("refusal") in (None, "")
        and (expected == "tool_calls" or part.get("tool_calls") in (None, []))
        and part.get("images") in (None, [])
        and all(part.get(key) is None for key in _OUTPUT_FIELDS if key != expected),
        "unsupported chat completion or service error",
    )


def _completion(reply: Doc, model: Doc) -> tuple[str, str, Doc | None]:
    routed = native_tools(model)
    choices = reply.get("choices")
    require(
        type(choices) is list and len(choices) == 1 and type(choices[0]) is dict,
        "expected one chat completion",
    )
    choice = reply["choices"][0]
    finish = choice.get("finish_reason")
    message = choice.get("message")
    require(
        type(choice.get("index")) is int
        and choice["index"] == 0
        and (finish in ("stop", "length") or routed and finish == "tool_calls")
        and type(message) is dict
        and message.get("role") == "assistant",
        "invalid assistant completion",
    )
    native = choice.get("native_finish_reason")
    require(
        native is None
        or (finish == "stop" and native in ("stop", "end_turn", "STOP"))
        or (finish == "tool_calls" and native in ("tool_calls", "stop"))
        or (finish == "length" and native in ("length", "max_tokens", "MAX_TOKENS")),
        "unsupported native finish reason",
    )
    _single_output(reply, "choices")
    _single_output(choice, "message")
    if routed:
        require(
            reply.get("service_tier") in (None, "default")
            and not message.get("reasoning")
            and not message.get("reasoning_details"),
            "unexpected service tier or reasoning",
        )
    if finish == "tool_calls":
        arguments, call = _call(message, call_metadata_bytes(model))
        _single_output({**message, "content": None}, "tool_calls")
        return arguments, finish, call
    _single_output(message, "content")
    text = message.get("content")
    require(
        type(text) is str
        and (finish == "length" or text.strip())
        and not re.search(r"[\ud800-\udfff]", text),
        "invalid assistant text",
    )
    return text, finish, None


def parse_response(model: Doc, raw: bytes) -> Doc:
    """Retain visible text and reported usage with digests of the response and ID."""
    validate_hosted_model(model)
    settings = model["settings"]
    require(
        type(raw) is bytes and 0 < len(raw) <= settings["max_response_bytes"],
        "invalid hosted response size",
    )
    try:
        reply = parse_json_bytes(raw, label="hosted response")
    except ValueError:
        # Drop the parser exception, which can contain a duplicate member name.
        reply = None
    require(type(reply) is dict, "invalid hosted response JSON")
    require(
        reply.get("object") == "chat.completion"
        and reply.get("model") == settings["response_model"]
        and reply.get("provider") == settings["response_provider"],
        "unexpected chat completion or service identity",
    )
    identity = reply.get("id")
    require(
        type(identity) is str and re.fullmatch(r"[!-~]{1,256}", identity),
        "invalid completion identity",
    )
    text, finish, call = _completion(reply, model)
    usage = reply.get("usage")
    require(
        type(usage) is dict
        and all(
            type(usage.get(key)) is int and usage[key] > 0
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        ),
        "missing or invalid service usage",
    )
    inputs, outputs = usage["prompt_tokens"], usage["completion_tokens"]
    require(
        inputs + outputs == usage["total_tokens"]
        and outputs <= model["output"]
        and inputs + model["output"] <= model["context"],
        "inconsistent service usage or exceeded token reserve",
    )
    return {
        "text": text,
        **({"call": call} if call is not None else {}),
        "finish": finish,
        "input_tokens": inputs,
        "output_tokens": outputs,
        "response": sha256_digest(raw),
        "completion_id": digest(identity),
    }
