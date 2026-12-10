"""Observe the existing final-prefill generation path without changing decoding.

This limited diagnostic parser starts inside an assistant-final message body.
It is not a general Harmony renderer, production parser, or qualification gate.
The native token grammar is documented at
https://developers.openai.com/cookbook/articles/openai-harmony and the reference
parser is https://github.com/openai/harmony. Token IDs are resolved from the
loaded tokenizer; both OpenAI and Transformers spellings are supported.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from . import train

CONTROL_ALIASES = {
    "start": ("<|start|>", "<|im_start|>"),
    "end": ("<|end|>", "<|im_end|>"),
    "message": ("<|message|>", "<|im_sep|>"),
    "channel": ("<|channel|>", "<|meta_sep|>"),
    "return": ("<|return|>", "<|fim_suffix|>"),
    "call": ("<|call|>", "<|ghissue|>"),
}
CHANNELS = ("analysis", "commentary", "final")


def _special_token_ids(tokenizer: Any) -> set[int]:
    # Transformers' all_special_ids covers class attributes (bos/eos/pad/etc.),
    # not necessarily every special AddedToken in the fast tokenizer backend.
    special = set(tokenizer.all_special_ids)
    special.update(
        token_id
        for token_id, token in getattr(tokenizer, "added_tokens_decoder", {}).items()
        if getattr(token, "special", False)
    )
    return special


def _control_tokens(tokenizer: Any, *, final_header: str, ending: str) -> dict[str, int]:
    if final_header not in train.FINAL_HEADERS or ending not in train.TURN_ENDINGS:
        raise ValueError("Unsupported rendered native Harmony header or ending")
    family = train.FINAL_HEADERS.index(final_header)
    spellings = {name: aliases[family] for name, aliases in CONTROL_ALIASES.items()}
    # render_harmony validates the actual header and ending independently.
    spellings["return"] = ending
    special = _special_token_ids(tokenizer)
    unknown = getattr(tokenizer, "unk_token_id", None)
    controls = {}
    for name, spelling in spellings.items():
        ids = list(tokenizer.encode(spelling, add_special_tokens=False))
        if not (
            len(ids) == 1
            and isinstance(ids[0], int)
            and not isinstance(ids[0], bool)
            and ids[0] in special
            and ids[0] != unknown
            and _decode(tokenizer, ids) == spelling
        ):
            raise ValueError(
                f"Invalid native {name} token {spelling!r}: encoded_ids={ids!r}, "
                f"recognized_special_ids={[token for token in ids if token in special]!r}, "
                f"unk_token_id={unknown!r}; expected one special token with an exact round trip"
            )
        controls[name] = ids[0]
    if len(set(controls.values())) != len(controls):
        raise ValueError("Native Harmony control tokens must have distinct IDs")
    return controls


def _decode(tokenizer: Any, ids: list[int], *, skip_special_tokens: bool = False) -> str:
    text = tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
    if not isinstance(text, str):
        raise TypeError("Tokenizer.decode must return text")
    return text


def parse_continuation(
    tokenizer: Any, token_ids: list[int], *, controls: dict[str, int]
) -> dict[str, Any]:
    """Parse with the preflight-resolved grammar; never strip role-like plain text."""
    ids = list(token_ids)
    if any(isinstance(token, bool) or not isinstance(token, int) for token in ids):
        raise ValueError("Continuation token IDs must be integers")
    by_id = {value: name for name, value in controls.items()}
    special = _special_token_ids(tokenizer)
    flags: set[str] = set()
    segments: list[dict[str, Any]] = []
    unfinished_headers: list[list[int]] = []
    orphan_tokens: list[int] = []
    trailing_tokens: list[int] = []
    header: list[int] = []
    state = "body"
    terminal: str | None = None
    current: dict[str, Any] = {
        "role": "assistant",
        "channel": "final",
        "recipient": None,
        "valid_header": True,
        "seeded_from_prompt": True,
        "body_token_ids": [],
    }

    def finish(ending: str | None) -> None:
        segments.append({**current, "ending": ending})

    def parse_header() -> dict[str, Any]:
        local_flags = set()
        positions = [i for i, token in enumerate(header) if token == controls["channel"]]
        if len(positions) != 1:
            local_flags.add("malformed_header")
            role_ids, channel_ids = header, []
        else:
            position = positions[0]
            role_ids, channel_ids = header[:position], header[position + 1 :]
        if any(token in special and token != controls["channel"] for token in header):
            local_flags.add("unsupported_header_marker")
        role_fields = _decode(tokenizer, role_ids).strip().split()
        channel_fields = _decode(tokenizer, channel_ids).strip().split()
        role = role_fields[0] if role_fields else None
        channel = channel_fields[0] if channel_fields else None
        extra = role_fields[1:] + channel_fields[1:]
        recipients = [field[3:] for field in extra if field.startswith("to=")]
        if role != "assistant":
            local_flags.add("unexpected_role")
        if channel not in CHANNELS:
            local_flags.add("unknown_channel")
        if recipients:
            local_flags.add("tool_call")
        if any(not field.startswith("to=") for field in extra) or len(recipients) > 1:
            local_flags.add("malformed_header")
        flags.update(local_flags)
        return {
            "role": role,
            "channel": channel,
            "recipient": recipients[0] if recipients else None,
            "valid_header": not local_flags,
            "seeded_from_prompt": False,
            "header_token_ids": list(header),
            "body_token_ids": [],
        }

    for token in ids:
        control = by_id.get(token)
        if terminal is not None:
            trailing_tokens.append(token)
            flags.add("trailing_tokens")
            continue
        if state == "header":
            if control == "message":
                current = parse_header()
                state = "body"
            elif control == "start":
                unfinished_headers.append(list(header))
                flags.add("malformed_boundary")
                header = []
            elif control in ("end", "return", "call"):
                unfinished_headers.append(list(header))
                flags.add("malformed_boundary")
                flags.add("truncated_header")
                header = []
                state = "between"
                if control == "return":
                    terminal = control
                    flags.add("nonfinal_return")
                elif control == "call":
                    terminal = control
                    flags.add("tool_call")
            else:
                header.append(token)
            continue
        if state == "between":
            if control == "start":
                header = []
                state = "header"
            else:
                orphan_tokens.append(token)
                flags.add("malformed_boundary")
                if control in ("return", "call"):
                    terminal = control
                    flags.add("nonfinal_return" if control == "return" else "tool_call")
            continue
        if control == "start":
            finish(None)
            flags.add("malformed_boundary")
            header = []
            state = "header"
        elif control in ("end", "return", "call"):
            finish(control)
            state = "between"
            if control in ("return", "call"):
                terminal = control
                if control == "call":
                    flags.add("tool_call")
                elif not (current["valid_header"] and current["channel"] == "final"):
                    flags.add("nonfinal_return")
        else:
            if control in ("channel", "message"):
                flags.add("unexpected_header_marker")
                current["valid_header"] = False
            elif token in special:
                flags.add("unsupported_special_token")
                current["valid_header"] = False
            current["body_token_ids"].append(token)

    if state == "header":
        unfinished_headers.append(list(header))
        flags.add("truncated_header")
    elif state == "body":
        finish(None)

    for segment in segments:
        segment["text"] = _decode(tokenizer, segment["body_token_ids"])
    finals = [
        segment
        for segment in segments
        if segment["valid_header"]
        and segment["role"] == "assistant"
        and segment["channel"] == "final"
    ]
    nonempty_finals = [segment for segment in finals if segment["text"].strip()]
    selected = nonempty_finals[-1] if nonempty_finals else None
    final_answer = selected["text"].strip() if selected else ""
    ended = bool(ids and ids[-1] == controls["return"])
    final_terminated = bool(
        selected and selected["ending"] == "return" and ended and not trailing_tokens
    )
    if len(finals) > 1:
        flags.add("multiple_final_segments")
    if not final_answer:
        flags.add("no_final_answer")
    elif not final_terminated:
        flags.add("unterminated_final")
    channels = list(
        dict.fromkeys(segment["channel"] for segment in segments if segment["channel"] in CHANNELS)
    )
    counts = Counter(by_id[token] for token in ids if token in by_id)
    protocol = {
        "version": "lecture-qa-harmony-observation.v1",
        "initial_state": "assistant final message body, already supplied by the prompt",
        "channels_observed": channels,
        "message_segments": len(segments),
        "final_segments": len(finals),
        "nonempty_final_segments": len(nonempty_finals),
        "final_answer_found": bool(final_answer),
        "ended_with_turn_token": ended,
        "final_answer_terminated": final_terminated,
        "single_final_structure": bool(final_terminated and len(finals) == 1 and not flags),
        "tool_call_observed": "tool_call" in flags,
        "truncated_header": "truncated_header" in flags,
        "control_token_counts": dict(sorted(counts.items())),
        "flags": sorted(flags),
        "scope": "Token-structure observation only; no answer-quality or training qualification.",
    }
    return {
        "final_answer": final_answer,
        "protocol": protocol,
        "raw_trace": {
            "token_ids": ids,
            "decoded_with_special_tokens": _decode(tokenizer, ids),
            "control_tokens": controls,
            "control_token_spellings": {
                name: _decode(tokenizer, [token_id]) for name, token_id in controls.items()
            },
            "messages": segments,
            "unfinished_header_token_ids": unfinished_headers,
            "orphan_token_ids": orphan_tokens,
            "trailing_token_ids": trailing_tokens,
        },
    }


class _DecodeTrace:
    """Delegate tokenizer behavior while observing the helper's decoded IDs."""

    def __init__(self, tokenizer: Any):
        self.original = tokenizer
        self.continuations: list[list[int]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)

    def decode(self, token_ids: Any, *args: Any, **kwargs: Any) -> str:
        self.continuations.append(list(token_ids))
        return self.original.decode(token_ids, *args, **kwargs)


def trace_answer(
    runtime: train.Runtime,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    *,
    disable_adapter: bool = False,
) -> dict[str, Any]:
    """Call unchanged generation once, restoring the tokenizer even on failure.

    The runtime must be used serially. Only this function's raw_trace and legacy
    fields can contain non-final channel text; keep those in diagnostic sidefiles.
    """
    original = runtime.tokenizer
    full, prefix, ending = train.render_harmony(
        original, [*messages, {"role": "assistant", "content": ""}], runtime.config
    )
    headers = [header for header in train.FINAL_HEADERS if prefix.endswith(header)]
    if len(headers) != 1:
        raise ValueError("Rendered prompt must end in one native assistant-final header")
    controls = _control_tokens(original, final_header=headers[0], ending=ending)
    prefix_ids = list(original.encode(prefix, add_special_tokens=False))
    header_ids = list(original.encode(headers[0], add_special_tokens=False))
    full_ids = list(original.encode(full, add_special_tokens=False))
    if prefix_ids[-len(header_ids) :] != header_ids or full_ids != [
        *prefix_ids,
        controls["return"],
    ]:
        raise ValueError("Native Harmony control IDs do not match rendered prompt boundaries")
    observer = _DecodeTrace(original)
    try:
        runtime.tokenizer = observer
        answer = train.generate_answer(
            runtime, messages, max_new_tokens, disable_adapter=disable_adapter
        )
    finally:
        runtime.tokenizer = original
    if len(observer.continuations) != 1:
        raise RuntimeError("Expected exactly one continuation decoded by the generation helper")
    parsed = parse_continuation(original, observer.continuations[0], controls=controls)
    return {
        "legacy_decoded_answer": answer,
        "final_answer": parsed["final_answer"],
        "metrics": dict(runtime.last_generation_metrics),
        "protocol": parsed["protocol"],
        "raw_trace": parsed["raw_trace"],
    }
