"""Interpret GUI-Owl mobile responses without rewriting the sampled text or IDs."""

import json
import re


OPEN = "<tool_call>"
CLOSE = "</tool_call>"


def split_owl(text):
    """Return (intent, tool block) or None for the legacy Thought/Action format."""
    prefix, marker, rest = text.partition(OPEN)
    if not marker and not re.match(r"(?i)^\s*Action\s*[:：]", text):
        return None
    intent = re.sub(r"(?i)^\s*(?:Action|Thought)\s*[:：]", "", prefix).strip()
    body, end, _ = rest.partition(CLOSE)
    return intent, marker + body + end


def has_mobile_action(block):
    """A recovery requires a concrete tool call, even when the intent sounds correct."""
    if not block.startswith(OPEN) or not block.endswith(CLOSE):
        return False
    try:
        call = json.loads(block[len(OPEN):-len(CLOSE)])
    except json.JSONDecodeError:
        return False
    if not isinstance(call, dict) or call.get("name") != "mobile_use":
        return False
    args = call.get("arguments")
    return isinstance(args, dict) and isinstance(args.get("action"), str) and bool(args["action"].strip())
