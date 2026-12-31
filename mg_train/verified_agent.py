"""UI-TARS coordinate compatibility for the verified experiment only."""
import re
from bench_env.agent.uitars import UITarsAgent
from bench_env.env.base import Action, ActionType

_PUNCT = str.maketrans("（），", "(),")
_PAIR = r"(\d+(?:\.\d+)?)\s*(?:,|\s)\s*(\d+(?:\.\d+)?)"
_START = ("point", "start_point", "start_box", "box", "start")
_END = ("end_point", "end_box", "end")


def coordinate(raw, width, height):
    """Parse a single pair in the model's resized image, never default or clamp bad data."""
    s = raw.translate(_PUNCT).strip()
    for left, right in (("<point>", "</point>"), ("(", ")"), ("[", "]")):
        if s.startswith(left) and s.endswith(right):
            s = s[len(left):-len(right)].strip()
            break
    match = re.fullmatch(_PAIR, s)
    if not match:
        raise ValueError("invalid coordinate pair")
    x, y = map(float, match.groups())
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("coordinate outside image")
    return f"<point>{int(x)} {int(y)}</point>"


def canonical(name, raw, width, height):
    # Restrict repairs to the Action line. Some responses stop immediately after the
    # second number or closing pair, before the final quote/call delimiter.
    s = raw.translate(_PUNCT).strip()
    match = re.fullmatch(re.escape(name) + r"\s*\((.*)", s, re.I)
    if not match:
        raise ValueError("invalid action")
    fields = {}
    rest = match[1].strip()
    while rest:
        arg = re.match(r"([a-z_]+)\s*=\s*", rest)
        if not arg or arg[1] in fields:
            raise ValueError("ambiguous argument")
        key = arg[1]
        rest = rest[arg.end():]
        token = re.match(r"""(['"])(.*?)\1|(\([^()]*\)|\[[^\[\]]*\]|<point>[^<>]*</point>|[a-z]+)""", rest)
        if not token:
            if name not in ("click", "long_press") or fields or rest[:1] not in ("'", '"'):
                raise ValueError("missing action argument")
            value = rest[1:].strip()
            if value.endswith(")") and not value.startswith("("):
                value = value[:-1]
            rest = ""
        else:
            value = token[2] if token[1] else token[3]
            rest = rest[token.end():].strip()
            if rest == ")":
                rest = ""
            elif rest.startswith(",") and rest[1:].strip():
                rest = rest[1:].strip()
            elif rest:
                raise ValueError("trailing action data")
        fields[key] = value

    def take(keys):
        selected = [k for k in fields if k in keys]
        if len(selected) != 1:
            raise ValueError("missing or conflicting coordinates")
        return coordinate(fields.pop(selected[0]), width, height)

    if name == "drag":
        params = dict(start_point=take(_START), end_point=take(_END))
        if params["start_point"] == params["end_point"]:
            raise ValueError("empty drag")
    else:
        params = dict(point=take(_START))
        if name == "scroll":
            direction = fields.pop("direction", "").lower()
            if direction not in ("up", "down", "left", "right"):
                raise ValueError("invalid direction")
            params["direction"] = direction
    if fields:
        raise ValueError("unexpected argument")
    return params


class VerifiedAgent(UITarsAgent):
    def parse_response(self, response_text):
        parsed = self._parse_llm_output(response_text)
        name = parsed["action"].lower()
        if name not in ("click", "long_press", "drag", "scroll"):
            return super().parse_response(response_text)
        try:
            params = canonical(name, parsed["raw_action"], self._smart_w, self._smart_h)
            action = self.parse_action(name, params, thought=parsed["think"], raw_response=response_text)
            if name == "drag" and action.data["point1"] == action.data["point2"]:
                raise ValueError("empty normalized drag")
            return action
        except (ValueError, OverflowError, KeyError):
            return Action(ActionType.NOOP, {"invalid_coordinate": name})
