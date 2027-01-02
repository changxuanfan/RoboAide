"""A very small structure validator (standard library only) for task files and RPC messages. Errors carry the path, the expectation and
"did you mean X".

How a schema is written (a Python dict):
  {"type": "dict", "keys": {name: schema}, "required": [name], "extra": False}     dict; extra=True allows extra keys
  {"type": "dict", "values": schema}                                            any keys, values of one kind
  {"type": "list", "items": schema, "min": 1}
  {"type": "str" | "int" | "num" | "bool" | "any", "enum": [...], "min": x, "max": y, "pattern": regex}
  {"type": ["str", "null"]}                                                     one of several types
"""

import difflib
import re


class SchemaError(ValueError):
    """Validation failed. errors is [(path, explanation)]."""

    def __init__(self, errors, what=""):
        self.errors = list(errors)
        super().__init__((what + ": " if what else "") + "; ".join(f"{p or '<root>'}: {m}" for p, m in self.errors))


_TYPES = {"str": str, "int": int, "num": (int, float), "bool": bool, "dict": dict, "list": list, "null": type(None)}
_NAMES = {
    "str": "a string",
    "int": "an integer",
    "num": "a number",
    "bool": "a boolean",
    "dict": "a dict",
    "list": "a list",
    "null": "null",
    "any": "anything",
}


def suggest(word, options):
    m = difflib.get_close_matches(str(word), [str(o) for o in options], n=1, cutoff=0.5)
    return f" (did you mean {m[0]!r}?)" if m else ""


def _is(v, t):
    if t == "any":
        return True
    if t in ("int", "num") and isinstance(v, bool):
        return False
    return isinstance(v, _TYPES[t])


def check(v, s, path="", errors=None):
    """Validates v and returns a list of errors [(path, explanation)]; an empty list means it passed."""
    errors = [] if errors is None else errors
    types = s.get("type", "any")
    types = [types] if isinstance(types, str) else list(types)
    t = next((x for x in types if _is(v, x)), None)
    if t is None:
        errors.append(
            (path, f"should be {' or '.join(_NAMES[x] for x in types)}, got {type(v).__name__} ({str(v)[:40]!r})")
        )
        return errors
    if "enum" in s and v not in s["enum"]:
        errors.append((path, f"value {v!r} is not one of the allowed values: {s['enum']}{suggest(v, s['enum'])}"))
    if t in ("int", "num"):
        if "min" in s and v < s["min"]:
            errors.append((path, f"{v} is below the minimum {s['min']}"))
        if "max" in s and v > s["max"]:
            errors.append((path, f"{v} is above the maximum {s['max']}"))
    if t == "str":
        if "pattern" in s and not re.fullmatch(s["pattern"], v):
            errors.append((path, f"{v!r} does not match the pattern {s['pattern']}"))
        if "max" in s and len(v) > s["max"]:
            errors.append((path, f"string length {len(v)} exceeds the maximum {s['max']}"))
    if t == "list":
        if len(v) < s.get("min", 0):
            errors.append((path, f"needs at least {s['min']} items, got {len(v)} item(s)"))
        if "max" in s and len(v) > s["max"]:
            errors.append((path, f"at most {s['max']} items, got {len(v)} item(s)"))
        if "items" in s:
            for i, x in enumerate(v):
                check(x, s["items"], f"{path}[{i}]", errors)
    if t == "dict":
        keys = s.get("keys")
        if keys is not None:
            for k in s.get("required", ()):
                if k not in v:
                    errors.append((path, f"missing required key {k!r}"))
            for k, x in v.items():
                if k in keys:
                    check(x, keys[k], f"{path}.{k}" if path else str(k), errors)
                elif not s.get("extra", False):
                    errors.append((path, f"unknown key {k!r}{suggest(k, keys)}; the keys are {sorted(keys)}"))
        if "values" in s:
            for k, x in v.items():
                check(x, s["values"], f"{path}.{k}" if path else str(k), errors)
    return errors


def validate(v, s, what=""):
    errors = check(v, s)
    if errors:
        raise SchemaError(errors, what)
    return v


# A small subset of JSON Schema (for tool arguments)
def _short(v, n=80):
    """A value for an error message: its repr, cut to n characters (a model may send megabytes)."""
    r = repr(v)
    return r if len(r) <= n else r[:n] + f"... ({len(r)} characters)"


def check_json_schema(v, s, path="", errors=None):
    """Validates against the common subset of JSON Schema (type / properties / required / additionalProperties / enum / items / minimum /
    maximum / maxLength / minItems). Tool arguments are described in standard JSON Schema (it is what the model APIs want), and the server checks them
    with this function before running a tool."""
    errors = [] if errors is None else errors
    t = s.get("type")
    ok = {
        "object": lambda x: isinstance(x, dict),
        "array": lambda x: isinstance(x, list),
        "string": lambda x: isinstance(x, str),
        "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool),
        "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
        "boolean": lambda x: isinstance(x, bool),
        None: lambda x: True,
    }[t](v)
    if not ok:
        errors.append((path, f"must be {t}, got {type(v).__name__}"))
        return errors
    if "enum" in s and v not in s["enum"]:
        errors.append(
            (
                path,
                f"{_short(v)} is not one of the allowed values {s['enum']}{suggest(v, s['enum']) if len(str(v)) <= 80 else ''}",
            )
        )
    if t in ("number", "integer"):
        if "minimum" in s and v < s["minimum"]:
            errors.append((path, f"{v} is below the minimum {s['minimum']}"))
        if "maximum" in s and v > s["maximum"]:
            errors.append((path, f"{v} is above the maximum {s['maximum']}"))
    if t == "string" and "maxLength" in s and len(v) > s["maxLength"]:
        errors.append((path, f"the string has {len(v)} characters, more than the maximum {s['maxLength']}"))
    if t == "array" and len(v) < s.get("minItems", 0):
        errors.append((path, f"expected at least {s['minItems']} item(s)"))
    if t == "array" and "items" in s:
        for i, x in enumerate(v):
            check_json_schema(x, s["items"], f"{path}[{i}]", errors)
    if t == "object":
        props = s.get("properties", {})
        for k in s.get("required", ()):
            if k not in v:
                errors.append((path, f"required argument {k!r} is missing"))
        for k, x in v.items():
            if k in props:
                check_json_schema(x, props[k], f"{path}.{k}" if path else k, errors)
            elif s.get("additionalProperties", True) is False:
                errors.append(
                    (
                        path,
                        f"unknown argument {_short(k)}{suggest(k, props) if len(str(k)) <= 80 else ''}; the arguments are {sorted(props)}",
                    )
                )
    return errors
