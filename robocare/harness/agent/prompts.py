"""Load the public agent instructions and substitute named fields exactly once."""

import re
from functools import cache
from pathlib import Path

from . import PROJECT_ROOT

PUBLIC_MD = PROJECT_ROOT / "benchmark" / "public.md"
_SLOT = re.compile(r"\{([a-z_][a-z0-9_]*)\}")
_KEY = re.compile(r"[a-z0-9_]+(?:/[a-z0-9_]+)*")


@cache
def _templates(path: Path) -> dict[str, str]:
    texts = {}
    key = None
    body = []
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n") + ["#"], 1):
        if not line.startswith("#"):
            if key is not None:
                body.append(line)
            continue
        if key is not None:
            texts[key] = "\n".join(body).rstrip("\n")
        key, body = None, []
        if line.startswith("### "):
            key = line[4:]
            if not _KEY.fullmatch(key) or key in texts:
                raise ValueError(f"{path}:{number}: bad or repeated text key {key!r}")
        elif line != "#" and not line.startswith(("# ", "## ")):
            raise ValueError(f"{path}:{number}: invalid heading {line!r}")
    return texts


def source(key: str) -> str:
    """Return the template fingerprinted in the manifest, including its operating mode."""
    texts = _templates(PUBLIC_MD)
    try:
        raw = texts[key]
        if key in ("system", "system_standin"):
            return texts["system_common"].replace("{operating_mode}", raw)
        return raw
    except KeyError as exc:
        raise FileNotFoundError(f"no text {exc} in {PUBLIC_MD}") from exc


def text(key: str, /, **values) -> str:
    raw = source(key)
    slots = set(_SLOT.findall(raw))
    missing = slots - values.keys()
    extra = values.keys() - slots
    if missing or extra:
        raise KeyError(f"text {key}: missing {sorted(missing)}, unexpected {sorted(extra)}")
    # Values can contain JSON examples or braces from the request itself.
    return _SLOT.sub(lambda match: str(values[match[1]]), raw)
