"""Historical vault scanning is retired; pure comparison functions remain."""

from __future__ import annotations

import itertools
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HYGIENE_SCHEMA = "entroly.vault-hygiene.v1"

_WORD_RE = re.compile(r"[a-z0-9_]+")
_STOP = frozenset(
    "the a an is are was were be been being to of in on for with and or not "
    "no it its this that these those uses use used by at as from".split()
)


def _content_tokens(text: str) -> frozenset[str]:
    return frozenset(
        w for w in _WORD_RE.findall(text.lower()) if w not in _STOP and len(w) > 2
    )


def _source_exists(source: str, known_paths: set[str]) -> bool:
    """Whether a belief's cited source still resolves to a real file.

    ``known_paths`` is the suffix index built by ``vault._path_suffix_index``,
    shared with the retraction path so both answer this question identically.
    A source is stored relative to whichever directory was compiled and the
    belief does not record which one, so `helper.py` and `scripts/helper.py`
    can name the same file; suffix matching resolves both. Anything
    unparseable counts as present -- this answer is used to discard a belief,
    so it must never guess.
    """

    from .vault import _is_path_like

    raw = source.split(":", 1)[0].replace("\\", "/").strip().lstrip("./")
    if not _is_path_like(raw):
        return True  # a sentinel such as `unknown`, not a file reference
    return raw in known_paths


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class VaultHygiene:
    def __init__(self, *args: Any, **kwargs: Any):
        pass

    def scan(self) -> dict[str, Any]:
        return {"schema": HYGIENE_SCHEMA, "status": "removed", "measurement_available": False}
