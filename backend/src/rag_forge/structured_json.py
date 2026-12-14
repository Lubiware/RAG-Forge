"""Strict JSON decoding for bounded query input and provider output."""

import json
from typing import NoReturn


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON fields")
    return fields


def _reject_constant(_constant: str) -> NoReturn:
    raise ValueError("Nonstandard JSON constant")


def load_json(content: str) -> object:
    return json.loads(
        content, object_pairs_hook=_unique_fields, parse_constant=_reject_constant
    )
