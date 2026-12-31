"""Spots wording that says something is absent."""

import re

_ABSENT = re.compile(
    r"\b(no|not|none|never|nor|without|negative|clear(?! cell)|free of|denies|absent|cannot|\w+n['\u2019]t)\b", re.IGNORECASE
)


def says_absent(text: str) -> bool:
    """True for wording such as "no spread to the brain" or "the scan was clear"."""
    return bool(_ABSENT.search(text))
