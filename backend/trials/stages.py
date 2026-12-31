"""Reads cancer stages from free text. Good enough to order trials, not to rule one out."""

import re

from .models import Trial

_NUMBERS = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "i": 1, "ii": 2, "iii": 3, "iv": 4}
_ONE = r"(?:iv|iii|ii|i|[0-4])[abc]?\d?"
_JOIN = r"\s*(?:,\s*(?:or|and)\b|,|/|-|\u2013|\bto\b|\bor\b|\band\b|\bthrough\b)\s*(?:stages?\s+)?"
_STAGES = re.compile(rf"\bstages?\s+({_ONE}(?:{_JOIN}{_ONE})*)\b", re.IGNORECASE)
_RANGE = re.compile(r"-|\u2013|\bto\b|\bthrough\b", re.IGNORECASE)
_NEGATIVE = re.compile(r"\b(no|not|without|non|absence|exclud\w+)\b", re.IGNORECASE)


def _number(text: str) -> int:
    return _NUMBERS[re.match(r"iv|iii|ii|i|[0-4]", text.lower()).group()]


def stages_in(text: str) -> set[int]:
    """Every stage named after the word "stage". A bare value such as "4" or "IIIB" counts too."""
    if re.fullmatch(_ONE, text.strip(), re.IGNORECASE):
        return {_number(text.strip())}
    found: set[int] = set()
    for match in _STAGES.finditer(text):
        last, end = None, 0
        for item in re.finditer(rf"\b{_ONE}\b", match[1], re.IGNORECASE):
            number = _number(item[0])
            is_range = last is not None and _RANGE.search(match[1][end : item.start()])
            found |= set(range(last, number + 1)) if is_range else {number}
            last, end = number, item.end()
    return found


def trial_stages(trial: Trial) -> set[int]:
    """The stages a trial says it takes, from its title, conditions, keywords and inclusion criteria."""
    inclusion = re.split(r"(?im)^\W*(?:key\s+)?(?:exclusion|non-inclusion|ineligibility)\b", trial.criteria)[0]
    found: set[int] = set()
    for line in [trial.title, *trial.conditions, *trial.keywords, *inclusion.splitlines()]:
        if _NEGATIVE.search(line):
            continue
        found |= stages_in(line)
        if re.search(r"\bmetastatic\b", line, re.IGNORECASE):
            found.add(4)
        if re.search(r"\b(advanced|unresectable)\b", line, re.IGNORECASE):
            found |= {3, 4}
    return found
