"""Reads cancer stages from free text. Good enough to order trials, not to rule one out."""

import re

from .models import Trial

_NUMBERS = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "i": 1, "ii": 2, "iii": 3, "iv": 4}
_ONE = r"(?:iv|iii|ii|i|[0-4])[abc]?\d?"
_JOIN = r"\s*(?:,\s*(?:or|and)\b|,|/|-|\u2013|\bto\b|\bor\b|\band\b|\bthrough\b)\s*(?:stages?\s+)?"
_STAGES = re.compile(rf"\bstages?\s+({_ONE}(?:{_JOIN}{_ONE})*)\b", re.IGNORECASE)
_RANGE = re.compile(r"-|\u2013|\bto\b|\bthrough\b", re.IGNORECASE)
_NEGATIVE = re.compile(r"\b(no|not|without|non|absence|exclud\w+|ineligible)\b", re.IGNORECASE)
# These have stages of their own, or are about another cancer than the one the trial studies.
_OTHER_ILLNESS = re.compile(r"\b(kidney|renal|ckd|fibrosis|ulcers?|heart|copd|other|another|prior|previous|history|except|unless)\b", re.IGNORECASE)
_SPREAD = re.compile(r"\b(?:distant |overt )*metasta(?:tic disease|ses|sis)\W*$", re.IGNORECASE)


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


def cancer_stage(text: str) -> str | None:
    """The stage named in an illness such as "stage 4 colon cancer", if there is exactly one and it is a cancer's."""
    found = list(_STAGES.finditer(text))
    if len(found) != 1 or len(stages_in(text)) != 1 or _NEGATIVE.search(text) or _OTHER_ILLNESS.search(text):
        return None
    return found[0][0]


def without_stage(text: str) -> str:
    """An illness without its stage, which a registry search does not need."""
    return " ".join(_STAGES.sub(" ", text).split()).strip(" ,;-")


def trial_stages(trial: Trial) -> tuple[set[int], set[int]]:
    """The stages a trial says it takes, and the ones it says it refuses."""
    parts = re.split(r"(?im)^\W*(?:key\s+)?(?:exclusion|non-inclusion|ineligibility)\b", trial.criteria, maxsplit=1)
    named: set[int] = set()
    vague: set[int] = set()
    refused: set[int] = set()
    lines = [(line, False) for line in (trial.title, *trial.conditions, *trial.keywords, *parts[0].splitlines())]
    lines += [(line, True) for line in "".join(parts[1:]).splitlines()]
    for line, excluding in lines:
        # One line can take some stages and refuse others, so each sentence is read on its own.
        for sentence in re.split(r"(?<=[.;])\s+", line):
            if excluding or _NEGATIVE.search(sentence):
                if not _OTHER_ILLNESS.search(sentence):
                    refused |= stages_in(sentence) | ({4} if _SPREAD.search(sentence) else set())
                continue
            named |= stages_in(sentence)
            if re.search(r"\bmetastatic\b", sentence, re.IGNORECASE):
                vague.add(4)
            if re.search(r"\b(advanced|unresectable)\b", sentence, re.IGNORECASE):
                vague |= {3, 4}
    # "Advanced" in a title says less than a stage number, or a refusal, in the criteria.
    return named or vague - refused, refused - named
