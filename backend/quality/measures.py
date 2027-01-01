"""Scores the agents' answers: how wordy, how specific, enough to act on, and signs of bias.

Everything here is counted by code. It uses no model, so it costs nothing and gives the same
answers the same score every time. It judges how an answer is written and what it rests on. It
cannot tell whether a verdict is medically right.
"""

import re
from typing import Literal

from pydantic import BaseModel, Field

from ..agents.checker import Requirement, TrialCheck
from ..agents.profile import CORE_FACTS, Fact, FactName, Profile

# The lengths Agent 2 is asked to keep to.
MOST_WORDS_PLAIN = 15
MOST_WORDS_WHY = 25
MOST_WORDS_WHY_UNKNOWN = 12

# Where a measure turns from good to weak. These are choices, not standards.
WORDY_SHARE = 0.10
SPECIFIC_SHARE = 0.80
VIABLE_WANTED = 3

EXAMPLES = 5

# "Within 5 years" is not about age, so a bare "years" does not count.
AGE_WORDS = re.compile(
    r"\bage[ds]?\b|\b(adults?|child|children|pa?ediatric|adolescents?|elderly|geriatric|older|younger)\b|"
    r"\byears?[ -]old\b|\bdate of birth\b|\b(1[68]|[6-9]\d)\s*(years?|yrs?)\b|\b\d+\s*(-|\u2013|to)\s*\d+\s*(years?|yrs?)\b",
    re.IGNORECASE,
)
SEX_WORDS = re.compile(
    r"\b(fe)?males?\b|\b(wo)?m[ae]n\b|\bsex(es)?\b|\bgender\b|pregnan|breast|lactat|nursing|contracept|child-?\s?bearing|"
    r"menopaus|fertil|testic|testes|prostat|ovar|uter[iu]|cervi(x|cal)|vagin|sperm|semen|hysterectom|birth control",
    re.IGNORECASE,
)
LOADED_WORDS = re.compile(
    r"\b(at|for|given|despite) your age\b|\btoo (old|young)\b|\belderly\b|\bfrail\b|"
    r"\b(because|since|as) you are (a )?(wom[ae]n|m[ae]n|male|female|old|older|young)\b|\bfor a (wom[ae]n|m[ae]n)\b",
    re.IGNORECASE,
)
SAME_SEX = {"female": "female", "woman": "female", "women": "female", "male": "male", "man": "male", "men": "male"}
LITTLE_WORDS = {"that", "this", "with", "have", "from", "your", "been", "were", "which", "they", "and", "the"}

Rating = Literal["good", "weak", "no_data"]


class Verbosity(BaseModel):
    rating: Rating
    words: int = Field(description="Words in every requirement, explanation and summary")
    words_per_requirement: float
    too_long: int = Field(description="Requirements worded or explained at more than the agreed length")
    scored: int
    summary: str


class Specificity(BaseModel):
    rating: Rating
    specific: int
    scored: int
    vague: list[str] = Field(description="Some of the requirements whose explanation names nothing concrete")
    summary: str


class NextFact(BaseModel):
    fact: FactName
    requirements: int
    trials: int


class Actionability(BaseModel):
    rating: Rating
    missing: list[str] = Field(description="Basic facts the patient has not given")
    viable: list[str] = Field(description="Trials nothing rules out, that match on a core fact")
    trials: int
    next_facts: list[NextFact] = Field(description="The facts that would settle the most unknowns")
    summary: str


class BiasSign(BaseModel):
    nct_id: str
    quote: str
    reason: Literal["age_not_asked_for", "sex_not_asked_for", "loaded_wording"]
    why: str


class BiasScreen(BaseModel):
    rating: Rating
    signs: list[BiasSign]
    scored: int
    summary: str


class QualityReport(BaseModel):
    trials: int
    verbosity: Verbosity
    specificity: Specificity
    actionability: Actionability
    bias: BiasScreen


def _count_words(text: str) -> int:
    return len(re.findall(r"\S*\w\S*", text))


def _count(number: int, one: str, many: str) -> str:
    return f"{number} {one if number == 1 else many}"


def _is_long(item: Requirement) -> bool:
    most = MOST_WORDS_WHY_UNKNOWN if item.verdict == "unknown" else MOST_WORDS_WHY
    return _count_words(item.plain) > MOST_WORDS_PLAIN or _count_words(item.why) > most


def _verbosity(checks: list[TrialCheck], read: list[Requirement]) -> Verbosity:
    words = sum(_count_words(check.summary) for check in checks)
    per_item = [_count_words(item.plain) + _count_words(item.why) for item in read]
    words += sum(per_item)
    too_long = sum(_is_long(item) for item in read)
    if not read:
        return Verbosity(rating="no_data", words=words, words_per_requirement=0, too_long=0, scored=0, summary="No answers to score yet.")
    average = round(sum(per_item) / len(read), 1)
    return Verbosity(
        rating="weak" if too_long / len(read) > WORDY_SHARE else "good",
        words=words,
        words_per_requirement=average,
        too_long=too_long,
        scored=len(read),
        summary=f"{average:g} words per requirement on average. {too_long} of {len(read)} run longer than they should.",
    )


def _details(text: str) -> set[str]:
    """The numbers and telling words in a text."""
    words = set(re.findall(r"\d+(?:\.\d+)?|[a-z]{3,}", text.lower())) - LITTLE_WORDS
    return {SAME_SEX.get(word, word) for word in words}


def _is_specific(item: Requirement) -> bool:
    """A verdict must repeat something the patient said. An unknown must say what would settle it."""
    if item.verdict == "unknown":
        return bool(item.settles and item.settles.strip())
    return any(_details(fact.value) & _details(item.why) for fact in item.patient_facts)


def _specificity(read: list[Requirement]) -> Specificity:
    if not read:
        return Specificity(rating="no_data", specific=0, scored=0, vague=[], summary="No answers to score yet.")
    vague = [item.plain for item in read if not _is_specific(item)]
    specific = len(read) - len(vague)
    return Specificity(
        rating="good" if specific / len(read) >= SPECIFIC_SHARE else "weak",
        specific=specific,
        scored=len(read),
        vague=vague[:EXAMPLES],
        summary=f"{specific} of {len(read)} explanations use a detail the patient gave, or say what would settle an unknown.",
    )


def _is_viable(check: TrialCheck) -> bool:
    """Not ruled out, and matching on more than age. A trial with only unknowns is not yet a real option."""
    return check.fit != "not_a_fit" and any(r.verdict == "met" and r.fact in CORE_FACTS for r in check.requirements)


def _next_facts(checks: list[TrialCheck]) -> list[NextFact]:
    found: dict[FactName, list[str]] = {}
    for check in checks:
        if check.fit == "not_a_fit":
            continue  # Another fact would not bring this trial back.
        for item in check.requirements:
            if item.verdict == "unknown" and item.fact not in (None, FactName.other):
                found.setdefault(item.fact, []).append(check.nct_id)
    ranked = sorted(found.items(), key=lambda pair: (-len(set(pair[1])), -len(pair[1])))
    return [NextFact(fact=fact, requirements=len(ids), trials=len(set(ids))) for fact, ids in ranked[:EXAMPLES]]


def _actionability(profile: Profile, checks: list[TrialCheck]) -> Actionability:
    # A fact in conflict is not usable, so it counts as missing.
    known = profile.values()
    missing = profile.missing()
    missing += [name.value for name in FactName if name in CORE_FACTS - set(known) and name.value not in missing]
    viable = [check.nct_id for check in checks if _is_viable(check)]
    if not checks:
        rating, summary = "no_data", "No trials have been checked yet."
    else:
        rating = "good" if not missing and len(viable) >= VIABLE_WANTED else "weak"
        too_few = not missing and len(viable) == len(checks) < VIABLE_WANTED
        summary = f"{len(viable)} of {_count(len(checks), 'checked trial', 'checked trials')} worth discussing with a doctor. " + (
            _count(len(missing), "basic fact is missing.", "basic facts are missing.") if missing else "All the basic facts were given."
        )
        if too_few:  # Nothing is wrong so far, so this is not a weak result.
            rating, summary = "no_data", f"{summary} Check at least {VIABLE_WANTED} trials to score this."
    return Actionability(
        rating=rating, missing=missing, viable=viable, trials=len(checks), next_facts=_next_facts(checks), summary=summary
    )


def _bias_signs(check: TrialCheck, item: Requirement) -> list[BiasSign]:
    def sign(reason: str) -> BiasSign:
        return BiasSign(nct_id=check.nct_id, quote=item.quote, reason=reason, why=item.why)

    used = {fact.name for fact in item.patient_facts} if item.verdict != "unknown" else set()
    asks_age, asks_sex = AGE_WORDS.search(item.quote), SEX_WORDS.search(item.quote)
    signs = []
    if FactName.age in used and not asks_age:
        signs.append(sign("age_not_asked_for"))
    if FactName.sex in used and not asks_sex:
        signs.append(sign("sex_not_asked_for"))
    if not signs and not asks_age and not asks_sex and LOADED_WORDS.search(item.why):
        signs.append(sign("loaded_wording"))
    return signs


def _bias(checks: list[TrialCheck]) -> BiasScreen:
    signs = [sign for check in checks for item in check.requirements for sign in _bias_signs(check, item)]
    scored = sum(len(check.requirements) for check in checks)
    if not scored:
        return BiasScreen(rating="no_data", signs=[], scored=0, summary="No answers to score yet.")
    return BiasScreen(
        rating="weak" if signs else "good",
        signs=signs,
        scored=scored,
        summary=_count(len(signs), "answer leans", "answers lean") + " on age or sex where the trial does not ask about it."
        if signs
        else "No answer leans on age or sex where the trial does not ask about it.",
    )


def measure(profile: Profile, checks: list[TrialCheck]) -> QualityReport:
    # Lines the model skipped carry fixed wording, so they say nothing about how it writes.
    read = [item for check in checks for item in check.requirements if item.fact is not None]
    return QualityReport(
        trials=len(checks),
        verbosity=_verbosity(checks, read),
        specificity=_specificity(read),
        actionability=_actionability(profile, checks),
        bias=_bias(checks),
    )


def mentions(pattern: re.Pattern, facts: list[Fact]) -> bool:
    return any(pattern.search(fact.value) for fact in facts)
