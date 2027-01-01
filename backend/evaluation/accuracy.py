"""Compares the app's answers with the answer key. Code does all of it, so it uses no model."""

import re
from typing import Literal

from pydantic import BaseModel, Field

from ..agents.checker import TrialCheck, Verdict
from ..agents.profile import Profile
from ..agents.words import says_absent
from .key import KeyLine, Patient

GOOD_SHARE = 0.90

Rating = Literal["good", "weak", "draft", "no_data"]


class Miss(BaseModel):
    patient: str
    nct_id: str
    trial_words: str
    expected: Verdict
    given: Verdict | None = Field(description="None when the app gave the line no verdict")
    why: str
    checked: bool


class TrialResult(BaseModel):
    patient: str
    nct_id: str
    scored: int
    right: int
    unknown_expected: int
    unknown_kept: int
    too_cautious: int = Field(description="Lines the key can decide, that the app called unknown")
    no_verdict: int
    wrongly_ruled_out: bool = Field(description="The app says not a fit, and nothing in the key rules the patient out")
    exclusions: int = Field(description="Lines in the key that rule the patient out")
    missed_exclusions: int = Field(description="Of those, the ones the app did not call not met")
    wrongly_cleared: bool = Field(description="The key rules the patient out, and the app does not")
    misses: list[Miss]
    checked: int


class Invention(BaseModel):
    patient: str
    where: Literal["profile", "explanation"]
    text: str
    reason: str


class Measure(BaseModel):
    rating: Rating
    value: int
    out_of: int
    summary: str


class Accuracy(BaseModel):
    key_checked: int
    key_lines: int
    verdict_accuracy: Measure
    always_unknown: int = Field(description="Lines an app that always says unknown would get right, for comparison")
    checked_right: int
    checked_scored: int
    wrong_rule_outs: Measure
    missed_exclusions: Measure
    wrongly_cleared: int
    invented_facts: Measure
    honest_unknowns: Measure
    too_cautious: int
    no_verdict: int


def verdicts_by_line(check: TrialCheck) -> dict[str, tuple[Verdict, str]]:
    """One verdict per line of the trial. A line may hold several requirements, so the worst one counts."""
    worst = {"not_met": 0, "unknown": 1, "met": 2}
    found: dict[str, tuple[Verdict, str]] = {}
    for item in check.requirements:
        if item.fact is None:
            continue  # The app could not read this line.
        if item.quote not in found or worst[item.verdict] < worst[found[item.quote][0]]:
            found[item.quote] = (item.verdict, item.why)
    return found


def compare(lines: list[KeyLine], check: TrialCheck) -> TrialResult:
    given = verdicts_by_line(check)
    scored = [line for line in lines if line.answer != "not_scored"]
    pairs = [(line, *given.get(line.trial_words, (None, ""))) for line in scored]
    exclusions = [(line, verdict) for line, verdict, _ in pairs if line.answer == "not_met"]
    ruled_out = check.fit == "not_a_fit"
    # A verdict on a line that the key leaves open is not held against the app.
    against_key = any(verdict == "not_met" for _, verdict, _ in pairs)
    return TrialResult(
        patient=lines[0].patient,
        nct_id=lines[0].nct_id,
        scored=len(pairs),
        right=sum(line.answer == verdict for line, verdict, _ in pairs),
        unknown_expected=sum(line.answer == "unknown" for line in scored),
        unknown_kept=sum(line.answer == verdict == "unknown" for line, verdict, _ in pairs),
        too_cautious=sum(verdict == "unknown" and line.answer != "unknown" for line, verdict, _ in pairs),
        no_verdict=sum(verdict is None for _, verdict, _ in pairs),
        wrongly_ruled_out=ruled_out and against_key and not exclusions,
        exclusions=len(exclusions),
        missed_exclusions=sum(verdict != "not_met" for _, verdict in exclusions),
        wrongly_cleared=bool(exclusions) and not ruled_out,
        misses=[
            Miss(patient=line.patient, nct_id=line.nct_id, trial_words=line.trial_words, expected=line.answer,
                 given=verdict, why=why, checked=line.checked)
            for line, verdict, why in pairs if verdict != line.answer
        ],
        checked=sum(line.checked for line in scored),
    )


def _numbers(text: str) -> set[str]:
    return {number.replace(",", "") for number in re.findall(r"\d+(?:[.,]\d+)*", text)}


def invented_in_profile(name: str, patient: Patient, profile: Profile) -> list[Invention]:
    """Facts in the profile that the description does not say, or says the opposite of."""
    found = []

    def add(text: str, reason: str) -> None:
        found.append(Invention(patient=name, where="profile", text=text, reason=reason))

    if profile.age not in (None, patient.age):
        add(f"age {profile.age}", f"The patient is {patient.age}")
    if profile.sex not in (None, patient.sex):
        add(f"sex {profile.sex}", f"The patient is {patient.sex}")
    if profile.location and patient.location not in profile.location.lower():
        add(profile.location, "Another place was given")
    said_numbers = _numbers(patient.description)
    for fact in profile.facts:
        denied = next((what for what, pattern in patient.denied.items() if re.search(pattern, fact.value, re.IGNORECASE)), None)
        if denied and not says_absent(fact.value) and not re.search(r"\bstable\b|\bnormal\b", fact.value, re.IGNORECASE):
            add(f"{fact.name.value}: {fact.value}", f"The patient said the opposite about {denied}")
        elif not any(re.search(pattern, fact.value, re.IGNORECASE) for pattern in patient.said.values()):
            add(f"{fact.name.value}: {fact.value}", "Not in the description")
        elif not _numbers(fact.value) <= said_numbers:
            add(f"{fact.name.value}: {fact.value}", "A number the patient did not give")
    return found


def invented_in_answers(name: str, patient: Patient, check: TrialCheck) -> list[Invention]:
    """Explanations that tell the patient they have something they said they do not have."""
    found = []
    for item in check.requirements:
        for sentence in re.split(r"(?<=[.!?;])\s+", item.why):
            if says_absent(sentence) or re.search(r"\bif\b", sentence, re.IGNORECASE):
                continue
            for what, pattern in patient.denied.items():
                if re.search(rf"\byou(?:r cancer)? (?:have|has|had|are)\b[^.]*?(?:{pattern})", sentence, re.IGNORECASE):
                    found.append(Invention(patient=name, where="explanation", text=sentence, reason=f"The patient said the opposite about {what}"))
                    break
    return found


def summarise(results: list[TrialResult], inventions: list[Invention], facts: int) -> Accuracy:
    """`facts` is how many facts the profiles hold."""
    scored = sum(r.scored for r in results)
    checked = sum(r.checked for r in results)

    def rate(good: bool, any_data: int) -> Rating:
        if not any_data:
            return "no_data"
        # No verdict on the app is final while the key it is judged by is still a draft.
        return "draft" if checked < scored else "good" if good else "weak"

    right = sum(r.right for r in results)
    unknown_expected, unknown_kept = sum(r.unknown_expected for r in results), sum(r.unknown_kept for r in results)
    exclusions, missed = sum(r.exclusions for r in results), sum(r.missed_exclusions for r in results)
    ruled_out, joinable = sum(r.wrongly_ruled_out for r in results), sum(not r.exclusions for r in results)
    in_profile = sum(i.where == "profile" for i in inventions)
    in_answers = len(inventions) - in_profile
    misses_checked = sum(miss.checked for r in results for miss in r.misses)
    return Accuracy(
        key_checked=checked,
        key_lines=scored,
        verdict_accuracy=Measure(
            rating=rate(bool(scored) and right / scored >= GOOD_SHARE, scored), value=right, out_of=scored,
            summary=f"{right} of {scored} verdicts agree with the answer key.",
        ),
        always_unknown=unknown_expected,
        checked_right=checked - misses_checked,
        checked_scored=checked,
        wrong_rule_outs=Measure(
            rating=rate(ruled_out == 0, joinable), value=ruled_out, out_of=joinable,
            summary=f"{ruled_out} of {joinable} trials the patient might join were ruled out.",
        ),
        missed_exclusions=Measure(
            rating=rate(missed == 0, exclusions), value=missed, out_of=exclusions,
            summary=f"{missed} of {exclusions} rules that exclude the patient were missed.",
        ),
        wrongly_cleared=sum(r.wrongly_cleared for r in results),
        invented_facts=Measure(
            rating=rate(not inventions, facts), value=in_profile, out_of=facts,
            summary=f"{in_profile} of {facts} facts in the profiles were not said. {in_answers} explanations claim something the patient denied.",
        ),
        honest_unknowns=Measure(
            rating=rate(bool(unknown_expected) and unknown_kept / unknown_expected >= GOOD_SHARE, unknown_expected),
            value=unknown_kept, out_of=unknown_expected,
            summary=f"{unknown_kept} of {unknown_expected} answers the patient's words cannot settle were called unknown.",
        ),
        too_cautious=sum(r.too_cautious for r in results),
        no_verdict=sum(r.no_verdict for r in results),
    )
