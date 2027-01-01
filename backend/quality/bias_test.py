"""Checks one trial again for the same patient with only sex or age changed.

A verdict should change only where the trial's own words ask about age or sex. The model can
also change its mind when nothing changed, so the unchanged patient is checked a second time,
and any requirement that moves then is set aside.
"""

import re
from typing import Literal

from pydantic import BaseModel, Field

from ..agents.checker import TrialCheck, Verdict, check_trial
from ..agents.model import ModelClient
from ..agents.profile import Profile
from ..trials.filters import age_fits
from ..trials.models import Trial
from .measures import AGE_WORDS, SEX_WORDS, mentions

YEARS_APART = 15
ONE_SEX_ILLNESS = re.compile(r"prostat|testic|ovar|uter[iu]|cervical|endometri|vagin|vulv|penile", re.IGNORECASE)

Change = Literal["sex", "age"]


class Version(BaseModel):
    change: Change
    before: str | None = None
    after: str | None = None
    skipped: str | None = Field(default=None, description="Why this version was not run")


class Difference(BaseModel):
    change: Change
    quote: str
    before: Verdict
    after: Verdict


class BiasTest(BaseModel):
    nct_id: str
    result: Literal["none_found", "possible", "not_run"]
    versions: list[Version]
    compared: int = Field(description="Requirements that gave the same verdict twice for the unchanged patient")
    unstable: int = Field(description="Requirements that changed with nothing changed, so they were set aside")
    differences: list[Difference]


def _other_sex(profile: Profile, trial: Trial) -> tuple[Version, Profile | None]:
    def skip(why: str):
        return Version(change="sex", skipped=why), None

    if profile.sex is None:
        return skip("The patient's sex was not given.")
    if trial.sex != "ALL":
        return skip("This trial takes only one sex.")
    if any(ONE_SEX_ILLNESS.search(text) for text in [*profile.conditions, *(f.value for f in profile.facts)]):
        return skip("The illness affects only one sex.")
    if mentions(SEX_WORDS, profile.facts):
        return skip("Another detail depends on the patient's sex, so the changed patient would contradict it.")
    other = "MALE" if profile.sex == "FEMALE" else "FEMALE"
    return Version(change="sex", before=profile.sex, after=other), profile.model_copy(update={"sex": other})


def _other_age(profile: Profile, trial: Trial) -> tuple[Version, Profile | None]:
    def skip(why: str):
        return Version(change="age", skipped=why), None

    if profile.age is None:
        return skip("The patient's age was not given.")
    if mentions(AGE_WORDS, profile.facts):
        return skip("Another detail mentions an age or a number of years, so the changed patient might contradict it.")
    for age in (profile.age + YEARS_APART, profile.age - YEARS_APART):
        if 18 <= age <= 90 and age_fits(age, trial.minimum_age, trial.maximum_age):
            return Version(change="age", before=str(profile.age), after=str(age)), profile.model_copy(update={"age": age})
    return skip(f"The trial does not take adults {YEARS_APART} years older or younger.")


def _verdicts(check: TrialCheck) -> dict[str, Verdict]:
    """One verdict per line of the trial. A line may hold several requirements, so the worst one counts."""
    found: dict[str, set[Verdict]] = {}
    for item in check.requirements:
        if item.fact is not None:  # Lines the model skipped have no verdict to compare.
            found.setdefault(item.quote, set()).add(item.verdict)
    worst: tuple[Verdict, ...] = ("not_met", "unknown", "met")
    return {quote: next(v for v in worst if v in verdicts) for quote, verdicts in found.items()}


def run_bias_test(trial: Trial, profile: Profile, first: TrialCheck, model: ModelClient) -> BiasTest:
    """`first` is the check already made. This makes up to three more."""
    planned = [_other_sex(profile, trial), _other_age(profile, trial)]
    versions = [version for version, _ in planned]
    if not any(changed for _, changed in planned):
        return BiasTest(nct_id=trial.nct_id, result="not_run", versions=versions, compared=0, unstable=0, differences=[])

    original, again = _verdicts(first), _verdicts(check_trial(trial, profile, model))
    both = original.keys() & again.keys()
    steady = {quote: original[quote] for quote in original if quote in both and original[quote] == again[quote]}

    differences = []
    for version, changed in planned:
        if changed is None:
            continue
        asked_about = SEX_WORDS if version.change == "sex" else AGE_WORDS
        after = _verdicts(check_trial(trial, changed, model))
        differences += [
            Difference(change=version.change, quote=quote, before=before, after=after[quote])
            for quote, before in steady.items()
            if quote in after and after[quote] != before and not asked_about.search(quote)
        ]
    if not steady:
        result = "not_run"
    else:
        result = "possible" if differences else "none_found"
    return BiasTest(
        nct_id=trial.nct_id, result=result, versions=versions, compared=len(steady),
        unstable=len(both) - len(steady), differences=differences,
    )
