"""Scores a trial out of 100 and says why, so the order can always be explained.

Condition match counts for up to 45 points, distance 30, stage 15 and preferred phase 10.
A trial that names other stages, or tests no treatment, loses points, so it sinks but can still be seen.
"""

import re

from .models import SearchRequest, Trial
from .stages import trial_stages


OTHER_STAGE_PENALTY = 30
NO_TREATMENT_PENALTY = 30


def _words(text: str) -> str:
    return " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "


def _mentions(text: str, phrases: list[str]) -> bool:
    return any(_words(phrase) in _words(text) for phrase in phrases)


def score(trial: Trial, request: SearchRequest, miles: float) -> tuple[int, list[str]]:
    reasons = []
    if any(_mentions(condition, request.conditions) for condition in trial.conditions):
        points = 45
        reasons.append("Studies your condition")
    elif _mentions(trial.title, request.conditions) or any(_mentions(k, request.conditions) for k in trial.keywords):
        points = 30
        reasons.append("Names your condition in its title or keywords")
    else:
        points = 10
        reasons.append("Listed by the registry as related to your condition")

    stages, refused = trial_stages(trial) if request.stage is not None else (set(), set())
    if request.stage in refused:
        points -= OTHER_STAGE_PENALTY
        reasons.append(f"Seems to exclude stage {request.stage}, which is your stage")
    elif request.stage in stages:
        points += 15
        reasons.append(f"Takes stage {request.stage}")
    elif stages:
        points -= OTHER_STAGE_PENALTY
        named = " and ".join(str(stage) for stage in sorted(stages))
        reasons.append(f"Seems to be for stage {named}, and you are stage {request.stage}")
    elif request.stage is not None:
        points += 5

    if trial.purpose not in (None, "TREATMENT"):
        points -= NO_TREATMENT_PENALTY
        reasons.append(f"Does not test a treatment. Its purpose is {trial.purpose.replace('_', ' ').lower()}")

    points += round(30 * max(0.0, 1 - miles / request.travel_miles))
    reasons.append("Less than a mile away" if miles < 1 else f"About {miles:.0f} miles away")

    if set(trial.phases) & set(request.preferred_phases):
        points += 10
        reasons.append("In a phase you prefer")
    return max(points, 0), reasons
