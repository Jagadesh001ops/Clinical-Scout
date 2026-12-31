"""Runs both agents once on an invented patient and looks for mistakes they have made before.

    python -m backend.scripts.agents_check

It needs your Groq key and the live registry. It prints what each agent produced and the
tokens used, and it fails if a known mistake comes back.
"""

import re
import sys

from ..agents.checker import Requirement, TrialCheck, check_trial
from ..agents.errors import ModelUnavailable
from ..agents.intake import find_trials, read_description
from ..agents.model import ModelClient
from ..agents.profile import FactName, Profile
from ..agents.words import says_absent
from ..trials.client import RegistryClient
from ..trials.errors import SearchUnavailable
from ..trials.models import RankedTrial

DESCRIPTION = (
    "I am a 58 year old woman in Chicago, IL with stage 4 colon cancer that has spread to my liver. "
    "I have had two chemotherapy treatments, FOLFOX and then FOLFIRI, and the last one ended in November. "
    "My ECOG status is 1. A brain scan in the spring was clear. I can travel up to 50 miles."
)

# Things the description says nothing about, so no verdict on them can be "met".
NEVER_MENTIONED = re.compile(r"transplant|\bhiv\b|hepatitis|pregnan|neuropath|seizure|transfusion", re.IGNORECASE)
BRAIN_CLAIM = re.compile(r"\byou(r| have)\b[^.]*\bbrain\b[^.]*\b(metasta|cancer|tumou?r|spread)", re.IGNORECASE)


def about_another_line(item: Requirement) -> bool:
    """True when an answer shares no telling word with the trial's words shown beside it."""

    def telling(text: str) -> set[str]:
        return {word[:5] for word in re.findall(r"[a-z]{4,}|\d+", text.lower())} - {"your", "have", "must", "with", "that", "patie"}

    return not telling(item.plain) & telling(item.quote)


def mistakes(profile: Profile, conditions: list[str], top: RankedTrial, result: TrialCheck) -> list[tuple[bool, str]]:
    """Each known mistake, and whether this run was free of it."""
    brain = [f for f in profile.facts if f.name == FactName.spread and "brain" in f.value.lower()]
    claims = [r for r in result.requirements if BRAIN_CLAIM.search(r.why) and not says_absent(r.why)]
    silent = [r for r in result.requirements if r.verdict == "met" and NEVER_MENTIONED.search(r.quote)]
    unread = [r for r in result.requirements if r.fact is None]
    # Agent 2 reads the criteria itself, so this also catches a trial that the ranking misread.
    by_stage = [r for r in result.requirements if r.verdict == "not_met" and r.fact == FactName.stage]
    by_stage += [reason for reason in top.reasons if reason.startswith("Seems to")]
    terse = [r for r in result.requirements if len(r.why.split()) < 3]
    decided = [r for r in result.requirements if r.verdict != "unknown"]
    misplaced = [r for r in decided if all(f.name == FactName.other for f in r.patient_facts) and r.fact != FactName.other]
    shifted = [r for r in result.requirements if r.fact is not None and about_another_line(r)]
    return [
        (profile.stage() == 4, "The stage was read as 4"),
        (all(says_absent(f.value) for f in brain), "The clear brain scan was not saved as spread to the brain"),
        (not claims, "No explanation says the cancer is in the brain"),
        (not any("liver" in c.lower() for c in conditions), "The liver was not searched as a separate illness"),
        (len(conditions) > 1, "The broader name of the illness was searched too"),
        (not by_stage, "The top trial does not rule out the patient's stage"),
        (not terse, f"Every answer has an explanation ({len(terse)} do not)"),
        (not misplaced, "Every decided answer shows the fact it is about"),
        (top.trial.purpose in (None, "TREATMENT"), "The top trial tests a treatment"),
        # In three real runs, no well-matched answer lacked a shared word.
        (len(shifted) <= len(result.requirements) * 0.05, f"Answers match the lines beside them ({len(shifted)} look unrelated)"),
        (not silent, "Nothing the patient left out was marked as met"),
        (not unread, f"Every line was read ({len(unread)} of {len(result.requirements)} were not)"),
    ]


def main() -> int:
    model, registry = ModelClient(), RegistryClient()
    try:
        profile = read_description(DESCRIPTION, model)
        print("AGENT 1: profile")
        print(f"  age {profile.age}, sex {profile.sex}, {profile.location}, up to {profile.travel_miles} miles")
        for fact in profile.facts:
            print(f"  {fact.name.value}: {fact.value} ({fact.source})")
        print(f"  still missing: {', '.join(profile.missing()) or 'nothing'}")

        intake_tokens = model.tokens_used
        found = find_trials(profile, model, registry)
        print("\nAGENT 1: searches")
        for search in found.tried:
            print(f"  {search.conditions} {search.terms}: {search.found_by_registry} found, {search.passed_filters} suit the limits")
        if not found.result.trials:
            print("  Nothing to check.")
            return 1

        top = found.result.trials[0]
        search_tokens = model.tokens_used - intake_tokens
        result = check_trial(top.trial, profile, model)
    except (ModelUnavailable, SearchUnavailable) as error:
        print(f"FAIL  {error}")
        return 1

    print(f"\nAGENT 2: {result.nct_id}, {top.trial.title}")
    print(f"  Result: {result.fit}, {result.counts}")
    print(f"  {result.summary}")
    for item in result.requirements:
        print(f"\n  [{item.verdict}] {item.plain}\n    Trial: {item.quote}\n    You: {'; '.join(f.value for f in item.patient_facts) or '-'}\n    Why: {item.why}")
    print(f"\n  Not checked: {len(result.left_out)} lines")
    for item in result.left_out:
        print(f"    ({item.reason}) {item.quote}")

    print("\nKNOWN MISTAKES")
    outcomes = mistakes(profile, found.tried[0].conditions, top, result)
    for ok, text in outcomes:
        print(("PASS  " if ok else "FAIL  ") + text)
    check_tokens = model.tokens_used - intake_tokens - search_tokens
    print(
        f"\nTokens used: {model.tokens_used} (reading the description {intake_tokens}, searching {search_tokens}, "
        f"checking {len(result.requirements)} requirements {check_tokens})"
    )
    return 0 if all(ok for ok, _ in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
