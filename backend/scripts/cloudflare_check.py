"""Tests whether Cloudflare Workers AI can stand in for Groq.

    python -m backend.scripts.cloudflare_check

It runs both agents on Cloudflare with an invented patient and an invented trial, and checks
that the replies have the form the agents need and that the verdicts are right. Agent 2 starts
from facts that Groq saved earlier, the way a switch partway through a patient would.

It needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN. It never uses Groq.
"""

import sys

from ..agents.checker import TrialCheck, check_trial
from ..agents.errors import ModelUnavailable
from ..agents.intake import read_description
from ..agents.model import ModelClient
from ..agents.profile import FactName, Profile
from ..agents.providers import CLOUDFLARE
from ..agents.words import says_absent
from ..fallback.board import Board
from ..fallback.health import HealthCheck
from ..trials.models import Trial
from .agents_check import DESCRIPTION

# Each invented rule, and the verdict the invented patient should get.
INCLUSION = {
    "Age 18 years or older": "met",
    "Stage IV colon or rectal cancer": "met",
    "ECOG performance status of 0 or 1": "met",
    "At least one earlier chemotherapy treatment for this cancer": "met",
    "Platelet count of at least 100,000 per microliter": "unknown",
}
EXCLUSION = {
    "Earlier treatment with FOLFIRI": "not_met",
    "Cancer that has spread to the brain": "met",
    "Active hepatitis B infection": "unknown",
    "Earlier organ transplant": "unknown",
}
EXPECTED = INCLUSION | EXCLUSION
TRIAL = Trial(
    nct_id="INVENTED",
    title="An invented study of a new tablet for colorectal cancer that has spread",
    status="RECRUITING",
    summary="This invented study tests whether a new tablet shrinks colorectal cancer that has spread.",
    criteria="\n".join(
        ["Inclusion Criteria:", "", *(f"* {rule}" for rule in INCLUSION), "", "Exclusion Criteria:", "", *(f"* {rule}" for rule in EXCLUSION)]
    ),
)

# What Groq saved for the same patient in the Live check of 31 December 2026.
SAVED_BY_GROQ = Profile(
    age=58,
    sex="FEMALE",
    location="Chicago, IL",
    conditions=["colon cancer", "colorectal cancer"],
    facts=[
        {"name": "condition", "value": "colon cancer"},
        {"name": "stage", "value": "stage 4"},
        {"name": "spread", "value": "liver"},
        {"name": "prior_treatments", "value": "FOLFOX"},
        {"name": "prior_treatments", "value": "FOLFIRI"},
        {"name": "last_treatment_date", "value": "November"},
        {"name": "ecog_status", "value": "1"},
        {"name": "spread", "value": "A brain scan in the spring was clear."},
        {"name": "other", "value": "brain scan clear"},
    ],
)


def profile_mistakes(profile: Profile) -> list[tuple[bool, str]]:
    def values(name: FactName) -> str:
        return " ".join(fact.value.lower() for fact in profile.values().get(name, []))

    brain = [fact for fact in profile.facts if fact.name == FactName.spread and "brain" in fact.value.lower()]
    treatments = values(FactName.prior_treatments)
    return [
        (profile.age == 58 and profile.sex == "FEMALE", "Age and sex were read"),
        (profile.stage() == 4, "The stage was read as 4"),
        ("folfox" in treatments and "folfiri" in treatments, "Both earlier treatments were read"),
        ("1" in values(FactName.ecog_status), "The ECOG status was read"),
        (all(says_absent(fact.value) for fact in brain), "The clear brain scan was not saved as spread to the brain"),
        (any("colo" in name.lower() for name in profile.conditions), "It suggested a name to search for"),
    ]


def wrong_verdicts(result: TrialCheck) -> list[str]:
    """Rules whose verdict is not the expected one, or that were never read."""
    given: dict[str, set[str]] = {}
    for item in result.requirements:
        given.setdefault(item.quote, set()).add(item.verdict if item.fact is not None else "not read")
    return [
        f"{rule}: expected {expected}, got {' and '.join(sorted(given.get(rule, {'nothing'})))}"
        for rule, expected in EXPECTED.items()
        if given.get(rule) != {expected}
    ]


def show(name: str, result: TrialCheck) -> list[str]:
    print(f"\n{name}: {result.fit}, {result.counts}")
    for item in result.requirements:
        print(f"  [{item.verdict}] {item.quote}\n    You: {'; '.join(f.value for f in item.patient_facts) or '-'}\n    Why: {item.why}")
    wrong = wrong_verdicts(result)
    for text in wrong:
        print(f"  WRONG  {text}")
    return wrong


def main(model: ModelClient | None = None, health: HealthCheck | None = None) -> int:
    if CLOUDFLARE.missing():
        print(
            "FAIL  CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN are both needed. On GitHub, add them as "
            "repository secrets. On your computer, add them to the .env file in the project folder"
        )
        return 1
    model = model or ModelClient(provider=CLOUDFLARE)
    outcomes: list[tuple[bool, str]] = []
    for name, state in (health or HealthCheck(Board())).listed(CLOUDFLARE).items():
        outcomes.append((state == "reachable", f"The health check finds {name} ({state})"))
    try:
        profile = read_description(DESCRIPTION, model)
        print("CLOUDFLARE, AGENT 1: profile")
        for fact in profile.facts:
            print(f"  {fact.name.value}: {fact.value} ({fact.source})")
        print(f"  search for: {profile.conditions}")
        outcomes += profile_mistakes(profile)
        # The saved facts are all that is handed over: no chat history, and nothing is read twice.
        result = check_trial(TRIAL, SAVED_BY_GROQ, model)
    except ModelUnavailable as error:
        print(f"FAIL  {error}")
        return 1

    wrong = show("CLOUDFLARE, AGENT 2, from the facts Groq saved", result)
    outcomes.append((not wrong, f"Every verdict is right ({len(wrong)} of {len(EXPECTED)} rules are wrong)"))

    print("\nRESULT")
    for ok, text in outcomes:
        print(("PASS  " if ok else "FAIL  ") + text)
    print(f"INFO  {model.spent['unusable_replies']} replies did not have the expected form and were asked for again")
    print(f"INFO  Tokens used: {model.usage()}")
    return 0 if all(ok for ok, _ in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
