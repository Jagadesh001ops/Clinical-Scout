"""The live check must notice the mistakes of the first real run."""

from backend.agents.checker import Requirement, TrialCheck
from backend.agents.profile import Profile
from backend.scripts.agents_check import mistakes
from backend.trials.models import RankedTrial, Site
from backend.tests.fake_registry import study
from backend.trials.client import parse_study


def failed(spread, conditions, reason, requirements):
    profile = Profile(facts=[{"name": "stage", "value": "4"}, {"name": "spread", "value": spread}])
    top = RankedTrial(
        trial=parse_study(study()), nearest_site=Site(), distance_miles=1, score=50, reasons=[reason], url="https://example.com"
    )
    result = TrialCheck(
        nct_id="NCT00000001", status="RECRUITING", fit="possible", counts={}, summary="",
        requirements=requirements, left_out=[], questions=[], records=[],
    )
    return [text for ok, text in mistakes(profile, conditions, top, result) if not ok]


def requirement(quote, verdict, why, fact="spread"):
    return Requirement(
        plain="x", quote=quote, kind="must_not_have", verdict=verdict, why=why, fact=fact, patient_facts=[], settles=None
    )


def test_the_first_real_run_would_fail():
    found = failed(
        "brain",
        ["colon cancer", "liver metastasis"],
        "Seems to be for stage 2 and 3, and you are stage 4",
        [
            requirement("Metastatic disease", "not_met", "You have liver and brain metastases."),
            requirement("Solid organ transplantation", "met", "No transplant history is mentioned."),
            requirement("Skipped", "unknown", "Ask the trial team.", fact=None),
        ],
    )
    assert len(found) == 6


def test_a_good_run_passes():
    good = [
        requirement("Brain metastases", "met", "Your brain scan was clear, so you have no brain metastases."),
        requirement("Solid organ transplantation", "unknown", "You did not mention this."),
    ]
    assert failed("No spread to the brain", ["colon cancer"], "Takes stage 4", good) == []
