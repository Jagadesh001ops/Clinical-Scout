import pytest

from backend.tests.fake_registry import study
from backend.trials.client import parse_study
from backend.trials.models import SearchRequest
from backend.trials.ranking import score
from backend.trials.stages import stages_in, trial_stages


@pytest.mark.parametrize(
    "text, stages",
    [
        ("Stage IIB, IIC, or Stage III colon adenocarcinoma", {2, 3}),
        ("stages I-III", {1, 2, 3}),
        ("Stage II to IV disease", {2, 3, 4}),
        ("stage 3 and 4", {3, 4}),
        ("IIIB", {3}),
        ("a two-stage procedure in 3 parts", set()),
        ("The stage is not known", set()),
    ],
)
def test_reads_stages(text, stages):
    assert stages_in(text) == stages


def trial(criteria="", title="A study"):
    return parse_study(study(title=title, eligibilityCriteria=criteria))


def test_only_what_a_trial_accepts_counts():
    text = "Inclusion Criteria:\n* Stage II colon cancer\n* No metastatic disease\n\nExclusion Criteria:\n* Stage IV"
    assert trial_stages(trial(text)) == {2}
    assert trial_stages(trial(title="Drug X in metastatic colon cancer")) == {4}


def test_a_trial_for_other_stages_sinks_below_a_farther_one():
    request = SearchRequest(conditions=["colon cancer"], location="Chicago, IL", stage=4)
    early, reasons = score(trial("Inclusion Criteria:\n* Stage IIB, IIC, or Stage III"), request, 1)
    unstated, _ = score(trial(), request, 45)
    late, _ = score(trial("Inclusion Criteria:\n* Stage IV"), request, 45)
    assert early < unstated < late
    assert "Seems to be for stage 2 and 3, and you are stage 4" in reasons
