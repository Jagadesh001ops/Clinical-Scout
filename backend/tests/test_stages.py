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
    assert trial_stages(trial(text)) == ({2}, {4})
    assert trial_stages(trial(title="Drug X in metastatic colon cancer")) == ({4}, set())


def test_a_trial_for_other_stages_sinks_below_a_farther_one():
    request = SearchRequest(conditions=["colon cancer"], location="Chicago, IL", stage=4)
    early, reasons = score(trial("Inclusion Criteria:\n* Stage IIB, IIC, or Stage III"), request, 1)
    unstated, _ = score(trial(), request, 45)
    late, _ = score(trial("Inclusion Criteria:\n* Stage IV"), request, 45)
    assert early < unstated < late
    assert "Seems to be for stage 2 and 3, and you are stage 4" in reasons


@pytest.mark.parametrize(
    "criteria, stages",
    [
        # From NCT07595874, whose title says "Advanced".
        ("Note: Patients with T3N0 stage IIA are excluded. Stage IIB, IIC, IIIA, and IIIC are included. Patients with stage IV disease are excluded", ({2, 3}, {4})),
        ("* No evidence of distant metastases", ({3}, {4})),
        ("Exclusion Criteria:\n* Stage 4 chronic kidney disease\n* Untreated brain metastases in the past", ({3, 4}, set())),
    ],
)
def test_the_criteria_count_for_more_than_a_vague_title(criteria, stages):
    assert trial_stages(trial(criteria, title="Drug X for advanced resectable colorectal cancer")) == stages


def test_a_trial_that_excludes_the_stage_says_so():
    request = SearchRequest(conditions=["colon cancer"], location="Chicago, IL", stage=4)
    _, reasons = score(trial("Patients with stage IV disease are excluded", title="Advanced colon cancer"), request, 1)
    assert "Seems to exclude stage 4, which is your stage" in reasons


def test_a_study_that_tests_no_treatment_sinks():
    request = SearchRequest(conditions=["colon cancer"], location="Chicago, IL")
    other = trial().model_copy(update={"purpose": "HEALTH_SERVICES_RESEARCH"})
    assert score(other, request, 1)[0] < score(trial(), request, 45)[0]
    assert "Does not test a treatment. Its purpose is health services research" in score(other, request, 1)[1]
