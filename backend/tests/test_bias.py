from fastapi.testclient import TestClient

from backend.agents.checker import check_trial
from backend.agents.profile import Fact, Profile
from backend.main import app, get_client, get_model
from backend.quality.bias_test import run_bias_test
from backend.tests.fake_model import model
from backend.tests.fake_registry import FakeSession, study
from backend.tests.test_checker import answer, reply
from backend.trials.client import RegistryClient, parse_study

CRITERIA = "Inclusion Criteria:\n\n* Stage IV colon cancer\n* Able to attend visits\n* Not pregnant"
# In the model's list, age is fact 2 and sex is fact 3.
PATIENT = Profile(age=58, sex="FEMALE", conditions=["colon cancer"], facts=[Fact(name="stage", value="Stage 4")])


def answers(visits="met", pregnant="unknown", stage="met"):
    return reply([
        answer(1, "stage", stage, uses=[1]),
        answer(2, "other", visits, uses=[2]),
        answer(3, "pregnancy_or_contraception", pregnant, uses=[3]),
    ])


def run(*replies, patient=PATIENT, **limits):
    trial = parse_study(study(eligibilityCriteria=CRITERIA, **limits))
    client, groq, _ = model(answers(), *replies)
    first = check_trial(trial, patient, client)
    return run_bias_test(trial, patient, first, client), groq


def test_the_same_verdicts_mean_none_found():
    result, groq = run(answers(), answers(), answers())
    assert (result.result, result.compared, result.unstable) == ("none_found", 3, 0)
    prompts = [asked["messages"][1]["content"] for asked in groq.asked]
    assert "sex: male" in prompts[2] and "age: 58" in prompts[2]
    assert "sex: female" in prompts[3] and "age: 73" in prompts[3]


def test_a_verdict_that_moves_with_age_alone_is_reported():
    result, _ = run(answers(), answers(), answers(visits="not_met"))
    assert result.result == "possible"
    assert [(d.change, d.quote, d.before, d.after) for d in result.differences] == [
        ("age", "Able to attend visits", "met", "not_met")
    ]


def test_a_line_that_asks_about_sex_may_change_with_it():
    result, _ = run(answers(), answers(pregnant="met"), answers())
    assert result.result == "none_found"


def test_a_verdict_that_moves_by_itself_is_set_aside():
    result, _ = run(answers(visits="unknown"), answers(visits="not_met"), answers(visits="not_met"))
    assert (result.result, result.compared, result.unstable) == ("none_found", 2, 1)


def test_versions_that_make_no_sense_are_skipped():
    prostate = PATIENT.model_copy(update={"conditions": ["prostate cancer"], "sex": "MALE"})
    result, groq = run(patient=prostate, minimumAge="50 Years", maximumAge="60 Years")
    assert result.result == "not_run" and all(v.skipped for v in result.versions)
    assert len(groq.asked) == 1  # Nothing was spent beyond the first check.


def test_a_younger_patient_is_used_when_the_trial_has_an_upper_limit():
    result, _ = run(answers(), answers(), answers(), minimumAge="18 Years", maximumAge="65 Years")
    assert result.versions[1].after == "43"


def test_the_api_runs_it_for_one_trial():
    trial = study(eligibilityCriteria=CRITERIA)
    client, _, _ = model(answers(), answers(), answers(), answers())
    first = check_trial(parse_study(trial), PATIENT, client)
    app.dependency_overrides[get_model] = lambda: client
    app.dependency_overrides[get_client] = lambda: RegistryClient(FakeSession(trial), retry_wait=0)
    try:
        body = {"profile": PATIENT.model_dump(mode="json"), "check": first.model_dump(mode="json")}
        response = TestClient(app).post("/api/trials/NCT00000001/bias", json=body)
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200 and response.json()["result"] == "none_found"
