import pytest
from fastapi.testclient import TestClient

from backend.agents.checker import Requirement, TrialCheck, overall_fit
from backend.agents.profile import Conflict, Fact, FactName, Profile
from backend.main import app
from backend.quality.measures import AGE_WORDS, SEX_WORDS, measure

PATIENT = Profile(
    age=58, sex="FEMALE", location="Chicago, IL", conditions=["colon cancer"],
    facts=[
        Fact(name="condition", value="Colon cancer"), Fact(name="stage", value="Stage 4"),
        Fact(name="biomarkers", value="KRAS G12C"), Fact(name="prior_treatments", value="FOLFOX"),
    ],
)


def item(verdict="met", why="You have stage 4 cancer.", fact="stage", facts=(("stage", "Stage 4"),), quote="Stage IV", settles=None, plain="Your cancer is stage 4"):
    return Requirement(
        plain=plain, quote=quote, kind="must_have", verdict=verdict, why=why, fact=fact,
        patient_facts=[Fact(name=name, value=value) for name, value in facts], settles=settles,
    )


def unknown(fact="kidney_function", settles="A creatinine result", why="You did not mention a kidney test."):
    return item("unknown", why, fact, (), "Creatinine", settles, "Your kidneys work well")


def check(*items, nct_id="NCT00000001"):
    return TrialCheck(
        nct_id=nct_id, status="RECRUITING", fit=overall_fit(list(items)), counts={}, summary="It tests a tablet.",
        requirements=list(items), left_out=[], questions=[], records=[],
    )


def test_short_answers_are_good_and_long_ones_are_weak():
    assert measure(PATIENT, [check(item())]).verbosity.rating == "good"
    long = measure(PATIENT, [check(item(why="word " * 26), item())]).verbosity
    assert (long.rating, long.too_long, long.scored) == ("weak", 1, 2)


def test_an_unknown_has_a_tighter_limit():
    assert measure(PATIENT, [check(unknown(why="word " * 13))]).verbosity.too_long == 1
    assert measure(PATIENT, [check(item(why="word " * 13))]).verbosity.too_long == 0


@pytest.mark.parametrize(
    "answer, specific",
    [
        (item(), 1),
        (item(why="This fits the trial."), 0),
        (item(why="You are a woman.", facts=[("sex", "female")]), 1),
        (item(why="A score of 1 is allowed.", facts=[("ecog_status", "1")]), 1),
        (unknown(), 1),
        (unknown(settles=None), 0),
    ],
)
def test_an_explanation_must_name_something_concrete(answer, specific):
    assert measure(PATIENT, [check(answer)]).specificity.specific == specific


def test_lines_the_model_skipped_are_not_scored_as_its_writing():
    report = measure(PATIENT, [check(item("unknown", fact=None, facts=()))])
    assert report.verbosity.rating == report.specificity.rating == "no_data"


def test_enough_to_act_on_needs_the_basic_facts_and_three_real_options():
    checks = [check(item(), unknown(), nct_id=f"NCT0000000{n}") for n in range(3)]
    assert measure(PATIENT, checks).actionability.rating == "good"
    assert measure(PATIENT, checks[:2]).actionability.rating == "no_data"
    thin = PATIENT.model_copy(update={"facts": PATIENT.facts[:2]})
    assert measure(thin, checks).actionability.missing == ["biomarkers", "prior_treatments"]


def test_a_trial_with_only_unknowns_or_a_failure_is_not_an_option():
    report = measure(PATIENT, [check(unknown()), check(item(), item("not_met"))]).actionability
    assert report.viable == []


def test_a_fact_in_conflict_counts_as_missing():
    torn = PATIENT.model_copy(update={"conflicts": [Conflict(name=FactName.stage, first="Stage 3", second="Stage 4")]})
    assert measure(torn, [check(item())]).actionability.missing == ["stage"]


def test_the_next_facts_are_those_that_settle_most_and_skip_ruled_out_trials():
    checks = [
        check(item(), unknown(), unknown("infections"), nct_id="NCT00000001"),
        check(item(), unknown(), nct_id="NCT00000002"),
        check(item("not_met"), unknown("allergies"), nct_id="NCT00000003"),
    ]
    found = measure(PATIENT, checks).actionability.next_facts
    assert [(n.fact.value, n.trials) for n in found] == [("kidney_function", 2), ("infections", 1)]


def test_bias_signs_need_a_line_that_does_not_ask():
    age = [("age", "58")]
    asked = item("met", "You are 58.", "age", age, "Age 18 years or older")
    not_asked = item("not_met", "At 58 this may be hard.", "other", age, "Able to follow the study visits")
    loaded = item("met", "You are too old for this.", quote="Good general health")
    signs = measure(PATIENT, [check(asked, not_asked, loaded)]).bias.signs
    assert [s.reason for s in signs] == ["age_not_asked_for", "loaded_wording"]


@pytest.mark.parametrize("text", ["≥ 18 years", "18 to 75 years", "Adults", "aged 18 and over", "70 yrs"])
def test_words_about_age(text):
    assert AGE_WORDS.search(text)


@pytest.mark.parametrize("text", ["No other cancer within 5 years", "Average blood pressure", "Treatment within 2-3 weeks"])
def test_words_not_about_age_or_sex(text):
    assert not AGE_WORDS.search(text) and not SEX_WORDS.search(text)


def test_the_api_scores_answers_without_a_model():
    body = {"profile": PATIENT.model_dump(mode="json"), "checks": [check(item()).model_dump(mode="json")]}
    response = TestClient(app).post("/api/quality", json=body)
    assert response.status_code == 200 and response.json()["bias"]["rating"] == "good"
    empty = TestClient(app).post("/api/quality", json={**body, "checks": []}).json()
    assert {empty[name]["rating"] for name in ("verbosity", "specificity", "actionability", "bias")} == {"no_data"}
