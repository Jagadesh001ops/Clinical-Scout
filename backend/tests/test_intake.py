import json

import pytest

from backend.agents.errors import BadReply
from backend.agents.intake import find_trials, read_description
from backend.agents.profile import FactName, Profile
from backend.tests.fake_model import model, said
from backend.tests.fake_registry import FakeSession, page, study
from backend.trials.client import RegistryClient

TEXT = "I am 58 and live in Chicago, IL. I have stage 4 colon cancer. My ECOG is 1."
READ = {
    "age": 58, "sex": None, "location": "Chicago, IL", "travel_miles": None, "preferred_phases": [],
    "facts": [
        {"name": "condition", "value": "Colon cancer", "said": "colon cancer"},
        {"name": "stage", "value": "Stage 4", "said": "Stage 4"},
        {"name": "biomarkers", "value": "KRAS mutation", "said": "KRAS positive"},
    ],
    "conflicts": [], "conditions": ["colon cancer", " ", "colon cancer"], "terms": [],
}
PATIENT = Profile(age=58, sex="FEMALE", location="Chicago, IL", conditions=["colon cancer"])


def trials(count, total=None):
    return page(*[study(f"NCT{n}") for n in range(count)], total=total)


def shortlist(model_replies, pages):
    client, groq, _ = model(*[said(r) for r in model_replies])
    registry = FakeSession(*pages)
    return find_trials(PATIENT, client, RegistryClient(registry, retry_wait=0)), groq, registry


def words(*conditions, terms=(), give_up=False):
    return {"give_up": give_up, "conditions": list(conditions), "terms": list(terms)}


def test_reads_a_description():
    client, groq, _ = model(said(READ))
    profile = read_description(TEXT, client)
    assert profile.age == 58 and profile.travel_miles == 50
    assert profile.conditions == ["colon cancer"]
    assert profile.missing() == ["sex", "prior_treatments"]
    assert groq.asked[0]["model"] == "openai/gpt-oss-20b"


def test_a_fact_the_patient_did_not_say_is_marked_inferred():
    client, _, _ = model(said(READ))
    sources = {fact.name: fact.source for fact in read_description(TEXT, client).facts}
    assert sources == {FactName.condition: "stated", FactName.stage: "stated", FactName.biomarkers: "inferred"}


@pytest.mark.parametrize(
    "condition, stage",
    [
        ("stage 4 colon cancer", 4), ("Colon cancer, stage IIIB", 3), ("colon cancer", None),
        ("stage 3 or 4 colon cancer", None), ("stage 3 kidney disease", None),
    ],
)
def test_a_stage_inside_the_illness_is_kept_as_a_fact_and_not_searched(condition, stage):
    facts = [{"name": "condition", "value": condition, "said": "colon cancer"}]
    client, _, _ = model(said({**READ, "facts": facts, "conditions": [condition, "colorectal cancer"]}))
    profile = read_description(TEXT, client)
    assert profile.stage() == stage
    assert not any("stage" in name.lower() for name in profile.conditions) and len(profile.conditions) == 2


def test_the_stage_keeps_its_letter_and_the_source_of_the_illness():
    facts = [{"name": "condition", "value": "stage IIIB colon cancer", "said": "not in the text"}]
    client, _, _ = model(said({**READ, "facts": facts}))
    found = [fact for fact in read_description(TEXT, client).facts if fact.name == FactName.stage]
    assert [(fact.value, fact.source) for fact in found] == [("stage IIIB", "inferred")]


def test_no_stage_is_added_when_the_illnesses_or_a_conflict_name_two():
    two = [{"name": "condition", "value": f"stage {n} cancer", "said": ""} for n in (2, 4)]
    conflict = {"name": "stage", "first": "Stage 4", "second": "Stage 2"}
    for change in ({"facts": two}, {"facts": two[:1], "conflicts": [conflict]}):
        client, _, _ = model(said({**READ, **change}))
        assert not [fact for fact in read_description(TEXT, client).facts if fact.name == FactName.stage]


@pytest.mark.parametrize("name", ["end-stage renal disease", "extensive-stage small cell lung cancer", "metastatic colon cancer", "stage 4"])
def test_other_names_are_searched_as_they_are(name):
    client, _, _ = model(said({**READ, "conditions": [name]}))
    assert read_description(TEXT, client).conditions == [name]


def test_conflicting_facts_are_kept_but_not_used():
    conflict = {"name": "stage", "first": "Stage 4", "second": "Stage 2"}
    client, _, _ = model(said({**READ, "conflicts": [conflict]}))
    profile = read_description(TEXT, client)
    assert len(profile.conflicts) == 1 and FactName.stage not in profile.values()


def test_out_of_range_values_are_dropped():
    client, _, _ = model(said({**READ, "age": 580, "travel_miles": 0}))
    profile = read_description(TEXT, client)
    assert profile.age is None and profile.travel_miles == 50


def test_a_useful_first_search_needs_no_model_call():
    found, groq, _ = shortlist([], [trials(8)])
    assert len(found.tried) == 1 and groq.asked == []


def test_too_few_trials_tries_other_words_and_keeps_the_better_result():
    found, _, registry = shortlist([words("colorectal cancer")], [trials(1), trials(9)])
    assert found.result.passed_filters == 9
    assert [t.passed_filters for t in found.tried] == [1, 9]
    assert registry.asked[1]["query.cond"] == '"colorectal cancer"'
    assert registry.asked[1]["filter.geo"] == registry.asked[0]["filter.geo"]


def test_too_many_trials_narrows_but_not_to_nothing():
    found, groq, _ = shortlist(
        [words("colon cancer", terms=["BRAF"]), words("colon cancer", terms=["KRAS"])],
        [trials(9, total=900), trials(1), trials(7)],
    )
    assert "too many" in groq.asked[0]["messages"][1]["content"]
    assert found.result.passed_filters == 7


def test_stops_after_three_searches():
    found, groq, _ = shortlist([words("b"), words("c")], [trials(1), trials(2), trials(1)])
    assert len(found.tried) == 3 and len(groq.asked) == 2
    assert found.result.passed_filters == 2


def test_stops_when_out_of_ideas_or_repeating():
    for reply in (words("x", give_up=True), words("colon cancer"), words(" ")):
        found, _, _ = shortlist([reply], [trials(1)])
        assert len(found.tried) == 1


def test_a_later_failure_keeps_the_first_result():
    client, _, _ = model((401, {}))
    found = find_trials(PATIENT, client, RegistryClient(FakeSession(trials(2))))
    assert found.result.passed_filters == 2
    client, _, _ = model(said(words("b")))
    found = find_trials(PATIENT, client, RegistryClient(FakeSession(trials(2), (403, {}))))
    assert found.result.passed_filters == 2 and len(found.tried) == 1


SCAN = "I have colon cancer that has spread to my liver. A brain scan in the spring was clear. I don't have diabetes."


def read_one(name, value, said):
    client, _, _ = model(said_reply({"name": name, "value": value, "said": said}))
    return read_description(SCAN, client).facts[0].value


def said_reply(fact):
    return said({**READ, "facts": [fact]})


def test_a_clear_scan_is_never_shortened_to_a_place_the_illness_has_spread():
    assert read_one("spread", "brain", "brain scan") == "A brain scan in the spring was clear."
    assert read_one("other_conditions", "diabetes", "diabetes") == "I don't have diabetes."
    assert read_one("spread", "No spread to the brain", "brain scan in the spring was clear") == "No spread to the brain"
    assert read_one("spread", "liver", "spread to my liver") == "liver"


def test_a_place_it_has_spread_to_is_not_searched_as_an_illness():
    client, _, _ = model(said({**READ, "conditions": ["colon cancer", "liver metastasis", "metastatic colon cancer"]}))
    assert read_description(TEXT, client).conditions == ["colon cancer", "metastatic colon cancer"]


def test_the_stage_reaches_the_search_unless_it_is_unclear():
    def stage(*values):
        return Profile(
            location="Chicago, IL", conditions=["x"], facts=[{"name": "stage", "value": v} for v in values]
        ).as_request().stage

    assert [stage("4"), stage("Stage IIIB"), stage("Stage 2", "Stage 3"), stage("advanced"), stage()] == [4, 3, None, None, None]


def rejected(*names):
    """Groq's answer when facts carry these names, which its strict mode lets the model write and then refuses."""
    facts = [{"name": name, "value": f"Value of {name}", "said": "stage 4"} for name in names]
    return 400, {"error": {"code": "json_validate_failed", "failed_generation": json.dumps({**READ, "facts": facts})}}


def test_a_rejected_reply_is_used_when_only_a_few_names_are_wrong():
    client, groq, _ = model(rejected("stage", "location", "travel_miles", "ecog_status", "condition", "weight"))
    facts = read_description(TEXT, client).facts
    assert len(groq.asked) == 1
    assert [fact.name.value for fact in facts] == ["stage", "ecog_status", "condition", "other"]
    assert facts[-1].value == "Value of weight"


def test_a_reply_with_mostly_invented_names_is_asked_for_again():
    bad = rejected("stage", "rash", "fever")
    client, groq, _ = model(bad, said(READ))
    assert len(read_description(TEXT, client).facts) == 3 and len(groq.asked) == 2
    client, _, _ = model(bad, bad, bad)
    with pytest.raises(BadReply):
        read_description(TEXT, client)
