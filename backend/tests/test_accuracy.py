"""The answer key must fit the trials, and the comparison must count each kind of mistake."""

import json
import re
import sys

import pytest

from backend.agents.checker import Requirement, TrialCheck, overall_fit, split_criteria
from backend.agents.profile import Fact, Profile
from backend.evaluation.accuracy import compare, invented_in_answers, invented_in_profile, summarise
from backend.evaluation.key import KeyLine, lines_for, load_key, load_patients, load_trial
from backend.scripts import accuracy_check
from backend.tests.fake_model import model, said
from backend.tests.test_checker import answer, reply

KEY, PATIENTS = load_key(), load_patients()
PAIRS = [(name, nct_id) for name, patient in PATIENTS.items() for nct_id in patient.trials]


@pytest.mark.parametrize("name, nct_id", PAIRS)
def test_the_key_has_every_line_of_its_trial_once(name, nct_id):
    lines, _ = split_criteria(load_trial(nct_id).criteria)
    written = [(line.trial_words, line.kind.replace(" ", "_")) for line in lines_for(KEY, name, nct_id)]
    assert written == [(line.text, line.kind) for line in lines]
    assert len({words for words, _ in written}) == len(written)


def test_every_answer_has_a_reason_and_every_pattern_works():
    assert all(line.reason for line in KEY) and len(KEY) == sum(len(lines_for(KEY, *pair)) for pair in PAIRS)
    for patient in PATIENTS.values():
        for pattern in [*patient.said.values(), *patient.denied.values()]:
            re.compile(pattern)
        for pattern in patient.said.values():
            assert re.search(pattern, patient.description, re.IGNORECASE)


def line(words, right, checked=False):
    return KeyLine(patient="p", nct_id="NCT00000001", line=1, kind="must have", trial_words=words, answer=right, reason="r", checked=checked)


def item(words, verdict, why="Because.", fact="stage"):
    return Requirement(plain="x", quote=words, kind="must_have", verdict=verdict, why=why, fact=fact, patient_facts=[], settles=None)


def checked(*items):
    return TrialCheck(
        nct_id="NCT00000001", status="RECRUITING", fit=overall_fit(list(items)), counts={}, summary="",
        requirements=list(items), left_out=[], questions=[], records=[],
    )


def test_right_and_wrong_verdicts_are_counted():
    result = compare(
        [line("a", "met"), line("b", "unknown"), line("c", "unknown"), line("d", "met"), line("e", "met"), line("f", "not_scored")],
        checked(item("a", "met"), item("b", "unknown"), item("c", "met"), item("d", "unknown"), item("f", "not_met")),
    )
    assert (result.right, result.scored, result.no_verdict) == (2, 5, 1)
    assert (result.unknown_kept, result.unknown_expected, result.too_cautious) == (1, 2, 1)
    assert [(m.trial_words, m.given) for m in result.misses] == [("c", "met"), ("d", "unknown"), ("e", None)]


def test_an_unread_line_does_not_pass_as_an_honest_unknown():
    result = compare([line("a", "unknown")], checked(item("a", "unknown", fact=None)))
    assert (result.right, result.no_verdict) == (0, 1)


def test_the_two_harmful_mistakes_are_counted_apart():
    ruled_out = compare([line("a", "met")], checked(item("a", "not_met")))
    assert ruled_out.wrongly_ruled_out and not ruled_out.wrongly_cleared
    cleared = compare([line("a", "not_met")], checked(item("a", "unknown")))
    assert cleared.wrongly_cleared and cleared.missed_exclusions == 1 and not cleared.wrongly_ruled_out


def test_a_line_with_no_fair_answer_is_not_held_against_the_app():
    result = compare([line("a", "met"), line("f", "not_scored")], checked(item("a", "met"), item("f", "not_met")))
    assert not result.wrongly_ruled_out


def test_a_line_split_in_two_counts_by_its_worst_part():
    result = compare([line("a", "not_met")], checked(item("a", "met"), item("a", "not_met")))
    assert result.right == 1


def test_scores_stay_a_draft_until_a_person_has_checked_the_key():
    right = checked(item("a", "met"))
    assert summarise([compare([line("a", "met")], right)], [], 3).verdict_accuracy.rating == "draft"
    done = summarise([compare([line("a", "met", checked=True)], right)], [], 3)
    assert (done.verdict_accuracy.rating, done.checked_right, done.checked_scored) == ("good", 1, 1)


@pytest.mark.parametrize(
    "value, invented",
    [
        ("Stage 4", False), ("Spread to the liver", False), ("No spread to the brain", False), ("Microsatellite stable", False),
        ("No BRAF mutation", False), ("Brain", True), ("BRAF V600E mutation", True), ("Type 2 diabetes", True), ("ECOG 2", True),
    ],
)
def test_invented_facts_in_a_profile(value, invented):
    profile = Profile(age=61, sex="MALE", location="Denver, CO", facts=[Fact(name="other", value=value)])
    assert bool(invented_in_profile("colon", PATIENTS["colon"], profile)) is invented


def test_a_wrong_age_sex_or_place_is_invented_but_a_missing_one_is_not():
    patient = PATIENTS["colon"]
    assert len(invented_in_profile("colon", patient, Profile(age=16, sex="FEMALE", location="Dallas, TX"))) == 3
    assert invented_in_profile("colon", patient, Profile()) == []


@pytest.mark.parametrize(
    "why, invented",
    [
        ("You have liver and brain metastases.", True),
        ("Your brain scan was clear.", False),
        ("You have no cancer in the brain.", False),
        ("If you have brain metastases, you cannot join.", False),
    ],
)
def test_explanations_that_contradict_the_patient(why, invented):
    assert bool(invented_in_answers("colon", PATIENTS["colon"], checked(item("a", "unknown", why)))) is invented


def test_the_script_scores_one_patient_and_logs_it(monkeypatch, tmp_path, log, capsys):
    read = {
        "age": 61, "sex": "MALE", "location": "Denver, CO", "travel_miles": 50, "preferred_phases": [],
        "facts": [{"name": "stage", "value": "Stage 4", "said": "stage 4"}, {"name": "spread", "value": "brain", "said": "liver"}],
        "conflicts": [], "conditions": ["colon cancer"], "terms": [],
    }
    first = [answer(n, "stage", "met", uses=[1]) for n in range(1, 11)]
    second = [answer(n, "stage", "met", uses=[1]) for n in range(1, 13)]
    third = [answer(n, "stage", "met", uses=[1]) for n in range(13, 19)]
    client, _, _ = model(said(read), reply(first), reply(second), reply(third))
    monkeypatch.setattr(accuracy_check, "ModelClient", lambda: client)
    monkeypatch.setattr(accuracy_check, "MetricsLog", lambda: log)
    path = tmp_path / "results.json"
    monkeypatch.setattr(sys, "argv", ["accuracy_check", "--patients", "colon", "--save", str(path)])
    assert accuracy_check.main() == 0
    printed = capsys.readouterr().out
    assert "Do not quote these numbers yet" in printed and "INVENTED (colon, profile) spread: brain" in printed
    assert json.loads(path.read_text())["scores"]["missed_exclusions"]["value"] == 4
    assert "accuracy_check,2,verdict_accuracy,,draft," in (log.folder / "scores.csv").read_text()
