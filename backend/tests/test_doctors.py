import json
import sys
from collections import Counter

import pytest

from backend.agents.checker import _batches, split_criteria
from backend.evaluation.doctors import FIRST_SAMPLE, Compared, load_pairs, report
from backend.scripts import doctors_check
from backend.tests.fake_model import limited, model, said
from backend.tests.test_checker import answer, reply

PAIRS = load_pairs()
READ = {
    "age": 60, "sex": "MALE", "location": None, "travel_miles": 50, "preferred_phases": [],
    "facts": [{"name": "condition", "value": "chest pain", "said": "chest pain"}],
    "conflicts": [], "conditions": ["chest pain"], "terms": [],
}


def rows(order, app):
    """A pair where `app` turns each of the doctors' lines into the app's verdict."""
    found = [line for line in PAIRS[order - 1].lines if line.doctors != "not_applicable"]
    return [
        Compared(order=order, nct_id=line.nct_id, kind=line.kind, trial_words=line.trial_words, doctors=line.doctors,
                 app=app(line), why="", trialgpt=line.trialgpt, assumed=line.assumed)
        for line in found
    ]


def test_the_answers_are_the_published_ones():
    lines = [line for pair in PAIRS for line in pair.lines]
    assert (len(PAIRS), len(lines)) == (105, 1014)  # One of the 1,015 has no text.
    assert Counter(line.doctors for line in lines) == {"met": 633, "unknown": 293, "not_met": 33, "not_applicable": 55}
    assert len({pair.patient for pair in PAIRS[:FIRST_SAMPLE]}) == FIRST_SAMPLE


@pytest.mark.parametrize("pair", PAIRS, ids=lambda pair: f"{pair.order}")
def test_the_app_checks_every_line_the_doctors_did(pair):
    lines, left_out = split_criteria(pair.trial.criteria)
    checked = {(line.text, line.kind.replace("_", " ")) for line in lines}
    assert {(line.trial_words, line.kind) for line in pair.lines} <= checked


def test_a_careful_app_is_right_on_the_main_score_only():
    found = report([row for n in range(1, FIRST_SAMPLE + 1) for row in rows(n, lambda line: "unknown" if line.assumed else line.doctors)])
    assert (found.main.value, found.main.out_of, found.main.rating) == (148, 148, "good")
    assert (found.all_rules.value, found.all_rules.out_of, found.all_rules.rating) == (148, 242, "weak")
    assert (found.main.trialgpt, found.main.always_unknown) == (134, 85)


def test_harmful_mistakes_are_listed_and_part_of_a_sample_is_not_rated():
    found = report([row for n in range(1, 6) for row in rows(n, lambda line: {"met": "not_met", "not_met": "met"}.get(line.doctors))])
    assert found.main.rating == "partial"
    assert len(found.missed_exclusions) == found.exclusions
    assert found.wrongly_ruled_out and found.no_verdict == found.main.always_unknown
    assert 0 <= found.main.low <= found.main.high <= 1


def pair_replies(pair):
    lines, _ = split_criteria(pair.trial.criteria)
    return [said(READ), *(reply([answer(line.number, "other", "unknown") for line in batch]) for batch in _batches(lines))]


def run(monkeypatch, log, path, client, *options):
    monkeypatch.setattr(doctors_check, "ModelClient", lambda **_: client)
    monkeypatch.setattr(doctors_check, "MetricsLog", lambda: log)
    monkeypatch.setattr(sys, "argv", ["doctors_check", "--save", str(path), *options])
    return doctors_check.main()


def test_a_stopped_run_carries_on_without_repeating_a_pair(monkeypatch, tmp_path, log, capsys):
    path = tmp_path / "results.json"
    client, _, _ = model(*pair_replies(PAIRS[0]), limited(9999))
    assert run(monkeypatch, log, path, client, "--pairs", "2") == 0
    assert list(json.loads(path.read_text(encoding="utf-8"))["pairs"]) == ["1"] and "1 pairs are left" in capsys.readouterr().out

    client, groq, _ = model(*pair_replies(PAIRS[1]))
    assert run(monkeypatch, log, path, client, "--pairs", "2") == 0
    printed = capsys.readouterr().out
    assert list(json.loads(path.read_text(encoding="utf-8"))["pairs"]) == ["1", "2"] and len(groq.asked) == len(pair_replies(PAIRS[1]))
    assert "PARTIAL" in printed and "pair 1 " not in printed
    scores = (log.folder / "scores.csv").read_text().splitlines()
    assert len(scores) == 3 and all(",doctors_check,2,doctors_" in line for line in scores[1:])


def test_results_of_another_version_of_the_agents_are_set_aside(monkeypatch, tmp_path, log):
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"version": "old", "run_id": "x", "tokens": 5, "pairs": {"1": {"rules": []}}}))
    client, _, _ = model(*pair_replies(PAIRS[0]))
    assert run(monkeypatch, log, path, client, "--pairs", "1") == 0
    assert (tmp_path / "results-old.json").exists()
    assert json.loads(path.read_text(encoding="utf-8"))["pairs"]["1"]["rules"]


def test_a_run_that_finishes_nothing_fails(monkeypatch, tmp_path, log):
    client, _, _ = model(limited(9999))
    assert run(monkeypatch, log, tmp_path / "results.json", client) == 1


def test_a_pair_that_fails_twice_counts_as_not_answered(monkeypatch, tmp_path, log, capsys):
    path, rejected = tmp_path / "results.json", (400, {"error": {"code": "json_validate_failed"}})
    client, _, _ = model(*[rejected] * 3, *pair_replies(PAIRS[1]))
    assert run(monkeypatch, log, path, client, "--pairs", "2") == 1
    assert list(json.loads(path.read_text(encoding="utf-8"))["pairs"]) == ["2"]
    assert "tried again next time: 1" in capsys.readouterr().out

    client, _, _ = model(*[rejected] * 3)
    assert run(monkeypatch, log, path, client, "--pairs", "2") == 0
    lost = json.loads(path.read_text(encoding="utf-8"))["pairs"]["1"]["rules"]
    assert lost and all(rule["app"] is None for rule in lost)
    assert "counted as not answered: 1" in capsys.readouterr().out


def test_each_provider_has_results_and_scores_of_its_own(monkeypatch, tmp_path, log):
    client, _, _ = model(*pair_replies(PAIRS[0]))
    asked_for = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(doctors_check, "ModelClient", lambda provider: asked_for.append(provider.name) or client)
    monkeypatch.setattr(doctors_check, "MetricsLog", lambda: log)
    monkeypatch.setattr(sys, "argv", ["doctors_check", "--provider", "cloudflare", "--pairs", "1"])
    assert doctors_check.main() == 0
    assert asked_for == ["cloudflare"] and [file.name for file in tmp_path.glob("*.json")] == ["doctors-results-cloudflare.json"]
    assert ",doctors_check_cloudflare," in (log.folder / "scores.csv").read_text()
