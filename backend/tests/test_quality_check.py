"""The quality check script, with stand-ins for Groq and the registry."""

import json
import sys

from backend.scripts import quality_check
from backend.tests.fake_model import limited, model, said
from backend.tests.fake_registry import FakeSession, page, study
from backend.tests.test_checker import answer, reply
from backend.trials.client import RegistryClient

READ = {
    "age": 58, "sex": "FEMALE", "location": "Chicago, IL", "travel_miles": 50, "preferred_phases": [],
    "facts": [{"name": "stage", "value": "Stage 4", "said": "stage 4"}],
    "conflicts": [], "conditions": ["colon cancer"], "terms": [],
}


def run(monkeypatch, tmp_path, log, *options, tokens=0, replies=None):
    patient = [said(READ), reply([answer(1, "stage", "met", uses=[1])])]
    client, _, _ = model(*(replies(patient) if replies else patient * 3))
    client.tokens_used = tokens
    pages = [page(*[study(f"NCT0000000{n}") for n in range(6)]) for _ in range(3)]
    registry = RegistryClient(FakeSession(*pages), retry_wait=0)
    monkeypatch.setattr(quality_check, "ModelClient", lambda: client)
    monkeypatch.setattr(quality_check, "RegistryClient", lambda: registry)
    monkeypatch.setattr(quality_check, "MetricsLog", lambda: log)
    path = tmp_path / "results.json"
    monkeypatch.setattr(sys, "argv", ["quality_check", "--save", str(path), *options])
    return quality_check.main(), path


def test_every_patient_is_scored_and_saved(monkeypatch, tmp_path, log, capsys):
    code, path = run(monkeypatch, tmp_path, log)
    assert code == 0 and "Left out" not in capsys.readouterr().out
    saved = json.loads(path.read_text())
    assert list(saved) == ["full", "thin", "vague"] and saved["thin"]["quality"]["trials"] == 1
    metrics = (log.folder / "llm_metrics.csv").read_text().splitlines()
    assert len(metrics) == 10 and all("quality_check" in line for line in metrics[1:])


def test_it_stops_at_the_token_limit_and_says_so(monkeypatch, tmp_path, log, capsys):
    code, path = run(monkeypatch, tmp_path, log, "--max-tokens", "100", tokens=100)
    assert code == 0 and not path.exists()
    assert "Left out: the full patient and everything after it" in capsys.readouterr().out


def test_a_patient_without_a_usable_reply_does_not_stop_the_others(monkeypatch, tmp_path, log, capsys):
    rejected = (400, {"error": {"code": "json_validate_failed"}})
    code, path = run(monkeypatch, tmp_path, log, replies=lambda patient: [*patient, *[rejected] * 3, *patient])
    printed = capsys.readouterr().out
    saved = json.loads(path.read_text())
    assert code == 1 and "FAIL  No scores for: thin" in printed and "Tokens used: at least" in printed
    assert "failed" in saved["thin"] and saved["vague"]["quality"]["trials"] == 1
    assert "bad_reply" in (log.folder / "llm_metrics.csv").read_text()


def test_the_daily_limit_still_stops_the_run(monkeypatch, tmp_path, log, capsys):
    code, path = run(monkeypatch, tmp_path, log, replies=lambda patient: [*patient, limited(9999)])
    assert code == 1 and "allowance is used up" in capsys.readouterr().out
    assert list(json.loads(path.read_text())) == ["full"]
