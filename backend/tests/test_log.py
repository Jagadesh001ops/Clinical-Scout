import csv
import os

import pytest
from fastapi.testclient import TestClient

from backend.agents.errors import AllowanceUsed
from backend.agents.intake import read_description
from backend.main import app, get_client, get_log, get_model
from backend.quality.log import METRICS, METRICS_COLUMNS, SCORES, TOKEN_COLUMNS
from backend.quality.measures import measure
from backend.tests.fake_model import limited, model, said
from backend.tests.fake_registry import FakeSession, study
from backend.tests.test_checker import CRITERIA, GOOD, reply
from backend.tests.test_intake import READ, TEXT
from backend.tests.test_quality import PATIENT, check, item, unknown
from backend.trials.client import RegistryClient


def rows(log, name):
    with (log.folder / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_each_ai_step_adds_a_row(log):
    client, _, _ = model(said(READ), reply(GOOD))
    trial = study(eligibilityCriteria=CRITERIA)
    app.dependency_overrides |= {
        get_log: lambda: log, get_model: lambda: client,
        get_client: lambda: RegistryClient(FakeSession(trial), retry_wait=0),
    }
    try:
        api, headers = TestClient(app), {"X-Run-Id": "run-1"}
        profile = api.post("/api/profile", json={"text": TEXT}, headers=headers).json()["profile"]
        api.post("/api/trials/NCT00000001/check", json=profile, headers=headers)
    finally:
        app.dependency_overrides.clear()
    read, checked = rows(log, METRICS)
    assert (read["step"], read["run_id"], read["outcome"]) == ("read_description", "run-1", "ok")
    assert (checked["step"], checked["nct_id"]) == ("check_trial", "NCT00000001")
    assert int(checked["met"]) + int(checked["unknown"]) == 4 and checked["model"] and checked["prompt"]


def test_nothing_the_patient_wrote_is_saved(log):
    client, _, _ = model(said(READ))
    app.dependency_overrides |= {get_log: lambda: log, get_model: lambda: client}
    try:
        TestClient(app).post("/api/profile", json={"text": TEXT}, headers={"X-Run-Id": "run-1"})
    finally:
        app.dependency_overrides.clear()
    log.scores("run-1", measure(PATIENT, [check(item(), unknown())]))
    # The time is left out: its digits can match the patient's age by chance.
    saved = [v.lower() for name in (METRICS, SCORES) for row in rows(log, name) for k, v in row.items() if k != "time"]
    assert "run-1" in saved
    for word in ("chicago", "colon", "stage", "folfox", "kras", "58"):
        assert not [value for value in saved if word in value]


def test_a_failed_step_is_saved_with_its_reason(log):
    client, _, _ = model(limited(9999))
    with pytest.raises(AllowanceUsed), log.step("check_trial", "run-1", client):
        client.ask("m", "i", "c", type(PATIENT), 10)
    assert rows(log, METRICS)[0]["outcome"] == "allowance_used"


def test_scoring_a_run_again_replaces_its_rows_and_keeps_other_runs(log):
    log.scores("run-1", measure(PATIENT, [check(item())]))
    log.scores("run-2", measure(PATIENT, [check(item())]))
    log.scores("run-1", measure(PATIENT, [check(item()), check(item(), nct_id="NCT00000002")]))
    found = [(r["run_id"], r["trials"]) for r in rows(log, SCORES) if r["measure"] == "specificity"]
    assert sorted(found) == [("run-1", "2"), ("run-2", "1")]


def test_rows_wait_while_a_file_is_locked(log, monkeypatch):
    """Excel on Windows locks an open file, so replacing it fails."""
    real = os.replace

    def locked(*_):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os, "replace", locked)
    assert log.scores("run-1", measure(PATIENT, [check(item())])) is False
    monkeypatch.setattr(os, "replace", real)
    assert log.scores("run-2", measure(PATIENT, [check(item())])) is True
    assert {r["run_id"] for r in rows(log, SCORES)} == {"run-1", "run-2"}


def test_a_file_with_other_columns_is_kept_aside(log):
    log.folder.mkdir()
    (log.folder / METRICS).write_text("time,old\n1,2\n")
    with log.step("search", "run-1", model()[0]):
        pass
    assert list(rows(log, METRICS)[0]) == METRICS_COLUMNS
    assert len(list(log.folder.glob("llm_metrics-until-*.csv"))) == 1


def test_the_api_says_when_scores_could_not_be_saved(log, monkeypatch):
    body = {"profile": PATIENT.model_dump(mode="json"), "checks": [check(item()).model_dump(mode="json")]}
    assert TestClient(app).post("/api/quality", json=body).json()["saved"] is True
    monkeypatch.setattr(log, "_write", lambda *_: (_ for _ in ()).throw(PermissionError(13, "Permission denied")))
    assert TestClient(app).post("/api/quality", json=body).json()["saved"] is False


def test_a_run_id_cannot_carry_a_formula():
    body = {"profile": PATIENT.model_dump(mode="json"), "checks": []}
    assert TestClient(app).post("/api/quality", json=body, headers={"X-Run-Id": "=1+1"}).status_code == 422


def test_a_row_says_where_the_tokens_went(log):
    def used(reply, **usage):
        return {**reply, "usage": usage}

    client, _, _ = model(
        used(said({}, finish="length"), total_tokens=900, prompt_tokens=500, completion_tokens=400),
        (400, {"error": {"code": "json_validate_failed"}}),
        used(said(READ), total_tokens=700, prompt_tokens=500, completion_tokens=200,
             prompt_tokens_details={"cached_tokens": 300}, completion_tokens_details={"reasoning_tokens": 50}),
    )
    client.tokens_used = 5000  # From an earlier step.
    with log.step("read_description", "run-1", client):
        read_description(TEXT, client)
    row = rows(log, METRICS)[0]
    assert [int(row[name]) for name in ("tokens", *TOKEN_COLUMNS)] == [1600, 1000, 300, 600, 50, 2, 400]
