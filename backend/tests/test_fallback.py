"""The backup takes over only when it should, and keeps what is finished."""

import json

import pytest
import requests

from backend.agents.checker import check_trial, split_criteria
from backend.agents.errors import AllowanceUsed, BadReply, ModelUnavailable
from backend.agents.model import ModelClient
from backend.agents.profile import Profile
from backend.agents.providers import AGENT_1_MODEL, AGENT_2_MODEL, CLOUDFLARE, GROQ
from backend.fallback.board import Board
from backend.fallback.chain import ModelChain, providers_in_use
from backend.fallback.health import HealthCheck
from backend.tests.fake_model import FakeGroq, limited, said
from backend.tests.fake_registry import FakeSession
from backend.tests.test_checker import answer, reply
from backend.tests.test_model import CUT, REJECTED, Answer
from backend.trials.models import Trial

ONE = said({"number": 1})
TWO = said({"number": 2})
CF_DAILY = (429, {"errors": [{"code": 3036, "message": "I am 67"}]})
CF_BUSY = (429, {"errors": [{"code": 3040, "message": "busy"}]})
ON_GROQ, ON_CLOUDFLARE = AGENT_2_MODEL, f"@cf/{AGENT_2_MODEL}"


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


def chain(groq, cloudflare, clock=None):
    """Both providers with their replies, and what each was asked."""
    sessions = FakeGroq(*groq), FakeGroq(*cloudflare)
    clients = [
        ModelClient(session, api_key="test-key", sleep=lambda _: None, provider=provider)
        for session, provider in zip(sessions, (GROQ, CLOUDFLARE))
    ]
    board = Board(clock or Clock())
    return ModelChain(board, clients), board, *sessions


def ask(client, **options):
    return client.ask(AGENT_2_MODEL, "Rules", "Question", Answer, max_tokens=100, **options).number


@pytest.mark.parametrize(
    "groq", [[limited(4000)], [requests.ConnectionError()] * 2, [(503, {})] * 2, [(401, {})], [REJECTED] * 3], ids=str
)
def test_the_backup_answers_when_groq_cannot(groq):
    models, _, _, cloudflare = chain(groq, [TWO])
    assert ask(models) == 2 and models.answered_by == [ON_CLOUDFLARE]
    sent = cloudflare.asked[0]
    assert sent["model"] == ON_CLOUDFLARE and sent["max_tokens"] == 100 and "include_reasoning" not in sent
    assert [message["role"] for message in sent["messages"]] == ["system", "user"]


def test_a_minute_limit_is_waited_out_on_groq():
    models, _, _, cloudflare = chain([limited(5), ONE], [])
    assert ask(models) == 1 and cloudflare.asked == []


def test_a_used_up_provider_is_passed_over_until_its_limit_resets():
    clock = Clock()
    models, _, groq, _ = chain([limited(4000), ONE], [TWO, TWO], clock)
    assert [ask(models), ask(models)] == [2, 2] and len(groq.asked) == 1
    clock.now += 4001
    assert ask(models) == 1


def test_the_limit_of_one_model_does_not_stop_the_other():
    models, _, groq, _ = chain([limited(4000), ONE], [TWO])
    ask(models)
    assert models.ask(AGENT_1_MODEL, "Rules", "Question", Answer, max_tokens=100).number == 1 and len(groq.asked) == 2


def test_a_bad_reply_does_not_pause_a_provider():
    models, board, _, _ = chain([REJECTED] * 3, [TWO])
    ask(models)
    assert not board.paused(ON_GROQ)


def test_when_both_fail_the_reason_says_what_to_do_next():
    with pytest.raises(AllowanceUsed):
        ask(chain([limited(4000)], [CF_DAILY])[0])
    with pytest.raises(BadReply):  # Other trials can still work, so the website goes on with them.
        ask(chain([limited(4000)], [said("no")] * 3)[0])
    with pytest.raises(ModelUnavailable, match="GROQ|Groq"):
        ask(chain([(401, {})], [(403, {})])[0])


def test_with_every_provider_paused_each_is_still_tried():
    models, _, _, _ = chain([limited(4000), ONE], [CF_DAILY])
    with pytest.raises(AllowanceUsed):
        ask(models)
    assert ask(models) == 1


def test_a_reply_that_is_too_long_is_split_and_not_sent_elsewhere():
    models, _, _, cloudflare = chain([CUT], [])
    with pytest.raises(BadReply):
        ask(models, repeat_cut_off=False)
    assert cloudflare.asked == []


def test_a_switch_partway_through_a_trial_keeps_the_finished_lines():
    rules = [f"Rule number {word}" for word in "one two three four five six seven eight nine ten eleven twelve thirteen".split()]
    trial = Trial(nct_id="NCT1", title="T", status="RECRUITING", criteria="Inclusion Criteria:\n" + "\n".join(f"* {r}" for r in rules))
    assert len(split_criteria(trial.criteria)[0]) == 13  # Two batches, of 12 and 1.
    first, second = ([answer(n, "other", "unknown") for n in part] for part in (range(1, 13), [13]))
    models, _, groq, cloudflare = chain([reply(first), limited(4000)], [reply(second)])
    result = check_trial(trial, Profile(age=58), models)
    assert {r.quote: r.model for r in result.requirements} == {rule: ON_GROQ for rule in rules[:12]} | {rules[12]: ON_CLOUDFLARE}
    handed_over = cloudflare.asked[0]["messages"][1]["content"]
    assert len(cloudflare.asked) == 1 and rules[12] in handed_over and rules[0] not in handed_over and "age: 58" in handed_over


def test_a_bias_test_stays_with_the_provider_of_the_first_check():
    models, _, groq, _ = chain([], [TWO])
    assert ask(models.pinned(ON_CLOUDFLARE)) == 2 and groq.asked == []
    models, _, _, cloudflare = chain([limited(4000)], [])
    with pytest.raises(AllowanceUsed):
        ask(models.pinned(ON_GROQ))
    assert cloudflare.asked == []


def test_cloudflare_tells_a_used_day_from_a_busy_minute(caplog):
    def cloudflare(*replies):
        slept = []
        return ModelClient(FakeGroq(*replies), api_key="k", sleep=slept.append, provider=CLOUDFLARE), slept

    client, slept = cloudflare(CF_BUSY, ONE)
    assert ask(client) == 1 and slept == [20]
    client, slept = cloudflare(CF_DAILY)
    with pytest.raises(AllowanceUsed) as stopped:
        ask(client)
    assert slept == [] and 0 < stopped.value.seconds <= 86_400
    client, _ = cloudflare((400, {"errors": [{"code": 5025, "message": "I am 67"}]}), ONE)
    ask(client)
    assert "Cloudflare refused the request (5025)" in caplog.text and "67" not in caplog.text


@pytest.fixture
def keys(monkeypatch):
    for name in ("GROQ_API_KEY", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"):
        monkeypatch.setenv(name, "secret")
    monkeypatch.setenv("MODEL_BACKUP", "on")
    return monkeypatch


def test_the_backup_is_off_unless_it_is_switched_on_and_has_its_keys(keys):
    assert providers_in_use() == [GROQ, CLOUDFLARE]
    keys.setenv("CLOUDFLARE_ACCOUNT_ID", "")
    assert providers_in_use() == [GROQ]
    keys.setenv("CLOUDFLARE_ACCOUNT_ID", "secret")
    keys.delenv("MODEL_BACKUP")
    assert providers_in_use() == [GROQ]


class Lists(FakeSession):
    def get(self, url, headers, timeout):
        assert headers["Authorization"] == "Bearer secret"
        return super().get(url, None, timeout)


GROQ_LIST = {"data": [{"id": AGENT_1_MODEL}, {"id": AGENT_2_MODEL}]}
CLOUDFLARE_LIST = {"result": [{"id": "x1", "name": f"@cf/{AGENT_1_MODEL}"}, {"id": "x2", "name": ON_CLOUDFLARE}], "success": True}


def states(health):
    return [model.state for model in health.models]


def test_health_reads_the_lists_once_a_minute(keys):
    clock, lists = Clock(), Lists(GROQ_LIST, CLOUDFLARE_LIST, (500, {}), (403, {}))
    check = HealthCheck(Board(clock), lists, clock)
    assert states(check.read()) == ["reachable"] * 4 and check.read().can_answer and len(lists.asked) == 2
    clock.now += 60
    health = check.read()
    assert states(health) == ["unreachable"] * 2 + ["key_rejected"] * 2 and not health.can_answer


def test_health_says_what_the_app_last_saw(keys):
    models, board, _, _ = chain([limited(4000)], [TWO])
    ask(models)
    health = HealthCheck(board, Lists(GROQ_LIST, CLOUDFLARE_LIST)).read()
    assert states(health) == ["reachable", "limit_reached", "reachable", "working"] and health.can_answer
    assert health.models[3].last_answer and "secret" not in health.model_dump_json()


def test_health_without_the_backup_does_not_contact_cloudflare(keys):
    keys.setenv("MODEL_BACKUP", "off")
    lists = Lists({"data": [{"id": AGENT_1_MODEL}]})
    assert states(HealthCheck(Board(), lists).read()) == ["reachable", "not_listed", "off", "off"]
    keys.delenv("GROQ_API_KEY")
    assert states(HealthCheck(Board(), Lists()).read())[:2] == ["key_missing"] * 2


def test_the_share_of_the_day_is_counted_without_cached_input(keys):
    usage = {"total_tokens": 21_000, "prompt_tokens": 15_000, "completion_tokens": 6_000, "prompt_tokens_details": {"cached_tokens": 1_000}}
    models, board, _, _ = chain([(200, {**ONE, "usage": usage}, {"x-ratelimit-remaining-requests": "97"})], [])
    ask(models)
    groq = HealthCheck(board, Lists(GROQ_LIST, CLOUDFLARE_LIST)).read().models[1]
    assert groq.used_today == 0.1 and groq.requests_left == 97 and models.tokens_used == 21_000
    assert CLOUDFLARE.share_of_day({AGENT_2_MODEL: (100_000, 0), AGENT_1_MODEL: (0, 0)})[AGENT_1_MODEL] == pytest.approx(0.318, abs=0.001)


def test_the_api_reports_health_and_logs_the_real_model(keys, log):
    from fastapi.testclient import TestClient

    from backend.main import app, get_health, get_model

    read = {"age": 60, "sex": None, "location": None, "travel_miles": None, "preferred_phases": [], "facts": [],
            "conflicts": [], "conditions": ["asthma"], "terms": []}
    models, board, _, _ = chain([limited(4000)], [said(read)])
    app.dependency_overrides |= {get_model: lambda: models, get_health: lambda: HealthCheck(board, Lists(GROQ_LIST, CLOUDFLARE_LIST))}
    try:
        api = TestClient(app)
        assert api.post("/api/profile", json={"text": "I am 60 and I have asthma."}).status_code == 200
        body = api.get("/api/health/models").json()
    finally:
        for name in (get_model, get_health):
            app.dependency_overrides.pop(name)
    assert body["backup_on"] and [m["state"] for m in body["models"]] == ["limit_reached", "reachable", "working", "reachable"]
    assert f",@cf/{AGENT_1_MODEL}," in (log.folder / "llm_metrics.csv").read_text() and json.dumps(body)
