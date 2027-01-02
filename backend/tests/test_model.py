import pytest
import requests
from pydantic import BaseModel, Field

from backend.agents.checker import INSTRUCTIONS, CheckReply
from backend.agents.errors import AllowanceUsed, BadReply, ModelUnavailable
from backend.agents.intake import INTAKE_INSTRUCTIONS, AdjustReply, IntakeReply
from backend.agents.model import ModelClient, strict_schema
from backend.agents.profile import FactName
from backend.tests.fake_model import limited, model, said


class Answer(BaseModel):
    number: int = Field(ge=1)


def ask(client):
    return client.ask("a-model", "Rules", "Question", Answer, max_tokens=100)


@pytest.mark.parametrize("reply", [IntakeReply, AdjustReply, CheckReply])
def test_schemas_meet_the_strict_rules(reply):
    allowed = {"type", "properties", "required", "additionalProperties", "items", "enum", "anyOf", "$ref", "$defs", "description"}

    def walk(node):
        assert set(node) <= allowed
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert node["required"] == list(node["properties"])
        children = [*node.get("properties", {}).values(), *node.get("$defs", {}).values(), *node.get("anyOf", [])]
        for child in children + ([node["items"]] if "items" in node else []):
            walk(child)

    walk(strict_schema(reply))


def test_sends_strict_structured_request():
    client, groq, _ = model(said({"number": 1}))
    assert ask(client).number == 1
    sent = groq.asked[0]
    assert sent["response_format"]["json_schema"]["strict"] is True
    assert sent["messages"][0] == {"role": "system", "content": "Rules"}


REJECTED = (400, {"error": {"code": "json_validate_failed", "failed_generation": "I am 67"}})
CUT = said({"number": 1}, finish="length")


@pytest.mark.parametrize("bad", [said("not json"), said({"number": 0}), {"choices": []}, REJECTED])
def test_an_unusable_reply_is_asked_for_again_with_more_variation(bad):
    client, _, _ = model(bad, bad, said({"number": 1}))
    assert ask(client).number == 1
    client, groq, _ = model(bad, bad, bad)
    with pytest.raises(BadReply):
        ask(client)
    assert [sent["temperature"] for sent in groq.asked] == [0, 0.3, 0.6]


def test_a_reply_that_is_cut_off_is_asked_for_only_twice():
    client, groq, _ = model(CUT, CUT)
    with pytest.raises(BadReply):
        ask(client)
    assert len(groq.asked) == 2


def test_a_caller_that_can_ask_for_less_gets_no_repeat_of_a_cut_off_reply():
    client, groq, _ = model(CUT)
    with pytest.raises(BadReply):
        client.ask("a-model", "Rules", "Question", Answer, max_tokens=100, repeat_cut_off=False)
    assert len(groq.asked) == 1


def test_rejected_replies_are_reported_without_their_text(caplog):
    client, _, _ = model(REJECTED, said({"number": 1}))
    ask(client)
    assert "try 1: reply not used, Groq rejected it, as its JSON breaks at character 0" in caplog.text and "67" not in caplog.text
    assert client.usage().startswith("at least ")


@pytest.mark.parametrize(
    "text, reason",
    [
        ('{"number": 1, "why": "You are 58 and', "cut off before its end, after"),
        ('{"number": 1, ', "cut off before its end"),
        ('{"number": 1} and {"more', "breaks at character 14"),
        ('{"number": 0}', "does not match the schema"),
        ('{"number": "Anna, 67"}', "(number: int_parsing x1)"),
        ('{"number": 1, "Anna": 67}', "(the app could have read it)"),
        ("max completion tokens reached before generating a valid document", "cut off before its end"),
        (None, "did not give its text"),
    ],
)
def test_the_reason_for_a_rejected_reply_is_logged(text, reason, caplog):
    client, _, _ = model((400, {"error": {"code": "json_validate_failed", "failed_generation": text}}), said({"number": 1}))
    ask(client)
    assert reason in caplog.text and "58" not in caplog.text


def test_a_refused_request_is_tried_again_and_says_why_without_the_message(caplog):
    refused = (400, {"error": {"code": "odd_code", "type": "invalid_request_error", "message": "I am 67"}})
    client, _, _ = model(refused, said({"number": 1}))
    assert ask(client).number == 1
    assert "Groq refused the request (odd_code, invalid_request_error)" in caplog.text and "67" not in caplog.text
    client, _, _ = model(refused, refused, refused)
    with pytest.raises(BadReply):
        ask(client)


@pytest.mark.parametrize("instructions", [INTAKE_INSTRUCTIONS, INSTRUCTIONS])
def test_the_instructions_list_every_fact_name(instructions):
    assert all(name.value in instructions for name in FactName) and "{" not in instructions


def test_waits_out_a_minute_limit():
    client, _, slept = model(limited(12), said({"number": 1}))
    assert ask(client).number == 1 and slept == [12]


def test_daily_limit_stops_at_once():
    client, _, slept = model(limited(4000))
    with pytest.raises(AllowanceUsed):
        ask(client)
    assert slept == []


def test_minute_limit_does_not_wait_forever():
    client, _, slept = model(*[limited(5)] * 4)
    with pytest.raises(AllowanceUsed):
        ask(client)
    assert len(slept) == 3


@pytest.mark.parametrize(
    "replies",
    [[requests.ConnectionError()] * 2, [(503, {})] * 2, [(401, {})], [(400, {"error": {"code": "other"}})] * 3, [(413, {})]],
)
def test_failures_are_reported(replies):
    client, groq, _ = model(*replies)
    with pytest.raises(ModelUnavailable):
        ask(client)
    assert groq.replies == []


def test_a_missing_key_is_explained(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ModelUnavailable, match="GROQ_API_KEY is not set.*repository secret"):
        ask(ModelClient())
