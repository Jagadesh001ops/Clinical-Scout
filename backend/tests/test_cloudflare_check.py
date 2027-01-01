"""The Cloudflare test must pass good replies, fail bad ones and never show the token or account."""

import pytest
import requests

from backend.scripts import cloudflare_check
from backend.scripts.cloudflare_check import EXPECTED, main
from backend.tests.fake_model import FakeGroq, said

FACTS = [
    ("condition", "colon cancer", "colon cancer"),
    ("stage", "stage 4", "stage 4"),
    ("spread", "liver", "spread to my liver"),
    ("spread", "No spread to the brain", "A brain scan in the spring was clear"),
    ("prior_treatments", "FOLFOX", "FOLFOX"),
    ("prior_treatments", "FOLFIRI", "FOLFIRI"),
    ("ecog_status", "1", "My ECOG status is 1"),
]
INTAKE = {
    "age": 58, "sex": "FEMALE", "location": "Chicago, IL", "travel_miles": 50, "preferred_phases": [],
    "facts": [{"name": name, "value": value, "said": words} for name, value, words in FACTS],
    "conflicts": [], "conditions": ["colon cancer", "colorectal cancer"], "terms": [],
}
# For each rule, the kind of fact and its place in the list the model sees.
USES = [("age", 10), ("stage", 2), ("ecog_status", 8), ("prior_treatments", 5), ("blood_counts", 0),
        ("prior_treatments", 6), ("spread", 4), ("infections", 0), ("other_conditions", 0)]


def check(**changed):
    rows = [
        {"copied": rule, "line": number, "plain": rule, "fact": fact, "uses": [use] if use else [],
         "why": "One plain sentence here.", "verdict": changed.get(f"line{number}", verdict), "settles": None}
        for number, ((rule, verdict), (fact, use)) in enumerate(zip(EXPECTED.items(), USES), 1)
    ]
    return said({"requirements": rows, "about": "It tests a tablet.", "questions": [], "records": []})


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "secret-account")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "secret-token")


def test_passes_when_both_agents_answer_well(capsys):
    cloudflare = FakeGroq(said(INTAKE), check())
    assert main(cloudflare) == 0
    assert cloudflare.asked[0]["model"] == "@cf/openai/gpt-oss-20b"
    assert "from the facts Groq saved" in capsys.readouterr().out


def test_an_answer_given_as_an_object_is_fine():
    reply = said(INTAKE)
    reply["choices"][0]["message"]["content"] = INTAKE
    assert main(FakeGroq(reply, check())) == 0


def test_tries_the_second_form_when_the_first_is_refused(capsys):
    refused = (400, {"errors": [{"code": 5006, "message": "bad response_format"}]})
    cloudflare = FakeGroq(refused, said(INTAKE), check())
    assert main(cloudflare) == 0
    assert "schema" in cloudflare.asked[0]["response_format"]["json_schema"]
    assert "properties" in cloudflare.asked[1]["response_format"]["json_schema"]
    assert "bad response_format" in capsys.readouterr().out


def test_fails_when_no_reply_has_the_expected_form():
    assert main(FakeGroq(*[said("Here is the profile: 58 years old")] * 4)) == 1


def test_fails_on_a_wrong_verdict(capsys):
    assert main(FakeGroq(said(INTAKE), check(line2="not_met"))) == 1
    assert "Stage IV colon or rectal cancer: expected met, got not_met" in capsys.readouterr().out


def test_stops_at_once_when_the_allowance_is_used(capsys):
    cloudflare = FakeGroq((429, {"errors": [{"message": "daily free allocation used"}]}))
    assert main(cloudflare) == 1
    assert len(cloudflare.asked) == 1


def test_agent_2_carries_on_from_the_facts_groq_saved():
    intake = {**INTAKE, "facts": []}
    cloudflare = FakeGroq(said(intake), check())
    main(cloudflare)
    sent = cloudflare.asked[1]["messages"]
    assert len(sent) == 2  # The instructions and the facts, and no chat history.
    assert "FOLFIRI" in sent[1]["content"]


def test_never_shows_the_token_or_account(capsys):
    url = "https://api.cloudflare.com/client/v4/accounts/secret-account/ai"
    assert main(FakeGroq(*[requests.ConnectionError(url)] * 2)) == 1
    assert "secret-" not in capsys.readouterr().out


def test_names_the_missing_settings(monkeypatch, capsys):
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN")
    assert cloudflare_check.main(FakeGroq()) == 1
    assert "CLOUDFLARE_API_TOKEN" in capsys.readouterr().out
