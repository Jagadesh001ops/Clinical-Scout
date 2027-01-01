"""Tests whether Cloudflare Workers AI could stand in for Groq. The app does not use Cloudflare yet.

    python -m backend.scripts.cloudflare_check

It runs both agents on Cloudflare with an invented patient and an invented trial, and checks
that the replies have the form the agents need and that the verdicts are right. Agent 2 starts
from facts that Groq saved earlier, the way a switch partway through a patient would.

It needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN. It never uses Groq.
"""

import json
import os
import sys

import requests
from pydantic import BaseModel, ValidationError

from ..agents.checker import TrialCheck, check_trial
from ..agents.errors import AllowanceUsed, BadReply, ModelUnavailable
from ..agents.intake import read_description
from ..agents.model import AGENT_1_MODEL, AGENT_2_MODEL, strict_schema
from ..agents.profile import FactName, Profile
from ..agents.words import says_absent
from ..trials.models import Trial
from .agents_check import DESCRIPTION

API_URL = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1/chat/completions"
TIMEOUT_SECONDS = 120
DAILY_NEURONS = 10_000
# Neurons per million tokens read and written, from Cloudflare's pricing page in December 2026.
NEURONS = {AGENT_1_MODEL: (18_182, 27_273), AGENT_2_MODEL: (31_818, 68_182)}
# Cloudflare does not say which form these models accept, so the test tries both.
FORMS = {
    "OpenAI form": lambda reply: {"name": reply.__name__, "strict": True, "schema": strict_schema(reply)},
    "Cloudflare form": strict_schema,
}

# Each invented rule, and the verdict the invented patient should get.
INCLUSION = {
    "Age 18 years or older": "met",
    "Stage IV colon or rectal cancer": "met",
    "ECOG performance status of 0 or 1": "met",
    "At least one earlier chemotherapy treatment for this cancer": "met",
    "Platelet count of at least 100,000 per microliter": "unknown",
}
EXCLUSION = {
    "Earlier treatment with FOLFIRI": "not_met",
    "Cancer that has spread to the brain": "met",
    "Active hepatitis B infection": "unknown",
    "Earlier organ transplant": "unknown",
}
EXPECTED = INCLUSION | EXCLUSION
TRIAL = Trial(
    nct_id="INVENTED",
    title="An invented study of a new tablet for colorectal cancer that has spread",
    status="RECRUITING",
    summary="This invented study tests whether a new tablet shrinks colorectal cancer that has spread.",
    criteria="\n".join(
        ["Inclusion Criteria:", "", *(f"* {rule}" for rule in INCLUSION), "", "Exclusion Criteria:", "", *(f"* {rule}" for rule in EXCLUSION)]
    ),
)

# What Groq saved for the same patient in the Live check of 31 December 2026.
SAVED_BY_GROQ = Profile(
    age=58,
    sex="FEMALE",
    location="Chicago, IL",
    conditions=["colon cancer", "colorectal cancer"],
    facts=[
        {"name": "condition", "value": "colon cancer"},
        {"name": "stage", "value": "stage 4"},
        {"name": "spread", "value": "liver"},
        {"name": "prior_treatments", "value": "FOLFOX"},
        {"name": "prior_treatments", "value": "FOLFIRI"},
        {"name": "last_treatment_date", "value": "November"},
        {"name": "ecog_status", "value": "1"},
        {"name": "spread", "value": "A brain scan in the spring was clear."},
        {"name": "other", "value": "brain scan clear"},
    ],
)


class CloudflareClient:
    """Answers `ask` the way ModelClient does, so the agents run on it unchanged."""

    def __init__(self, account: str, token: str, form: str, session: requests.Session | None = None):
        self._url = API_URL.format(account=account)
        self._token = token
        self._form = FORMS[form]
        self._session = session or requests.Session()
        self.replies = self.unusable = 0
        self.neurons = 0.0

    def ask(self, model: str, instructions: str, content: str, reply: type[BaseModel], max_tokens: int, repeat_cut_off: bool = True) -> BaseModel:
        body = {
            "model": f"@cf/{model}",
            "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": content}],
            "response_format": {"type": "json_schema", "json_schema": self._form(reply)},
            "reasoning_effort": "low",
            "max_tokens": max_tokens,
        }
        problem = ""
        for temperature in (0, 0.3):  # At 0, a repeated request tends to get the same unusable reply.
            answer = self._send(model, body | {"temperature": temperature})
            self.replies += 1
            try:
                choice = answer["choices"][0]
                text = choice["message"]["content"]
                if choice.get("finish_reason") == "length":
                    problem = "it was cut off"
                    if not repeat_cut_off:
                        self.unusable += 1
                        break
                else:
                    return reply.model_validate(text) if isinstance(text, dict) else reply.model_validate_json(text or "")
            except ValidationError as error:
                first = error.errors()[0]
                problem = f"{'.'.join(map(str, first['loc'])) or 'the reply'}: {first['msg']}"
            except (KeyError, IndexError, TypeError):
                problem = "it held no answer"
            self.unusable += 1
        raise BadReply(f"{reply.__name__} did not have the expected form ({problem})")

    def _send(self, model: str, body: dict) -> dict:
        try:
            response = self._session.post(
                self._url, json=body, headers={"Authorization": f"Bearer {self._token}"}, timeout=TIMEOUT_SECONDS
            )
        except requests.RequestException as error:
            # The error itself would show the account ID, which is part of the address.
            raise ModelUnavailable(f"Cloudflare could not be reached ({type(error).__name__})") from None
        try:
            answer = response.json()
        except ValueError:
            answer = {}
        if response.status_code != 200:
            details = answer.get("errors") or answer.get("error") or "no details"
            kind = AllowanceUsed if response.status_code == 429 else ModelUnavailable
            raise kind(f"Cloudflare answered with status {response.status_code}: {json.dumps(details)[:300]}")
        answer = answer.get("result") or answer  # Most of Cloudflare's own addresses wrap their reply in this.
        usage = answer.get("usage") or {}
        read, written = NEURONS[model]
        self.neurons += (usage.get("prompt_tokens", 0) * read + usage.get("completion_tokens", 0) * written) / 1_000_000
        return answer


def profile_mistakes(profile: Profile) -> list[tuple[bool, str]]:
    def values(name: FactName) -> str:
        return " ".join(fact.value.lower() for fact in profile.values().get(name, []))

    brain = [fact for fact in profile.facts if fact.name == FactName.spread and "brain" in fact.value.lower()]
    treatments = values(FactName.prior_treatments)
    return [
        (profile.age == 58 and profile.sex == "FEMALE", "Age and sex were read"),
        (profile.stage() == 4, "The stage was read as 4"),
        ("folfox" in treatments and "folfiri" in treatments, "Both earlier treatments were read"),
        ("1" in values(FactName.ecog_status), "The ECOG status was read"),
        (all(says_absent(fact.value) for fact in brain), "The clear brain scan was not saved as spread to the brain"),
        (any("colo" in name.lower() for name in profile.conditions), "It suggested a name to search for"),
    ]


def wrong_verdicts(result: TrialCheck) -> list[str]:
    """Rules whose verdict is not the expected one, or that were never read."""
    given: dict[str, set[str]] = {}
    for item in result.requirements:
        given.setdefault(item.quote, set()).add(item.verdict if item.fact is not None else "not read")
    return [
        f"{rule}: expected {expected}, got {' and '.join(sorted(given.get(rule, {'nothing'})))}"
        for rule, expected in EXPECTED.items()
        if given.get(rule) != {expected}
    ]


def show(name: str, result: TrialCheck) -> list[str]:
    print(f"\n{name}: {result.fit}, {result.counts}")
    for item in result.requirements:
        print(f"  [{item.verdict}] {item.quote}\n    You: {'; '.join(f.value for f in item.patient_facts) or '-'}\n    Why: {item.why}")
    wrong = wrong_verdicts(result)
    for text in wrong:
        print(f"  WRONG  {text}")
    return wrong


def first_working_form(account: str, token: str, session: requests.Session | None) -> tuple[CloudflareClient, Profile] | None:
    for form in FORMS:
        client = CloudflareClient(account, token, form, session)
        try:
            profile = read_description(DESCRIPTION, client)
        except AllowanceUsed:
            raise  # Another form would fail the same way.
        except ModelUnavailable as error:
            print(f"INFO  {form}: {error}")
            continue
        print(f"INFO  {form}: accepted")
        return client, profile
    return None


def main(session: requests.Session | None = None) -> int:
    account, token = (os.getenv(name, "").strip() for name in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"))
    if not account or not token:
        print(
            "FAIL  CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN are both needed. On GitHub, add them as "
            "repository secrets. On your computer, add them to the .env file in the project folder"
        )
        return 1

    outcomes: list[tuple[bool, str]] = []
    try:
        working = first_working_form(account, token, session)
        if working is None:
            print("FAIL  Cloudflare returned no structured reply that Agent 1 can use")
            return 1
        client, profile = working
        print("\nCLOUDFLARE, AGENT 1: profile")
        for fact in profile.facts:
            print(f"  {fact.name.value}: {fact.value} ({fact.source})")
        print(f"  search for: {profile.conditions}")
        outcomes += profile_mistakes(profile)

        # The saved facts are all that is handed over: no chat history, and nothing is read twice.
        result = check_trial(TRIAL, SAVED_BY_GROQ, client)
    except ModelUnavailable as error:
        print(f"FAIL  {error}")
        return 1

    wrong = show("CLOUDFLARE, AGENT 2, from the facts Groq saved", result)
    outcomes.append((not wrong, f"Every verdict is right ({len(wrong)} of {len(EXPECTED)} rules are wrong)"))

    print("\nRESULT")
    for ok, text in outcomes:
        print(("PASS  " if ok else "FAIL  ") + text)
    print(f"INFO  {client.unusable} of {client.replies} replies did not have the expected form")
    print(f"INFO  The accepted form used about {client.neurons:.0f} of the {DAILY_NEURONS:,} free neurons a day")
    return 0 if all(ok for ok, _ in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
