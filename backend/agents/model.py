"""The one place that talks to a language model. What differs between providers is in providers.py."""

import json
import logging
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, TypeVar

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from .errors import AllowanceUsed, BadReply, ModelUnavailable
from .providers import AGENT_1_MODEL, AGENT_2_MODEL, GROQ, Groq  # noqa: F401, as the agents import the names from here

load_dotenv(Path(__file__).parents[2] / ".env")

TIMEOUT_SECONDS = 60
LONGEST_WAIT_SECONDS = 65  # A per-minute limit clears within this; a daily one does not.
MAX_WAITS = 3
RETRY_STATUSES = {408, 500, 502, 503, 504}
# At 0 a repeated request tends to get the same unusable reply, so each retry varies more.
TEMPERATURES = (0, 0.3, 0.6)
CUT_OFF = "it was cut off before its end"

logger = logging.getLogger(__name__)

Reply = TypeVar("Reply", bound=BaseModel)


def strict_schema(reply: type[BaseModel]) -> dict[str, Any]:
    """The reply's JSON schema in the form Groq's strict mode accepts.

    Every field must be required and every object closed. Length and range limits are
    left out, because Groq does not list them as supported; pydantic still checks them.
    """

    def tidy(node: Any) -> Any:
        if isinstance(node, list):
            return [tidy(item) for item in node]
        if not isinstance(node, dict):
            return node
        kept = {}
        for key, value in node.items():
            if key in ("properties", "$defs"):
                kept[key] = {name: tidy(child) for name, child in value.items()}
            elif key in ("type", "items", "enum", "anyOf", "$ref", "description"):
                kept[key] = tidy(value)
        if "properties" in kept:
            kept["required"] = list(kept["properties"])
            kept["additionalProperties"] = False
        return kept

    return tidy(reply.model_json_schema())


def _misfits(text: str, reply: type[Reply]) -> str:
    """Which fields of a reply do not fit, and how. Only names from our own schema, never what the reply says."""
    try:
        reply.model_validate_json(text)
    except ValidationError as error:
        found = Counter(
            f"{'.'.join(part for part in problem['loc'] if isinstance(part, str)) or 'the whole reply'}: {problem['type']}"
            for problem in error.errors(include_input=False, include_url=False)
        )
        return ", ".join(f"{what} x{times}" for what, times in found.most_common(5))
    return "unknown"


class ModelClient:
    """Asks one provider."""

    def __init__(
        self, session: requests.Session | None = None, api_key: str | None = None, sleep=time.sleep, provider: Groq = GROQ
    ):
        self.provider = provider
        self._session = session or requests.Session()
        self._api_key = api_key
        self._sleep = sleep
        self.tokens_used = 0
        self.rejected = 0
        self.requests = 0
        self.spent = Counter()  # Where the tokens went, as the provider reports them.
        self.answered_by: list[str] = []  # The model behind each usable reply, in order.
        self.requests_left: dict[str, int] = {}  # Today, for each model. Only Groq reports it.

    def model_id(self, model: str) -> str:
        return self.provider.model_id(model)

    def pinned(self, model_id: str | None) -> "ModelClient":
        """A client that never changes provider. This one never does."""
        return self

    def ask(
        self, model: str, instructions: str, content: str, reply: type[Reply], max_tokens: int, repeat_cut_off: bool = True
    ) -> Reply:
        """Asks once, and up to twice more if the reply does not fit. Never logs what the patient wrote.

        A caller that can ask for less at a time sets repeat_cut_off to False, because a repeat costs the full length.
        """
        body = {
            "model": self.model_id(model),
            # The instructions never change, so they come first: Groq does not count cached tokens.
            "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": content}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": reply.__name__, "strict": True, "schema": strict_schema(reply)},
            },
            "reasoning_effort": "low",
            **self.provider.limits(max_tokens),
        }
        for attempt, temperature in enumerate(TEMPERATURES, 1):
            output = self.spent["output_tokens"]
            text, problem = self._send(body | {"temperature": temperature}, reply)
            if text is not None:
                try:
                    found = reply.model_validate_json(text)
                    self.answered_by.append(body["model"])
                    return found
                except ValidationError:
                    problem = "it does not match the schema"
            self.spent["unusable_replies"] += 1
            self.spent["unusable_output_tokens"] += self.spent["output_tokens"] - output
            logger.warning("%s, %s, try %s: reply not used, %s", body["model"], reply.__name__, attempt, problem)
            if problem.startswith(CUT_OFF) and (attempt > 1 or not repeat_cut_off):
                break  # Another try would seldom be shorter.
        raise BadReply("The model's reply did not have the expected form", cut_off=problem.startswith(CUT_OFF))

    def usage(self) -> str:
        """The tokens and requests used, for printing. Providers limit one or both."""
        split = (
            f"{self.tokens_used} in {self.requests} requests: {self.spent['input_tokens']} input, of which "
            f"{self.spent['cached_tokens']} cached, and {self.spent['output_tokens']} output, of which {self.spent['reasoning_tokens']} reasoning"
        )
        if not self.rejected:
            return split
        return (
            f"at least {split} "
            f"({self.provider.label} does not report the tokens of rejected replies, and there were {self.rejected})"
        )

    def _send(self, body: dict, reply: type[Reply]) -> tuple[str | None, str]:
        """Returns the reply's text, or None and the reason if it is unusable and worth asking for again."""
        label, missing = self.provider.label, self.provider.missing()
        if missing and not self._api_key:
            raise ModelUnavailable(
                f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not set. On your computer, add it to the .env "
                "file in the project folder. On GitHub, add it as a repository secret under Settings > Secrets and variables > Actions"
            )
        headers = {"Authorization": f"Bearer {self._api_key or self.provider.key()}"}
        waits = failures = 0
        while True:
            self.requests += 1
            try:
                response = self._session.post(
                    self.provider.chat_address(), json=body, headers=headers, timeout=TIMEOUT_SECONDS
                )
            except requests.RequestException:
                failures += 1
                if failures == 2:
                    raise ModelUnavailable(f"{label} could not be reached") from None  # Its details can hold an account ID.
                self._sleep(1)
                continue
            status = response.status_code
            if status == 200:
                self._count(response, body["model"])
                return self._text(response)
            if status == 429:
                wait = self.provider.daily_limit_wait(self._error_code(response)) or self._seconds_to_wait(response)
                waits += 1
                if wait > LONGEST_WAIT_SECONDS or waits > MAX_WAITS:
                    raise AllowanceUsed(f"{label}'s free model allowance is used up for now", wait)
                self._sleep(wait)
            elif status in RETRY_STATUSES and failures == 0:
                failures += 1
                self._sleep(1)
            elif status == 400 and self._error_code(response) == "json_validate_failed":
                self.rejected += 1
                text = self._readable(response, reply)
                return (text, "") if text else (None, self._why_rejected(response, reply))
            elif status == 400:
                # One description can be refused when all others work, so the caller goes on with the rest.
                self.rejected += 1
                return None, f"{label} refused the request ({self._error_kind(response)})"
            elif status == 401:
                raise ModelUnavailable(f"{label} did not accept {self.provider.settings[0]}")
            else:
                raise ModelUnavailable(f"{label} answered with status {status} ({self._error_kind(response)})")

    def _count(self, response: requests.Response, model_id: str) -> None:
        try:
            self.requests_left[model_id] = int(response.headers["x-ratelimit-remaining-requests"])
        except (KeyError, ValueError):
            pass
        try:
            usage = response.json()["usage"]
            self.tokens_used += usage["total_tokens"]
        except (ValueError, KeyError, TypeError):
            return
        prompt, completion = usage.get("prompt_tokens_details") or {}, usage.get("completion_tokens_details") or {}
        for name, count in (
            ("input_tokens", usage.get("prompt_tokens")), ("cached_tokens", prompt.get("cached_tokens")),
            ("output_tokens", usage.get("completion_tokens")), ("reasoning_tokens", completion.get("reasoning_tokens")),
        ):
            self.spent[name] += count or 0

    @staticmethod
    def _text(response: requests.Response) -> tuple[str | None, str]:
        try:
            choice = response.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                return None, CUT_OFF
            text = choice["message"]["content"]
            # Cloudflare can hand over the reply already read, and not as text.
            return (json.dumps(text) if isinstance(text, dict) else text or None), "it is empty"
        except (ValueError, KeyError, IndexError, TypeError):
            return None, "it is empty"

    @staticmethod
    def _readable(response: requests.Response, reply: type[Reply]) -> str | None:
        """The text of a rejected reply that our own form can still read, such as one with a single misnamed fact."""
        try:
            text = response.json()["error"]["failed_generation"]
            reply.model_validate_json(text)
        except (ValueError, KeyError, TypeError):
            return None
        logger.warning("%s: Groq rejected a reply, but it was complete and is used", reply.__name__)
        return text

    @staticmethod
    def _why_rejected(response: requests.Response, reply: type[Reply]) -> str:
        """What is wrong with a rejected reply. Never its text, which can repeat what the patient wrote."""
        try:
            text = (response.json()["error"].get("failed_generation") or "").strip()
        except (ValueError, KeyError, TypeError, AttributeError):
            text = ""
        if not text:
            return "Groq rejected it and did not give its text"
        if text.startswith("max completion tokens"):
            return CUT_OFF
        try:
            json.loads(text)
        except json.JSONDecodeError as error:
            unfinished = error.pos >= len(text) - 1 or error.msg.startswith("Unterminated string")
            if unfinished:
                return f"{CUT_OFF}, after {len(text)} characters"
            return f"Groq rejected it, as its JSON breaks at character {error.pos} of {len(text)}"
        return f"Groq rejected it, as its JSON does not match the schema, at {len(text)} characters ({_misfits(text, reply)})"

    @staticmethod
    def _seconds_to_wait(response: requests.Response) -> float:
        try:
            return max(1.0, float(response.headers["retry-after"]))
        except (KeyError, ValueError):
            return 20.0

    @staticmethod
    def _error(response: requests.Response) -> dict:
        """The details of an error. Groq sends one, and Cloudflare a list."""
        try:
            body = response.json()
            error = body.get("error") or (body.get("errors") or [{}])[0]
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            return {}
        return error if isinstance(error, dict) else {}

    @classmethod
    def _error_kind(cls, response: requests.Response) -> str:
        """The provider's own code and type for an error. Not its message, which could repeat what the patient wrote."""
        error = cls._error(response)
        kinds = [str(error[name]) for name in ("code", "type", "param") if isinstance(error.get(name), (str, int))]
        return ", ".join(kind for kind in kinds if re.fullmatch(r"[\w.\[\]]{1,60}", kind)) or "no reason given"

    @classmethod
    def _error_code(cls, response: requests.Response) -> str | None:
        code = cls._error(response).get("code")
        return None if code is None else str(code)
