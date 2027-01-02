"""The one place that talks to a language model. Changing provider means changing this file."""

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

load_dotenv(Path(__file__).parents[2] / ".env")

API_URL = "https://api.groq.com/openai/v1/chat/completions"
AGENT_1_MODEL = "openai/gpt-oss-20b"
AGENT_2_MODEL = "openai/gpt-oss-120b"
TIMEOUT_SECONDS = 60
LONGEST_WAIT_SECONDS = 65  # A per-minute limit clears within this; a daily one does not.
MAX_WAITS = 3
RETRY_STATUSES = {500, 502, 503, 504}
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
    def __init__(self, session: requests.Session | None = None, api_key: str | None = None, sleep=time.sleep):
        self._session = session or requests.Session()
        self._api_key = api_key
        self._sleep = sleep
        self.tokens_used = 0
        self.rejected = 0
        self.requests = 0
        self.spent = Counter()  # Where the tokens went, as Groq reports them.

    def ask(
        self, model: str, instructions: str, content: str, reply: type[Reply], max_tokens: int, repeat_cut_off: bool = True
    ) -> Reply:
        """Asks once, and up to twice more if the reply does not fit. Never logs what the patient wrote.

        A caller that can ask for less at a time sets repeat_cut_off to False, because a repeat costs the full length.
        """
        body = {
            "model": model,
            # The instructions never change, so they come first: Groq does not count cached tokens.
            "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": content}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": reply.__name__, "strict": True, "schema": strict_schema(reply)},
            },
            "reasoning_effort": "low",
            "include_reasoning": False,
            "max_completion_tokens": max_tokens,
        }
        for attempt, temperature in enumerate(TEMPERATURES, 1):
            output = self.spent["output_tokens"]
            text, problem = self._send(body | {"temperature": temperature}, reply)
            if text is not None:
                try:
                    return reply.model_validate_json(text)
                except ValidationError:
                    problem = "it does not match the schema"
            self.spent["unusable_replies"] += 1
            self.spent["unusable_output_tokens"] += self.spent["output_tokens"] - output
            logger.warning("%s, %s, try %s: reply not used, %s", model, reply.__name__, attempt, problem)
            if problem.startswith(CUT_OFF) and (attempt > 1 or not repeat_cut_off):
                break  # Another try would seldom be shorter.
        raise BadReply("The model's reply did not have the expected form")

    def usage(self) -> str:
        """The tokens and requests used, for printing. Groq limits both."""
        split = (
            f"{self.tokens_used} in {self.requests} requests: {self.spent['input_tokens']} input, of which "
            f"{self.spent['cached_tokens']} cached, and {self.spent['output_tokens']} output, of which {self.spent['reasoning_tokens']} reasoning"
        )
        if not self.rejected:
            return split
        return (
            f"at least {split} "
            f"(Groq does not report the tokens of rejected replies, and there were {self.rejected})"
        )

    def _send(self, body: dict, reply: type[Reply]) -> tuple[str | None, str]:
        """Returns the reply's text, or None and the reason if it is unusable and worth asking for again."""
        key = self._api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise ModelUnavailable(
                "GROQ_API_KEY is not set. On your computer, add it to the .env file in the project folder. "
                "On GitHub, add it as a repository secret under Settings > Secrets and variables > Actions"
            )
        waits = failures = 0
        while True:
            self.requests += 1
            try:
                response = self._session.post(
                    API_URL, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=TIMEOUT_SECONDS
                )
            except requests.RequestException as error:
                failures += 1
                if failures == 2:
                    raise ModelUnavailable("Groq could not be reached") from error
                self._sleep(1)
                continue
            status = response.status_code
            if status == 200:
                self._count(response)
                return self._text(response)
            if status == 429:
                wait = self._seconds_to_wait(response)
                waits += 1
                if wait > LONGEST_WAIT_SECONDS or waits > MAX_WAITS:
                    raise AllowanceUsed("The free model allowance is used up for now")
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
                return None, f"Groq refused the request ({self._error_kind(response)})"
            elif status == 401:
                raise ModelUnavailable("Groq did not accept GROQ_API_KEY")
            else:
                raise ModelUnavailable(f"Groq answered with status {status}")

    def _count(self, response: requests.Response) -> None:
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
            if choice["finish_reason"] == "length":
                return None, CUT_OFF
            return (choice["message"]["content"] if choice["finish_reason"] == "stop" else None), "it is empty"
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
    def _error_kind(response: requests.Response) -> str:
        """Groq's own code and type for an error. Not its message, which could repeat what the patient wrote."""
        try:
            error = response.json()["error"]
            kinds = [error.get(name) for name in ("code", "type", "param")]
        except (ValueError, KeyError, TypeError, AttributeError):
            kinds = []
        return ", ".join(k for k in kinds if isinstance(k, str) and re.fullmatch(r"[\w.\[\]]{1,60}", k)) or "no reason given"

    @staticmethod
    def _error_code(response: requests.Response) -> str | None:
        try:
            return response.json()["error"].get("code")
        except (ValueError, KeyError, TypeError, AttributeError):
            return None
