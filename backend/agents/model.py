"""The one place that talks to a language model. Changing provider means changing this file."""

import logging
import os
import time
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
CUT_OFF = "it was cut off at the length limit"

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


class ModelClient:
    def __init__(self, session: requests.Session | None = None, api_key: str | None = None, sleep=time.sleep):
        self._session = session or requests.Session()
        self._api_key = api_key
        self._sleep = sleep
        self.tokens_used = 0
        self.rejected = 0

    def ask(self, model: str, instructions: str, content: str, reply: type[Reply], max_tokens: int) -> Reply:
        """Asks once, and up to twice more if the reply does not fit. Never logs what the patient wrote."""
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
            text, problem = self._send(body | {"temperature": temperature})
            if text is not None:
                try:
                    return reply.model_validate_json(text)
                except ValidationError:
                    problem = "it does not match the schema"
            logger.warning("%s, %s, try %s: reply not used, %s", model, reply.__name__, attempt, problem)
            if problem == CUT_OFF and attempt > 1:
                break  # Each of these can cost the full length, and another try would seldom be shorter.
        raise BadReply("The model's reply did not have the expected form")

    def usage(self) -> str:
        """The tokens used, for printing."""
        if not self.rejected:
            return str(self.tokens_used)
        return f"at least {self.tokens_used} (Groq does not report them for rejected replies, and there were {self.rejected})"

    def _send(self, body: dict) -> tuple[str | None, str]:
        """Returns the reply's text, or None and the reason if it is unusable and worth asking for again."""
        key = self._api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise ModelUnavailable(
                "GROQ_API_KEY is not set. On your computer, add it to the .env file in the project folder. "
                "On GitHub, add it as a repository secret under Settings > Secrets and variables > Actions"
            )
        waits = failures = 0
        while True:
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
                return None, f"Groq rejected it after {self._rejected_length(response)} characters"
            elif status == 401:
                raise ModelUnavailable("Groq did not accept GROQ_API_KEY")
            else:
                raise ModelUnavailable(f"Groq answered with status {status}")

    def _count(self, response: requests.Response) -> None:
        try:
            self.tokens_used += response.json()["usage"]["total_tokens"]
        except (ValueError, KeyError, TypeError):
            pass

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
    def _rejected_length(response: requests.Response) -> int:
        """Only the length, because the text can repeat what the patient wrote."""
        try:
            return len(response.json()["error"].get("failed_generation") or "")
        except (ValueError, KeyError, TypeError, AttributeError):
            return 0

    @staticmethod
    def _seconds_to_wait(response: requests.Response) -> float:
        try:
            return max(1.0, float(response.headers["retry-after"]))
        except (KeyError, ValueError):
            return 20.0

    @staticmethod
    def _error_code(response: requests.Response) -> str | None:
        try:
            return response.json()["error"].get("code")
        except (ValueError, KeyError, TypeError, AttributeError):
            return None
