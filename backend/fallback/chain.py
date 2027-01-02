"""Asks the first provider, and the next one when it cannot answer.

Only the one request that failed moves on. It carries the patient's saved facts and the lines still to
be read, so finished answers are kept and nothing is asked twice. The backup is off unless MODEL_BACKUP
is "on". The scripts that score the app use ModelClient itself, so a score never mixes providers.
"""

import logging
import os
from collections import Counter

from pydantic import BaseModel

from ..agents.errors import AllowanceUsed, BadReply, ModelUnavailable
from ..agents.model import ModelClient
from ..agents.providers import PROVIDERS, Groq
from .board import SHORT_PAUSE_SECONDS, Board

logger = logging.getLogger(__name__)


def backup_on() -> bool:
    return os.getenv("MODEL_BACKUP", "").strip().lower() == "on"


def providers_in_use() -> list[Groq]:
    """The first provider, then every backup that is switched on and has its keys."""
    first, *others = PROVIDERS
    return [first, *(other for other in others if backup_on() and not other.missing())]


class ModelChain:
    """Answers `ask` the way ModelClient does, so the agents and the log use either."""

    def __init__(self, board: Board, clients: list[ModelClient] | None = None):
        self._board = board
        self._clients = clients or [ModelClient(provider=provider) for provider in providers_in_use()]
        self.answered_by: list[str] = []

    @property
    def tokens_used(self) -> int:
        return sum(client.tokens_used for client in self._clients)

    @property
    def spent(self) -> Counter:
        return sum((client.spent for client in self._clients), Counter())

    def model_id(self, model: str) -> str:
        return self._clients[0].model_id(model)

    def pinned(self, model_id: str | None) -> "ModelChain":
        """Only the provider that gave an earlier answer, for comparisons where a switch would look like a finding."""
        for client in self._clients:
            if model_id and model_id == client.model_id(model_id.removeprefix("@cf/")):
                return ModelChain(self._board, [client])
        return ModelChain(self._board, self._clients[:1])

    def ask(
        self, model: str, instructions: str, content: str, reply: type[BaseModel], max_tokens: int, repeat_cut_off: bool = True
    ) -> BaseModel:
        ready = [client for client in self._clients if not self._board.paused(client.model_id(model))]
        problems: list[ModelUnavailable] = []
        # With every provider paused, each is still tried: a pause is a guess, and a guess must not block the app.
        for client in ready or self._clients:
            model_id = client.model_id(model)
            before = client.spent.copy()
            try:
                found = client.ask(model, instructions, content, reply, max_tokens, repeat_cut_off)
            except ModelUnavailable as error:
                self._note(model_id, error)
                if isinstance(error, BadReply) and error.cut_off and not repeat_cut_off:
                    raise  # The caller asks for less at a time, which is cheaper than the same again elsewhere.
                problems.append(error)
                continue
            finally:
                self._count(client, model_id, before)
            self._board.answered(model_id)
            self.answered_by.append(model_id)
            return found
        # A bad reply concerns one request only, so the app may go on with the others.
        raise next((p for kind in (BadReply, AllowanceUsed) for p in problems if isinstance(p, kind)), problems[0])

    def _note(self, model_id: str, error: ModelUnavailable) -> None:
        logger.warning("%s could not answer (%s)", model_id, error.code)
        if isinstance(error, BadReply):
            return  # It works, only not for this request.
        seconds = error.seconds if isinstance(error, AllowanceUsed) else None
        self._board.failed(model_id, error.code, seconds or SHORT_PAUSE_SECONDS)

    def _count(self, client: ModelClient, model_id: str, before: Counter) -> None:
        # Groq does not count cached input towards its limits.
        read, cached, written = (client.spent[n] - before[n] for n in ("input_tokens", "cached_tokens", "output_tokens"))
        self._board.spent(model_id, read - cached, written, client.requests_left.get(model_id))
