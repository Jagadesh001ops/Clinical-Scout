"""Says whether each model can be used, without asking one to write anything, so it costs no tokens.

It reads each provider's list of models and what the app last saw. A listed model is "reachable". It is
only "working" after a real answer, because a list cannot show that a model answers.
"""

import time
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Literal

import requests
from pydantic import BaseModel, Field

from ..agents.providers import AGENT_1_MODEL, AGENT_2_MODEL, PROVIDERS, Groq
from .board import Board
from .chain import backup_on

KEEP_SECONDS = 60
TIMEOUT_SECONDS = 5
RECENT = timedelta(minutes=15)
JOBS = {AGENT_1_MODEL: "Reading descriptions and searching", AGENT_2_MODEL: "Checking trials"}

State = Literal["working", "reachable", "limit_reached", "unreachable", "key_rejected", "key_missing", "not_listed", "off"]


class ModelHealth(BaseModel):
    provider: str
    role: Literal["first", "backup"]
    model: str
    job: str
    state: State
    last_answer: datetime | None = Field(description="Since the API started")
    requests_left: int | None = Field(description="Today, as the provider last reported it")
    used_today: float = Field(description="Our estimate of the share of the free daily limit that this API has used since it started")


class Health(BaseModel):
    backup_on: bool
    can_answer: bool = Field(description="Whether both jobs have a model that seems to work")
    models: list[ModelHealth]


class HealthCheck:
    def __init__(self, board: Board, session: requests.Session | None = None, clock=time.monotonic):
        self._board = board
        self._session = session or requests.Session()
        self._clock = clock
        self._lists: dict[str, tuple[float, State | set[str]]] = {}
        self._lock = Lock()

    def read(self) -> Health:
        models = []
        for provider in PROVIDERS:
            first = provider is PROVIDERS[0]
            tokens = {model: self._board.tokens(provider.model_id(model)) for model in JOBS}
            shares = provider.share_of_day(tokens)
            for model, job in JOBS.items():
                model_id = provider.model_id(model)
                seen = self._board.seen(model_id)
                models.append(ModelHealth(
                    provider=provider.label, role="first" if first else "backup", model=model_id, job=job,
                    state=self._state(provider, model_id) if first or backup_on() else "off",
                    last_answer=seen.answered_at, requests_left=seen.requests_left, used_today=round(shares[model], 3),
                ))
        usable = {item.job for item in models if item.state in ("working", "reachable")}
        return Health(backup_on=backup_on(), can_answer=len(usable) == len(JOBS), models=models)

    def listed(self, provider: Groq) -> dict[str, State]:
        """Whether a provider's list holds each model the app needs, also while the backup is off."""
        return {provider.model_id(model): self._state(provider, provider.model_id(model)) for model in JOBS}

    def _state(self, provider: Groq, model_id: str) -> State:
        if provider.missing():
            return "key_missing"
        seen = self._board.seen(model_id)
        if seen.answered_at and not seen.problem and datetime.now(timezone.utc) - seen.answered_at < RECENT:
            return "working"  # A real answer says more than any list.
        listed = self._listed(provider)
        if isinstance(listed, str):
            return listed
        if model_id not in listed:
            return "not_listed"
        if self._board.paused(model_id):
            return "limit_reached" if seen.problem == "allowance_used" else "unreachable"
        return "reachable"

    def _listed(self, provider: Groq) -> State | set[str]:
        """The names of the provider's models, or why they could not be read. Kept for a minute."""
        with self._lock:
            at, found = self._lists.get(provider.name, (0.0, None))
            if found is None or self._clock() - at >= KEEP_SECONDS:
                found = self._fetch(provider)
                self._lists[provider.name] = (self._clock(), found)
            return found

    def _fetch(self, provider: Groq) -> State | set[str]:
        try:
            response = self._session.get(
                provider.list_address(), headers={"Authorization": f"Bearer {provider.key()}"}, timeout=TIMEOUT_SECONDS
            )
            if response.status_code in (401, 403):
                return "key_rejected"
            if response.status_code != 200:
                return "unreachable"
            body = response.json()
            return {item.get(field) for item in body.get("data") or body.get("result") or [] for field in ("id", "name")}
        except (requests.RequestException, ValueError, AttributeError, TypeError):
            return "unreachable"
