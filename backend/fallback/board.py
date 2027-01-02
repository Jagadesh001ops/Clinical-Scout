"""What the app last saw of each model. It is kept in memory, so it starts empty when the API restarts."""

import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from threading import Lock

SHORT_PAUSE_SECONDS = 60


@dataclass
class Seen:
    answered_at: datetime | None = None
    problem: str | None = None  # The code of the last failure, cleared by the next answer.
    paused_until: float = 0
    requests_left: int | None = None


def _today() -> date:
    return datetime.now(timezone.utc).date()


class Board:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._seen: dict[str, Seen] = defaultdict(Seen)
        self._tokens: dict[str, tuple[int, int]] = {}
        self._day = _today()
        self._lock = Lock()

    def answered(self, model_id: str) -> None:
        with self._lock:
            seen = self._seen[model_id]
            seen.answered_at, seen.problem, seen.paused_until = datetime.now(timezone.utc), None, 0

    def failed(self, model_id: str, code: str, seconds: float = 0) -> None:
        """Notes a failure. The model is passed over for that long while another one can answer."""
        with self._lock:
            seen = self._seen[model_id]
            seen.problem, seen.paused_until = code, self._clock() + seconds

    def spent(self, model_id: str, read: int, written: int, requests_left: int | None) -> None:
        with self._lock:
            self._new_day()
            before = self._tokens.get(model_id, (0, 0))
            self._tokens[model_id] = (before[0] + read, before[1] + written)
            if requests_left is not None:
                self._seen[model_id].requests_left = requests_left

    def paused(self, model_id: str) -> bool:
        with self._lock:
            return self._seen[model_id].paused_until > self._clock()

    def seen(self, model_id: str) -> Seen:
        with self._lock:
            self._new_day()
            return Seen(**vars(self._seen[model_id]))

    def tokens(self, model_id: str) -> tuple[int, int]:
        with self._lock:
            self._new_day()
            return self._tokens.get(model_id, (0, 0))

    def _new_day(self) -> None:
        if self._day != _today():
            self._day = _today()
            self._tokens.clear()
            for seen in self._seen.values():
                seen.requests_left = None
