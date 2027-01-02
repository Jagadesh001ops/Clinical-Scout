"""Adds rows to two CSV files, so the agents can be compared over time.

llm_metrics.csv has one row for every AI step. scores.csv has one row for every score of a run.
They hold measurements and ids only. Nothing the patient wrote, and none of the model's text, is
ever written here.
"""

import csv
import hashlib
import logging
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Iterator, Literal

from ..agents import checker, intake
from ..agents.checker import TrialCheck
from ..agents.errors import ModelUnavailable
from ..agents.model import AGENT_1_MODEL, AGENT_2_MODEL, ModelClient
from ..agents.profile import Profile
from .bias_test import BiasTest
from .measures import QualityReport, measure

DEFAULT_FOLDER = Path(__file__).parents[2] / "metrics"

Step = Literal["read_description", "search", "check_trial", "bias_test"]

METRICS = "llm_metrics.csv"
TOKEN_COLUMNS = [
    "input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens", "unusable_replies", "unusable_output_tokens",
]
METRICS_COLUMNS = [
    "time", "run_id", "source", "step", "model", "prompt", "outcome", "seconds", "tokens",
    *TOKEN_COLUMNS,
    "nct_id", "fit", "met", "unknown", "not_met", "unread", "left_out",
    "words", "words_per_requirement", "too_long", "specific", "scored", "bias_signs",
]
SCORES = "scores.csv"
SCORES_COLUMNS = ["time", "run_id", "source", "trials", "measure", "nct_id", "rating", "value", "out_of"]
SCORES_KEY = ("run_id", "measure", "nct_id")


def _fingerprint(*texts: str) -> str:
    """Changes whenever the instructions do, so rows from before and after a change can be told apart."""
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()[:8]


STEPS = {
    "read_description": (AGENT_1_MODEL, _fingerprint(intake.INTAKE_INSTRUCTIONS)),
    "search": (AGENT_1_MODEL, _fingerprint(intake.ADJUST_INSTRUCTIONS)),
    "check_trial": (AGENT_2_MODEL, _fingerprint(checker.INSTRUCTIONS)),
    "bias_test": (AGENT_2_MODEL, _fingerprint(checker.INSTRUCTIONS)),
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def answer_metrics(profile: Profile, check: TrialCheck) -> dict:
    report = measure(profile, [check])
    return {
        "fit": check.fit,
        **{verdict: sum(r.verdict == verdict for r in check.requirements) for verdict in ("met", "unknown", "not_met")},
        "unread": sum(r.fact is None for r in check.requirements),
        "left_out": len(check.left_out),
        "words": report.verbosity.words,
        "words_per_requirement": report.verbosity.words_per_requirement,
        "too_long": report.verbosity.too_long,
        "specific": report.specificity.specific,
        "scored": report.specificity.scored,
        "bias_signs": len(report.bias.signs),
    }


class MetricsLog:
    """Rows that cannot be saved, for example while Excel has the file open, wait for the next save."""

    def __init__(self, folder: Path | None = None):
        self.folder = folder or Path(os.getenv("METRICS_DIR") or DEFAULT_FOLDER)
        self._waiting: dict[str, list[dict]] = {METRICS: [], SCORES: []}
        self._lock = Lock()

    @contextmanager
    def step(self, step: Step, run_id: str, model: ModelClient, source: str = "app", nct_id: str = "") -> Iterator[dict]:
        """Times one AI step and saves its row, also when it fails. More values can be added to the row."""
        name, prompt = STEPS[step]
        row = {"run_id": run_id, "source": source, "step": step, "model": name, "prompt": prompt, "nct_id": nct_id}
        started, tokens, spent, answers = time.monotonic(), model.tokens_used, model.spent.copy(), len(model.answered_by)
        outcome = "ok"
        try:
            yield row
        except Exception as error:
            outcome = error.code if isinstance(error, ModelUnavailable) else type(error).__name__
            raise
        finally:
            row |= {
                "time": _now(), "outcome": outcome,
                # More than one if the app changed provider partway.
                "model": " + ".join(dict.fromkeys(model.answered_by[answers:])) or model.model_id(name),
                "seconds": round(time.monotonic() - started, 1), "tokens": model.tokens_used - tokens,
                **{name: model.spent[name] - spent[name] for name in TOKEN_COLUMNS},
            }
            self._save(METRICS, [row])

    def scores(self, run_id: str, report: QualityReport, source: str = "app") -> bool:
        """Saves the scores of a run. A run that is scored again, with more trials, replaces its rows."""
        if not report.trials:
            return True
        counted = {
            "verbosity": (report.verbosity.rating, report.verbosity.too_long, report.verbosity.scored),
            "specificity": (report.specificity.rating, report.specificity.specific, report.specificity.scored),
            "enough_to_act_on": (report.actionability.rating, len(report.actionability.viable), report.trials),
            "missing_facts": ("weak" if report.actionability.missing else "good", len(report.actionability.missing), ""),
            "bias_signs": (report.bias.rating, len(report.bias.signs), report.bias.scored),
        }
        return self._save(SCORES, [
            {"time": _now(), "run_id": run_id, "source": source, "trials": report.trials, "measure": name,
             "nct_id": "", "rating": rating, "value": value, "out_of": out_of}
            for name, (rating, value, out_of) in counted.items()
        ])

    def measures(self, run_id: str, trials: int, found: dict, source: str) -> bool:
        """Saves other scores of a run. Each needs a rating, a value and what it is out of."""
        return self._save(SCORES, [
            {"time": _now(), "run_id": run_id, "source": source, "trials": trials, "measure": name,
             "nct_id": "", "rating": part.rating, "value": part.value, "out_of": part.out_of}
            for name, part in found.items()
        ])

    def bias_test(self, run_id: str, test: BiasTest, source: str = "app") -> bool:
        rating = {"none_found": "good", "possible": "weak", "not_run": "no_data"}[test.result]
        return self._save(SCORES, [{
            "time": _now(), "run_id": run_id, "source": source, "trials": 1, "measure": "bias_test",
            "nct_id": test.nct_id, "rating": rating, "value": len(test.differences), "out_of": test.compared,
        }])

    def all_saved(self) -> bool:
        return not any(self._waiting.values())

    def _save(self, name: str, rows: list[dict]) -> bool:
        with self._lock:
            self._waiting[name] += rows
            for file, waiting in self._waiting.items():
                if not waiting:
                    continue
                try:
                    self._write(file, waiting)
                    self._waiting[file] = []
                except OSError as error:
                    # Logging must never cost the patient a result.
                    logging.getLogger("uvicorn.error").warning("Could not save %s: %s", self.folder / file, error.strerror)
            return self.all_saved()

    def _write(self, name: str, rows: list[dict]) -> None:
        columns = METRICS_COLUMNS if name == METRICS else SCORES_COLUMNS
        path = self.folder / name
        self.folder.mkdir(parents=True, exist_ok=True)
        old: list[dict] | None = None
        if path.exists() and path.stat().st_size:
            with path.open(newline="", encoding="utf-8-sig") as file:
                reader = csv.DictReader(file)
                if reader.fieldnames != columns:
                    old = None
                elif name == SCORES:
                    old = list(reader)
                else:
                    old = []  # Its rows stay where they are.
            if old is None:
                # Columns from another version are kept in a file of their own.
                path.rename(path.with_stem(f"{path.stem}-until-{datetime.now():%Y%m%d-%H%M%S}"))
        if name == SCORES:
            merged = {tuple(row[key] for key in SCORES_KEY): row for row in [*(old or []), *rows]}
            draft = path.with_suffix(".tmp")
            with draft.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, columns)
                writer.writeheader()
                writer.writerows(merged.values())
            os.replace(draft, path)
            return
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, columns, restval="")
            if old is None:
                writer.writeheader()
            writer.writerows(rows)
