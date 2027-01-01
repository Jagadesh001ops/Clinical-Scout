"""Compares the app's verdicts with answers that three physicians agreed on.

The answers are the TrialGPT criterion annotations: 105 pairs of a short patient case and a trial.
Each pair has an `order`. The first 25 are the first sample, one random trial for each of 25 patients.

There are two scores. The doctors often settled a rule although the case says nothing about it, mostly
by taking an unmentioned problem as absent. This app says "unknown" there on purpose. The main score
leaves those rules out, and the other score keeps them. Both were chosen before the first run.
"""

import csv
import json
import random
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from ..agents.checker import TrialCheck, Verdict
from ..trials.models import Trial
from .accuracy import verdicts_by_line

FOLDER = Path(__file__).parent / "doctor_answers"
FIRST_SAMPLE = 25

Answer = Literal["met", "not_met", "unknown", "not_applicable"]


class DoctorLine(BaseModel):
    order: int
    patient: str
    nct_id: str
    kind: Literal["must have", "must not have"]
    trial_words: str
    doctors: Answer
    tied_to_notes: bool = Field(description="The doctors marked a sentence of the case as relevant")
    trialgpt: Answer

    @property
    def assumed(self) -> bool:
        """The doctors settled the rule without pointing to anything in the case."""
        return self.doctors in ("met", "not_met") and not self.tied_to_notes


class Pair(BaseModel):
    order: int
    patient: str
    nct_id: str
    case: str
    trial: Trial
    lines: list[DoctorLine]


class Compared(BaseModel):
    order: int
    nct_id: str
    kind: str
    trial_words: str
    doctors: Verdict
    app: Verdict | None = Field(description="None when the app gave the line no verdict")
    why: str
    trialgpt: Answer
    assumed: bool


class Agreement(BaseModel):
    rating: Literal["good", "weak", "partial", "no_data"]
    value: int
    out_of: int
    low: float = Field(description="Lower end of the 95% range, from 0 to 1")
    high: float
    trialgpt: int = Field(description="Rules the TrialGPT study's own AI got right, out of the same rules")
    always_unknown: int = Field(description="Rules that always answering unknown would get right")


class DoctorsReport(BaseModel):
    pairs: int
    main: Agreement
    all_rules: Agreement
    wrongly_ruled_out: list[Compared] = Field(description="The app says not met, the doctors say met")
    missed_exclusions: list[Compared] = Field(description="The app says met, the doctors say not met")
    exclusions: int = Field(description="Rules the doctors say the patient does not meet")
    no_verdict: int


def load_pairs() -> list[Pair]:
    cases = json.loads((FOLDER / "patients.json").read_text(encoding="utf-8"))
    trials = json.loads((FOLDER / "trials.json").read_text(encoding="utf-8"))
    grouped: dict[int, list[DoctorLine]] = {}
    with (FOLDER / "answers.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            line = DoctorLine(**row)
            grouped.setdefault(line.order, []).append(line)
    return [
        Pair(
            order=order, patient=lines[0].patient, nct_id=lines[0].nct_id, case=cases[lines[0].patient],
            trial=Trial(nct_id=lines[0].nct_id, status="UNKNOWN", criteria=_criteria(lines), **trials[lines[0].nct_id]),
            lines=lines,
        )
        for order, lines in sorted(grouped.items())
    ]


def _criteria(lines: list[DoctorLine]) -> str:
    """The rules as the registry writes them, one to a line, so the app splits them as the doctors saw them."""
    parts = []
    for kind, title in (("must have", "Inclusion Criteria:"), ("must not have", "Exclusion Criteria:")):
        parts += [title, *(f"* {line.trial_words}" for line in lines if line.kind == kind)]
    return "\n".join(parts)


def compare_with_doctors(pair: Pair, check: TrialCheck | None) -> list[Compared]:
    """Without a check, no rule has a verdict from the app."""
    given = verdicts_by_line(check) if check else {}
    found = []
    for line in pair.lines:
        if line.doctors == "not_applicable":
            continue  # The app has no such verdict.
        verdict, why = given.get(line.trial_words, (None, ""))
        found.append(Compared(
            order=line.order, nct_id=line.nct_id, kind=line.kind, trial_words=line.trial_words, doctors=line.doctors,
            app=verdict, why=why, trialgpt=line.trialgpt, assumed=line.assumed,
        ))
    return found


def _range(rows: list[Compared]) -> tuple[float, float]:
    """A 95% range. It redraws whole pairs, because rules of the same patient and trial go right or wrong together."""
    groups: dict[int, list[bool]] = {}
    for row in rows:
        groups.setdefault(row.order, []).append(row.app == row.doctors)
    pairs, draw, shares = list(groups.values()), random.Random(0), []
    for _ in range(2000):
        picked = [right for group in draw.choices(pairs, k=len(pairs)) for right in group]
        shares.append(sum(picked) / len(picked))
    shares.sort()
    return round(shares[49], 3), round(shares[1949], 3)


def _agreement(rows: list[Compared], complete: bool) -> Agreement:
    right = sum(row.app == row.doctors for row in rows)
    trialgpt = sum(row.trialgpt == row.doctors for row in rows)
    low, high = _range(rows) if rows else (0.0, 0.0)
    rating = "no_data" if not rows else "partial" if not complete else "good" if right >= trialgpt else "weak"
    return Agreement(
        rating=rating, value=right, out_of=len(rows), low=low, high=high, trialgpt=trialgpt,
        always_unknown=sum(row.doctors == "unknown" for row in rows),
    )


def report(rows: list[Compared]) -> DoctorsReport:
    done = {row.order for row in rows}
    complete = set(range(1, FIRST_SAMPLE + 1)) <= done
    return DoctorsReport(
        pairs=len(done),
        main=_agreement([row for row in rows if not row.assumed], complete),
        all_rules=_agreement(rows, complete),
        wrongly_ruled_out=[row for row in rows if (row.app, row.doctors) == ("not_met", "met")],
        missed_exclusions=[row for row in rows if (row.app, row.doctors) == ("met", "not_met")],
        exclusions=sum(row.doctors == "not_met" for row in rows),
        no_verdict=sum(row.app is None for row in rows),
    )
