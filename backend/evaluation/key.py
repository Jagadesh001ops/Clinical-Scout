"""The answer key: five invented patients, a fixed copy of two real trials for each, and the right answers.

The trials are copies, because registry records change and an answer is only right for the words it
was written for. Every answer in answer_key.csv says whether a person has checked it. Until then
it is a draft written by AI, and any accuracy measured against it is a draft too.
"""

import csv
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ..trials.client import parse_study
from ..trials.models import Trial

FOLDER = Path(__file__).parent
KEY_FILE = FOLDER / "answer_key.csv"

Answer = Literal["met", "not_met", "unknown", "not_scored"]


class KeyLine(BaseModel):
    patient: str
    nct_id: str
    line: int
    kind: Literal["must have", "must not have"]
    trial_words: str
    answer: Answer
    reason: str
    checked: bool


class Patient(BaseModel):
    description: str
    age: int
    sex: Literal["FEMALE", "MALE"]
    location: str
    trials: list[str]
    said: dict[str, str]  # What the description says, and a pattern that recognises it.
    denied: dict[str, str]  # Things the patient does not have, and a pattern that recognises them.


def load_patients() -> dict[str, Patient]:
    found = json.loads((FOLDER / "patients.json").read_text(encoding="utf-8"))
    return {name: Patient(**values) for name, values in found.items()}


def load_trial(nct_id: str) -> Trial:
    return parse_study(json.loads((FOLDER / "trials" / f"{nct_id}.json").read_text(encoding="utf-8")))


def load_key(path: Path = KEY_FILE) -> list[KeyLine]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return [KeyLine(**row) for row in csv.DictReader(file)]


def lines_for(key: list[KeyLine], patient: str, nct_id: str) -> list[KeyLine]:
    return [line for line in key if (line.patient, line.nct_id) == (patient, nct_id)]
