"""Checks whether the agents' answers are right, against the answer key in backend/evaluation.

    python -m backend.scripts.accuracy_check
    python -m backend.scripts.accuracy_check --patients colon lung

It runs both agents on real Groq for each invented patient and two trials. The trials are fixed
copies, so it does not need ClinicalTrials.gov. It starts no new step after --max-tokens, and says
what it left out. Run some patients a day to stay within the free allowance.

The details are saved in accuracy-results.json, and the scores are added to metrics/scores.csv.
"""

import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

from ..agents.checker import check_trial
from ..agents.errors import BadReply, ModelUnavailable
from ..agents.intake import read_description
from ..agents.model import ModelClient
from ..evaluation.accuracy import Accuracy, compare, invented_in_answers, invented_in_profile, summarise
from ..evaluation.key import lines_for, load_key, load_patients, load_trial
from ..quality.log import MetricsLog, answer_metrics

SOURCE = "accuracy_check"
MEASURES = {
    "verdict_accuracy": "Right verdicts",
    "wrong_rule_outs": "Harmful: wrongly ruled out",
    "missed_exclusions": "Harmful: missed exclusions",
    "invented_facts": "Invented facts",
    "honest_unknowns": "Honest unknowns",
}


def show(found: Accuracy) -> None:
    if found.key_checked < found.key_lines:
        print(f"\nDRAFT  A person has checked {found.key_checked} of the {found.key_lines} answers used. Do not quote these numbers yet.")
    print()
    for name, label in MEASURES.items():
        part = getattr(found, name)
        print(f"  {label}: {part.rating}. {part.summary}")
    if found.checked_scored:
        print(f"  On checked answers only: {found.checked_right} of {found.checked_scored} right.")
    print(f"  For comparison, always answering unknown would get {found.always_unknown} of {found.verdict_accuracy.out_of} right.")
    print(f"  Trials cleared although a rule excludes the patient: {found.wrongly_cleared}")
    print(f"  Called unknown although the patient's words settle it: {found.too_cautious}. No verdict at all: {found.no_verdict}")


def main() -> int:
    patients, key = load_patients(), load_key()
    options = argparse.ArgumentParser(description="Checks the agents' answers against the answer key.")
    options.add_argument("--patients", nargs="+", choices=list(patients), default=list(patients))
    options.add_argument("--max-tokens", type=int, default=100_000, help="start no new step after this many tokens")
    options.add_argument("--save", type=Path, default=Path("accuracy-results.json"))
    chosen = options.parse_args()

    model, log = ModelClient(), MetricsLog()
    run_id = f"accuracy-{uuid4().hex[:12]}"
    results, inventions, facts, left_out, saved = [], [], 0, [], []
    problem, failed = None, 0
    for name in dict.fromkeys(chosen.patients):
        patient = patients[name]
        if problem or model.tokens_used >= chosen.max_tokens:
            left_out.append(name)
            continue
        try:
            with log.step("read_description", run_id, model, SOURCE):
                profile = read_description(patient.description, model)
        except ModelUnavailable as error:
            # One unusable reply says nothing about the other patients.
            failed, problem = failed + 1, None if isinstance(error, BadReply) else error
            left_out.append(name)
            continue
        facts += len(profile.facts)
        inventions += invented_in_profile(name, patient, profile)
        saved.append({"patient": name, "profile": profile.model_dump(mode="json"), "checks": []})
        for nct_id in patient.trials:
            if problem or model.tokens_used >= chosen.max_tokens:
                left_out.append(f"{name} {nct_id}")
                continue
            try:
                with log.step("check_trial", run_id, model, SOURCE, nct_id) as row:
                    check = check_trial(load_trial(nct_id), profile, model)
                    row |= answer_metrics(profile, check)
            except ModelUnavailable as error:
                failed, problem = failed + 1, None if isinstance(error, BadReply) else error
                left_out.append(f"{name} {nct_id}")
                continue
            result = compare(lines_for(key, name, nct_id), check)
            results.append(result)
            inventions += invented_in_answers(name, patient, check)
            saved[-1]["checks"].append(check.model_dump(mode="json"))
            print(f"{name} {nct_id}: {result.right} of {result.scored} right, app says {check.fit}")
            for miss in result.misses:
                print(f"    expected {miss.expected}, got {miss.given or 'no verdict'}: {miss.trial_words[:140]}")

    for item in inventions:
        print(f"  INVENTED ({item.patient}, {item.where}) {item.text}: {item.reason}")
    if results:
        found = summarise(results, inventions, facts)
        show(found)
        log.measures(run_id, len(results), {name: getattr(found, name) for name in MEASURES}, SOURCE)
        chosen.save.write_text(json.dumps({
            "scores": found.model_dump(mode="json"), "trials": [r.model_dump(mode="json") for r in results],
            "inventions": [i.model_dump(mode="json") for i in inventions], "answers": saved, "left_out": left_out,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved to {chosen.save}, and to the CSV files in {log.folder}")
    if not log.all_saved():
        print("WARNING  Some rows could not be added to the CSV files")
    print(f"Tokens used: {model.usage()}")
    if left_out:
        print(f"Left out: {', '.join(left_out)}")
    if problem:
        print(f"FAIL  {problem}")
    return 1 if failed or not results else 0


if __name__ == "__main__":
    sys.exit(main())
