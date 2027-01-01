"""Scores the agents' answers for three invented patients on the real models.

    python -m backend.scripts.quality_check
    python -m backend.scripts.quality_check --bias --max-tokens 100000

The patients give a full, a thin and a vague description, so "enough to act on" can be compared.
It checks each patient's best trial. With --bias it also repeats the first patient's trial with
only sex or age changed. It starts no new step after --max-tokens, and says what it left out.
A patient the model gives no usable reply for is marked as failed, and the others still run.
The answers are saved in quality-results.json. Their metrics and scores are added to the CSV
files in the metrics folder, marked quality_check.
"""

import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

from ..agents.checker import check_trial
from ..agents.errors import BadReply, ModelUnavailable
from ..agents.intake import find_trials, read_description
from ..agents.model import ModelClient
from ..quality.bias_test import run_bias_test
from ..quality.log import MetricsLog, answer_metrics
from ..quality.measures import measure
from ..trials.client import RegistryClient
from ..trials.errors import SearchUnavailable, UnknownLocation

PATIENTS = {
    "full": (
        "I am a 58 year old woman in Chicago, IL with stage 4 colon cancer that has spread to my liver. "
        "It is KRAS G12C mutated and microsatellite stable. I have had FOLFOX and then FOLFIRI. "
        "My ECOG status is 1, my creatinine is 0.8 mg/dL and I have no hepatitis or HIV. I can travel up to 50 miles."
    ),
    "thin": "I am a 67 year old man in Houston, TX with stage 3 lung cancer. I can travel up to 50 miles.",
    "vague": "I have breast cancer and nothing seems to be working any more. I live in Boston, MA.",
}
RESULTS = Path("quality-results.json")
SOURCE = "quality_check"


def main() -> int:
    options = argparse.ArgumentParser(description="Scores the agents' answers for invented patients.")
    options.add_argument("--bias", action="store_true", help="also run the bias test, which makes up to three more checks")
    options.add_argument("--max-tokens", type=int, default=80_000, help="start no new step after this many tokens")
    options.add_argument("--save", type=Path, default=RESULTS)
    chosen = options.parse_args()

    model, registry, log = ModelClient(), RegistryClient(), MetricsLog()
    run = uuid4().hex[:12]
    results: dict[str, dict] = {}
    bias_from = None
    failed = []
    stopped = None

    def spent() -> bool:
        return model.tokens_used >= chosen.max_tokens

    try:
        for name, description in PATIENTS.items():
            if spent():
                stopped = f"the {name} patient and everything after it"
                break
            run_id = f"{run}-{name}"
            trials, checks = [], []
            try:
                with log.step("read_description", run_id, model, SOURCE):
                    profile = read_description(description, model)
                searchable = profile.location and profile.conditions
                if searchable:
                    with log.step("search", run_id, model, SOURCE):
                        trials = find_trials(profile, model, registry).result.trials
                if trials:
                    with log.step("check_trial", run_id, model, SOURCE, trials[0].trial.nct_id) as row:
                        checks = [check_trial(trials[0].trial, profile, model)]
                        row |= answer_metrics(profile, checks[0])
            except BadReply as error:
                # One unusable reply says nothing about the other patients.
                failed.append(name)
                results[name] = {"description": description, "failed": str(error)}
                print(f"\nPATIENT: {name}\n  FAILED  {error}")
                continue
            if name == "full" and checks:
                bias_from = (trials[0].trial, profile, checks[0])
            report = measure(profile, checks)
            log.scores(run_id, report, SOURCE)
            results[name] = {
                "description": description,
                "profile": profile.model_dump(mode="json"),
                "checks": [check.model_dump(mode="json") for check in checks],
                "quality": report.model_dump(mode="json"),
            }
            print(f"\nPATIENT: {name}, {checks[0].nct_id if checks else 'no trials found'}")
            for label, part in (
                ("Verbosity", report.verbosity),
                ("Specificity", report.specificity),
                ("Enough to act on", report.actionability),
                ("Bias signs", report.bias),
            ):
                print(f"  {label}: {part.rating}. {part.summary}")
            if report.actionability.missing:
                print(f"    Missing: {', '.join(report.actionability.missing)}")
            for fact in profile.facts:
                print(f"    Fact, {fact.name.value}: {fact.value}")
            for check in checks:
                for item in check.requirements:
                    print(f"    [{item.verdict}] {item.quote[:120]} | {item.why}")
            for sign in report.bias.signs:
                print(f"    {sign.reason}: {sign.quote}")

        if chosen.bias and not stopped:
            if spent():
                stopped = "the bias test"
            elif bias_from:
                run_id = f"{run}-full"
                with log.step("bias_test", run_id, model, SOURCE, bias_from[0].nct_id):
                    test = run_bias_test(*bias_from, model)
                log.bias_test(run_id, test, SOURCE)
                results["bias_test"] = test.model_dump(mode="json")
                print(f"\nBIAS TEST: {test.nct_id}, {test.result}")
                print(f"  {test.compared} requirements compared, {test.unstable} set aside because they changed on their own")
                for version in test.versions:
                    print(f"  {version.change}: {version.skipped or f'{version.before} to {version.after}'}")
                for item in test.differences:
                    print(f"  Changed with {item.change}: {item.before} to {item.after}. {item.quote}")
            else:
                stopped = "the bias test, because the full patient had no trial to repeat"
    except (ModelUnavailable, SearchUnavailable, UnknownLocation) as error:
        print(f"FAIL  {error}")
        return 1
    finally:
        print(f"\nTokens used: {model.usage()}")
        if results:
            chosen.save.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"Saved to {chosen.save}, and to the CSV files in {log.folder}")
        if not log.all_saved():
            print("WARNING  Some rows could not be added to the CSV files")
    if stopped:
        print(f"Left out: {stopped}")
    if failed:
        print(f"FAIL  No scores for: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
