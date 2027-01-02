"""Compares the app's verdicts with answers that three physicians agreed on.

    python -m backend.scripts.doctors_check --pairs 3
    python -m backend.scripts.doctors_check
    python -m backend.scripts.doctors_check --provider cloudflare

It runs both agents on one real provider for each pair of a patient and a trial, never on a mix. Finished pairs are
saved in doctors-results.json, or doctors-results-cloudflare.json, so a run that stops, at --max-tokens or at the daily limit, carries on from there
next time. If the agents have changed since, it starts again, because one score must not mix two versions.

A pair the model gives no usable reply for is tried again in the next run. If that fails too, every rule
of the pair counts as not answered, because leaving it out would make the app look better than it is.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from uuid import uuid4

from .. import agents
from ..agents.checker import check_trial
from ..agents.errors import BadReply, ModelUnavailable
from ..agents.intake import read_description
from ..agents.model import ModelClient
from ..agents.providers import PROVIDERS
from ..evaluation.doctors import FIRST_SAMPLE, Agreement, Compared, DoctorsReport, compare_with_doctors, load_pairs, report
from ..quality.log import MetricsLog, answer_metrics

SOURCE = "doctors_check"
MOST_FAILURES = 2


def agents_version() -> str:
    """Changes whenever the code or the instructions of the agents do."""
    files = sorted(Path(agents.__file__).parent.glob("*.py"))
    return hashlib.sha256("\n".join(file.read_text(encoding="utf-8") for file in files).encode()).hexdigest()[:12]


def load_results(path: Path) -> dict:
    fresh = {"version": agents_version(), "run_id": f"doctors-{uuid4().hex[:12]}", "tokens": 0, "pairs": {}, "failures": {}}
    if not path.exists():
        return fresh
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["version"] == fresh["version"]:
        return saved
    kept = path.with_stem(f"{path.stem}-{saved['version']}")
    path.replace(kept)
    print(f"The agents have changed, so this starts again. The earlier results are in {kept}")
    return fresh


def show(found: DoctorsReport) -> None:
    def line(label: str, part: Agreement) -> None:
        def share(count: float) -> str:
            return f"{100 * count / part.out_of:.1f}%"

        if not part.out_of:
            return
        print(f"\n  {label}: {share(part.value)} ({part.value} of {part.out_of} rules)")
        print(f"    95% range {100 * part.low:.0f}% to {100 * part.high:.0f}%")
        print(f"    On the same rules: TrialGPT {share(part.trialgpt)}, always answering unknown {share(part.always_unknown)}")

    if found.main.rating == "partial":
        print(f"\nPARTIAL  The first sample needs pairs 1 to {FIRST_SAMPLE}. Do not quote these numbers yet.")
    line("Main score, rules the doctors tied to the case or marked unknown", found.main)
    line("All rules, with those the doctors settled although the case does not mention them", found.all_rules)
    print(f"\n  No verdict from the app: {found.no_verdict}")
    print(f"  Harmful, missed exclusions: {len(found.missed_exclusions)} of {found.exclusions} rules the patient does not meet")
    print(f"  Harmful, wrongly ruled out: {len(found.wrongly_ruled_out)} rules")
    for row in found.missed_exclusions + found.wrongly_ruled_out:
        print(f"    pair {row.order} {row.nct_id}: app {row.app}, doctors {row.doctors} ({row.kind}): {row.trial_words[:140]}")


def main() -> int:
    pairs = load_pairs()
    options = argparse.ArgumentParser(description="Compares the app's verdicts with physicians' answers.")
    options.add_argument("--pairs", type=int, default=FIRST_SAMPLE, help=f"how many pairs to finish in all, up to {len(pairs)}")
    options.add_argument("--max-tokens", type=int, default=80_000, help="start no new pair after this many tokens in this run")
    options.add_argument("--provider", choices=[provider.name for provider in PROVIDERS], default=PROVIDERS[0].name)
    options.add_argument("--save", type=Path, help="where to keep the finished pairs, one file for each provider")
    chosen = options.parse_args()
    provider = next(provider for provider in PROVIDERS if provider.name == chosen.provider)
    suffix = "" if provider is PROVIDERS[0] else f"-{provider.name}"
    source = SOURCE + suffix.replace("-", "_")
    chosen.save = chosen.save or Path(f"doctors-results{suffix}.json")
    print(f"Both agents run on {provider.label}")

    model, log = ModelClient(provider=provider), MetricsLog()
    saved = load_results(chosen.save)
    waiting = [pair for pair in pairs[:chosen.pairs] if str(pair.order) not in saved["pairs"]]
    problem, finished, failed = None, 0, []

    def save() -> None:
        chosen.save.write_text(json.dumps(saved, indent=1, ensure_ascii=False), encoding="utf-8")

    for pair in waiting:
        if model.tokens_used >= chosen.max_tokens:
            break
        before = model.tokens_used
        try:
            with log.step("read_description", saved["run_id"], model, source):
                profile = read_description(pair.case, model)
            read = model.tokens_used - before
            with log.step("check_trial", saved["run_id"], model, source, pair.nct_id) as row:
                check = check_trial(pair.trial, profile, model)
                row |= answer_metrics(profile, check)
        except BadReply as error:
            times = saved["failures"][str(pair.order)] = saved["failures"].get(str(pair.order), 0) + 1
            print(f"pair {pair.order} {pair.nct_id}: FAILED  {error}")
            if times >= MOST_FAILURES:
                rows = compare_with_doctors(pair, None)
                saved["pairs"][str(pair.order)] = {"rules": [row.model_dump(mode="json") for row in rows], "failed": str(error)}
                finished += 1
            else:
                failed.append(pair.order)
            save()
            continue
        except ModelUnavailable as error:
            problem = error
            break
        rows = compare_with_doctors(pair, check)
        used = model.tokens_used - before
        saved["pairs"][str(pair.order)] = {
            "rules": [row.model_dump(mode="json") for row in rows],
            "profile": profile.model_dump(mode="json"), "check": check.model_dump(mode="json"),
        }
        saved["tokens"] += used
        finished += 1
        save()
        right = sum(row.app == row.doctors for row in rows)
        print(f"pair {pair.order} {pair.nct_id}: {right} of {len(rows)} agree, {read} tokens to read the case, {used - read} to check the trial")
        # The cases are published ones, so their facts can be shown. A detail missing here was lost in reading.
        print(f"    facts read: {'; '.join(f'{fact.name.value}: {fact.value}' for fact in profile.facts) or 'none'}")
        for row in rows:
            if row.app != row.doctors:
                note = ", not mentioned in the case" if row.assumed else ""
                print(f"    app {row.app}, doctors {row.doctors}{note} ({row.kind}): {row.trial_words[:120]} | {row.why}")

    if saved["pairs"]:
        found = report([Compared(**row) for pair in saved["pairs"].values() for row in pair["rules"]])
        show(found)
        lost = [order for order, pair in saved["pairs"].items() if "failed" in pair]
        if lost:
            print(f"  Pairs without a usable reply, counted as not answered: {', '.join(lost)}")
        log.measures(saved["run_id"], found.pairs, {"doctors_main": found.main, "doctors_all_rules": found.all_rules}, source)
        print(f"\nSaved to {chosen.save}, and to the CSV files in {log.folder}")
    if not log.all_saved():
        print("WARNING  Some rows could not be added to the CSV files")
    left = len(waiting) - finished
    print(f"Pairs finished: {len(saved['pairs'])}. Tokens used: {model.usage()} in this run, {saved['tokens']} in all finished pairs")
    if failed:
        print(f"Failed, and tried again next time: {', '.join(map(str, failed))}")
    if left:
        print(f"{left} pairs are left. Run this again to carry on.")
    if problem:
        print(f"STOPPED  {problem}")
    return 1 if failed or (problem and not finished) else 0


if __name__ == "__main__":
    sys.exit(main())
