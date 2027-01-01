import pytest

from backend.agents.checker import check_trial, split_criteria
from backend.agents.profile import Conflict, Fact, FactName, Profile
from backend.tests.fake_model import model, said
from backend.tests.fake_registry import study
from backend.trials.client import parse_study

CRITERIA = """Inclusion Criteria:

* Stage IV colon cancer
* ECOG performance status 0-1
* Creatinine clearance \\>= 50 mL/min

Exclusion Criteria:

1. Known active hepatitis B infection
"""
PATIENT = Profile(
    age=58,
    facts=[
        Fact(name=FactName.stage, value="Stage 4"),
        Fact(name=FactName.ecog_status, value="1", source="inferred"),
    ],
)


def answer(line, fact, verdict, settles=None, uses=()):
    return {
        "line": line, "plain": f"Requirement {line}", "fact": fact, "uses": list(uses), "why": "Because.",
        "verdict": verdict, "settles": settles,
    }


GOOD = [
    answer(1, "stage", "met", uses=[1]),
    answer(2, "ecog_status", "met", uses=[2]),
    answer(3, "kidney_function", "unknown", "A recent creatinine result"),
    answer(4, "infections", "unknown", "A hepatitis B test result"),
]


def reply(requirements, **extra):
    return said({"requirements": requirements, "about": "This trial tests a tablet.", "questions": ["Q?", "Q?"], "records": [], **extra})


def check(requirements, criteria=CRITERIA, patient=PATIENT, again=()):
    """`again` is the answer to the second question, about any lines the first one left out."""
    client, groq, _ = model(reply(requirements), reply(list(again)))
    return check_trial(parse_study(study(eligibilityCriteria=criteria)), patient, client), groq


def by_quote(result):
    return {item.quote: item for item in result.requirements}


def test_lines_drop_headings_and_keep_their_section():
    lines = split_criteria(CRITERIA)[0]
    assert [(line.number, line.kind) for line in lines] == [
        (1, "must_have"), (2, "must_have"), (3, "must_have"), (4, "must_not_have"),
    ]
    assert lines[2].text == "Creatinine clearance >= 50 mL/min"


@pytest.mark.parametrize("line", ["* Meets inclusion criteria of the parent study", "* No exclusion"])
def test_a_criterion_that_mentions_criteria_is_not_a_heading(line):
    assert len(split_criteria(line)[0]) == 1


def test_non_inclusion_heading_means_exclusion():
    assert split_criteria("Non-inclusion criteria:\n* Pregnant")[0][0].kind == "must_not_have"


def test_quotes_and_patient_words_come_from_code():
    result, groq = check(GOOD)
    item = by_quote(result)["Stage IV colon cancer"]
    assert (item.verdict, [fact.value for fact in item.patient_facts]) == ("met", ["Stage 4"])
    assert by_quote(result)["ECOG performance status 0-1"].patient_facts[0].source == "inferred"
    assert groq.asked[0]["model"] == "openai/gpt-oss-120b"
    assert "1. Stage IV colon cancer" in groq.asked[0]["messages"][1]["content"]


def test_result_is_worked_out_from_the_verdicts():
    result, _ = check(GOOD)
    assert result.fit == "likely" and result.counts == {"met": 2, "unknown": 2, "not_met": 0}
    assert result.summary == "This trial tests a tablet. Nothing rules you out so far, but 2 requirements are still unknown."
    assert [item.verdict for item in result.requirements] == ["unknown", "unknown", "met", "met"]
    assert result.questions == ["Q?"]


def test_one_failed_requirement_means_not_a_fit():
    result, _ = check([answer(1, "stage", "not_met", uses=[1]), *GOOD[1:]])
    assert result.fit == "not_a_fit" and result.requirements[0].verdict == "not_met"


def test_an_unknown_core_fact_is_only_a_possible_fit():
    result, _ = check([answer(1, "prior_treatments", "unknown"), *GOOD[1:]])
    assert result.fit == "possible"


def test_a_verdict_with_no_fact_behind_it_becomes_unknown():
    result, _ = check([*GOOD[:3], answer(4, "infections", "met")])
    item = by_quote(result)["Known active hepatitis B infection"]
    assert item.verdict == "unknown" and item.patient_facts == []


def test_a_conflicting_fact_decides_nothing():
    unsettled = PATIENT.model_copy(update={"conflicts": [Conflict(name=FactName.stage, first="4", second="2")]})
    result, groq = check([answer(1, "stage", "met"), *GOOD[1:]], patient=unsettled)
    assert "Stage 4" not in groq.asked[0]["messages"][1]["content"]
    assert by_quote(result)["Stage IV colon cancer"].verdict == "unknown"
    assert result.fit == "possible"


def test_a_skipped_or_invented_line_never_disappears_or_appears():
    result, _ = check([*GOOD[:3], answer(99, "stage", "not_met")])
    assert len(result.requirements) == 4
    assert by_quote(result)["Known active hepatitis B infection"].verdict == "unknown"
    assert result.fit == "possible"


def test_one_line_can_hold_two_requirements():
    result, _ = check([GOOD[0], *GOOD])
    assert len(result.requirements) == 5


def test_long_criteria_are_checked_in_parts():
    criteria = "\n".join(f"* Rule {n}" for n in range(1, 31))
    client, groq, _ = model(
        *[reply([answer(n, "stage", "met", uses=[1]) for n in part]) for part in (range(1, 13), range(13, 25), range(25, 31))]
    )
    result = check_trial(parse_study(study(eligibilityCriteria=criteria)), PATIENT, client)
    assert len(groq.asked) == 3 and result.counts["met"] == 30


def test_no_criteria_is_not_a_likely_fit():
    client, groq, _ = model()
    result = check_trial(parse_study(study(eligibilityCriteria="")), PATIENT, client)
    assert result.fit == "possible" and groq.asked == []
    assert result.summary == "This trial lists no criteria to check."


def test_lines_left_out_the_first_time_are_asked_again():
    result, groq = check(GOOD[:2], again=GOOD[2:])
    assert result.fit == "likely" and len(groq.asked) == 2
    second = groq.asked[1]["messages"][1]["content"]
    assert "3. Creatinine" in second and "1. Stage IV" not in second


def test_a_batch_without_a_usable_reply_is_asked_in_two_halves():
    rejected = (400, {"error": {"code": "json_validate_failed"}})
    client, groq, _ = model(*[rejected] * 3, reply(GOOD[:2]), reply(GOOD[2:]))
    result = check_trial(parse_study(study(eligibilityCriteria=CRITERIA)), PATIENT, client)
    assert result.fit == "likely" and len(result.requirements) == 4
    half = groq.asked[3]["messages"][1]["content"]
    assert "1. Stage IV" in half and "3. Creatinine" not in half


def test_a_half_that_still_fails_is_shown_as_unread_and_not_sent_again():
    cut = said("{", finish="length")
    client, groq, _ = model(cut, cut, reply(GOOD[2:]))
    result = check_trial(parse_study(study(eligibilityCriteria=CRITERIA)), PATIENT, client)
    assert len(groq.asked) == 3
    unread = {item.quote for item in result.requirements if item.fact is None}
    assert unread == {"Stage IV colon cancer", "ECOG performance status 0-1"}


def test_lines_already_read_are_kept_when_the_second_question_gets_no_usable_reply():
    rejected = (400, {"error": {"code": "json_validate_failed"}})
    client, groq, _ = model(reply(GOOD[:2]), *[rejected] * 3)
    result = check_trial(parse_study(study(eligibilityCriteria=CRITERIA)), PATIENT, client)
    assert len(groq.asked) == 4
    assert [item.fact is None for item in result.requirements].count(True) == 2 and len(result.requirements) == 4


# The rest replays the mistakes of the first real run, on trial NCT05174169.

SCAN = Profile(
    facts=[
        Fact(name=FactName.condition, value="Colon cancer"),
        Fact(name=FactName.spread, value="Spread to the liver"),
        Fact(name=FactName.spread, value="A brain scan in the spring was clear."),
        Fact(name=FactName.other, value="Brain scan clear"),
    ]
)


def verdict_on(text, verdict, uses, fact="other", kind="Exclusion", patient=SCAN):
    result, _ = check([answer(1, fact, verdict, uses=uses)], f"{kind} Criteria:\n\n* {text}", patient)
    return result.requirements[0]


@pytest.mark.parametrize(
    "text, kind, uses",
    [
        ("History of solid organ transplantation", "Exclusion", []),
        ("History of prior invasive colon malignancy", "Exclusion", [1]),
        ("No other invasive malignancy within 5 years", "Inclusion", [1]),
    ],
)
def test_silence_is_never_proof_that_something_is_absent(text, kind, uses):
    assert verdict_on(text, "met", uses, kind=kind).verdict == "unknown"


def test_a_clear_scan_counts_for_the_patient_and_never_against():
    assert verdict_on("Active brain metastases", "met", [3], "spread").verdict == "met"
    assert verdict_on("Active brain metastases", "not_met", [3], "spread").verdict == "unknown"
    assert verdict_on("Evidence of metastatic disease", "not_met", [2], "spread").verdict == "not_met"


def test_a_value_can_be_compared_with_an_excluded_limit():
    ecog = Profile(facts=[Fact(name=FactName.ecog_status, value="1")])
    assert verdict_on("ECOG above 2", "met", [1], "ecog_status", patient=ecog).verdict == "met"


def test_an_unrelated_fact_is_not_shown_beside_an_unknown():
    assert verdict_on("Known DPD deficiency", "unknown", [4, 99]).patient_facts == []


LONG = """Inclusion Criteria:

* Adequate hepatic function defined as follows:

  * Bilirubin \\<= ULN
  * AST \\< 2.5 x ULN
* One of the following:

  * KRAS G12C mutation
  * BRAF V600E mutation
* BEN is an inherited cause of mild neutropenia.
* Creatinine Clearance (mL/min) = (140 - age) x weight (kg)
* AST \\< 2.5 x ULN

Eligibility Criteria for Cohort A Arm-2 patients on Second Randomization

* Bilirubin \\<= ULN

Exclusion Criteria:

* Pregnancy
"""


def test_only_rules_for_joining_are_checked_and_the_rest_is_listed():
    lines, left_out = split_criteria(LONG)
    assert [line.text for line in lines] == [
        "Bilirubin <= ULN",
        "AST < 2.5 x ULN",
        "One of the following: KRAS G12C mutation; BRAF V600E mutation",
        "BEN is an inherited cause of mild neutropenia.",
        "Pregnancy",
    ]
    assert lines[0].under == "Adequate hepatic function defined as follows:" and lines[2].under == ""
    assert lines[-1].kind == "must_not_have"
    assert [item.reason for item in left_out] == ["note", "repeated", "later_stage"]


def test_the_model_can_set_aside_a_note_but_not_a_rule():
    note = answer(1, "other", "not_a_rule")
    result, _ = check([note], "* BEN is an inherited cause of mild neutropenia.")
    assert result.requirements == [] and result.left_out[0].reason == "note"
    result, _ = check([note], "* Platelets must be normal")
    assert result.requirements[0].verdict == "unknown" and result.left_out == []


@pytest.mark.parametrize(
    "criteria, expected",
    [
        (
            "Exclusion Criteria:\n* Any anti-cancer therapy within 2 weeks; the following exceptions are allowed:\n  * Hormone therapy\n* Pregnancy",
            ["Any anti-cancer therapy within 2 weeks; the following exceptions are allowed: Hormone therapy", "Pregnancy"],
        ),
        (
            "Inclusion Criteria:\n* Relapsed after at least 2 earlier regimens:\n  * One with a platinum drug",
            ["Relapsed after at least 2 earlier regimens:", "One with a platinum drug"],
        ),
        ("Exclusion Criteria:\n* Heart disease, including:\n  * Angina", ["Heart disease, including:", "Angina"]),
        (
            "Inclusion Criteria:\n* Patients must have adequate organ function as defined below (within 30 days):\n  * Normal bilirubin",
            ["Normal bilirubin"],
        ),
        ("* Note that PSA must be below 15\n* Note: other criteria may apply", ["Note that PSA must be below 15"]),
        ("Inclusion Criteria:\n* Patients must meet all of the following:\n  * Adult", ["Adult"]),
    ],
)
def test_a_list_heading_that_is_itself_a_rule_is_checked(criteria, expected):
    assert [line.text for line in split_criteria(criteria)[0]] == expected


# The mistakes of the second real run, on trial NCT07595874.


def test_exceptions_and_definitions_cannot_rule_anyone_out():
    text = """* Patients with rectal cancer treated like colon cancer are also eligible
* Note: Surgery to relieve an obstruction will be allowed as long as no distant metastatic disease
* Childbearing potential defined as having had menses in the past > 1 year
* Note: Patients with stage IV disease are excluded
* NOTE: Platelet transfusions are not permitted within 14 days
* Patients with ECOG 0-1 are eligible"""
    lines, left_out = split_criteria(text)
    assert [line.number for line in lines] == [1, 2, 3] and lines[2].text == "Patients with ECOG 0-1 are eligible"
    assert [item.reason for item in left_out] == ["exception"] * 3


def test_a_wrong_fact_number_is_corrected_from_the_kind_of_fact():
    patient = Profile(facts=[Fact(name=FactName.ecog_status, value="1"), Fact(name=FactName.other, value="brain scan clear")])
    item = verdict_on("ECOG 2 or lower", "met", [2], "ecog_status", "Inclusion", patient)
    assert item.verdict == "met" and [fact.value for fact in item.patient_facts] == ["1"]
    assert verdict_on("Platelets above 75", "met", [2], "blood_counts", "Inclusion", patient).verdict == "unknown"


def test_a_cancer_type_the_patient_did_not_give_is_not_assumed():
    text = "Histologically confirmed colorectal adenocarcinoma"
    assert verdict_on(text, "met", [1], "condition", "Inclusion").verdict == "unknown"
    assert verdict_on("Confirmed colon cancer", "met", [1], "condition", "Inclusion").verdict == "met"
    gene = "Colon cancer with a mutation of the kirsten rat sarcoma (KRAS) oncogene"
    assert verdict_on(gene, "met", [1], "condition", "Inclusion").verdict == "met"
    told = Profile(facts=[Fact(name=FactName.condition, value="Colon adenocarcinoma")])
    assert verdict_on(text, "met", [1], "condition", "Inclusion", told).verdict == "met"


def test_an_unknown_always_has_an_explanation():
    result, _ = check([{**answer(1, "stage", "unknown"), "why": "unknown"}, *GOOD[1:]])
    assert by_quote(result)["Stage IV colon cancer"].why == "Your description does not cover this yet."


# The third real run, on trial NCT07143487, put answers beside the wrong lines.

GROUPS = """* STEP 1 PROBANDS: No patients with stage 0 or in-situ colorectal cancer
* STEP 1 PROBANDS: Patients with synchronous second malignancies are eligible
* FDRs: Age >= 18 years"""


def test_an_answer_goes_to_the_line_it_copied_not_the_number_it_gave():
    def said_of(line, copied):
        return {**answer(line, "stage", "unknown"), "plain": copied, "copied": copied}

    result, groq = check(
        [
            said_of(2, "No patients with stage 0 or in-situ colorectal"),
            said_of(3, "Patients with synchronus second malignancies are eligible"),
            said_of(1, "Something the trial never says anywhere at all"),
        ],
        GROUPS,
        again=[said_of(3, "Age 18 years")],
    )
    assert {item.quote.split(": ")[1][:12]: item.plain[:12] for item in result.requirements} == {
        "No patients ": "No patients ", "Patients wit": "Patients wit", "Age >= 18 ye": "Age 18 years",
    }
    assert "3. FDRs" in groq.asked[1]["messages"][1]["content"]
