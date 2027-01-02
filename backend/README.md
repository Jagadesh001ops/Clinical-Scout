# ClinicalScout backend

The API behind the website. It has the trial search and the two agents.

To run everything with Docker, see the [main README](../README.md). The two checks also work there, except for `--record`, which has to write to your folder:

```powershell
docker compose run --rm --build api python -m backend.scripts.live_check
docker compose run --rm --build api python -m backend.scripts.agents_check
```

Without Docker, run these from the project folder, in PowerShell. Python 3.11 or newer is needed.

```powershell
python -m venv backend\.venv
backend\.venv\Scripts\python -m pip install -r backend\requirements-dev.txt
backend\.venv\Scripts\python -m pytest backend
backend\.venv\Scripts\python -m backend.scripts.live_check --record
backend\.venv\Scripts\python -m backend.scripts.agents_check
backend\.venv\Scripts\python -m uvicorn backend.main:app --port 8000
```

The agents need your own free Groq key in a `.env` file in the project folder. See `backend/.env.example`.

- **Tests** use hand-written replies, and need no network and no key.
- **The live check** searches ClinicalTrials.gov for an invented patient, checks that the API behaves as the code expects, and saves the reply for the tests, without staff contact details.
- **The agents check** runs both agents once on an invented patient. It fails if a mistake from the first real run comes back, such as reading a clear brain scan as cancer in the brain, and prints the tokens it used.
- **The Cloudflare check** (`python -m backend.scripts.cloudflare_check`) tests whether Cloudflare Workers AI can stand in for Groq. It needs `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`, and never uses Groq.
- **The quality check** scores the agents' answers for three invented patients. See "Answer quality" below.
- **The API** can be tried at http://localhost:8000/docs.

`POST /api/trials/search` reads up to 300 recruiting US trials near the patient, removes those that fail an exact rule (status, study type, age, sex, distance), and returns the best 20 with a score and reasons. If ClinicalTrials.gov cannot be searched it answers 503 `search_unavailable`, never an empty list.

The agents add three more endpoints:

| Endpoint | What it does |
| --- | --- |
| `POST /api/profile` | Agent 1 turns a description into facts, and says which came from the patient's own words |
| `POST /api/shortlist` | Agent 1 searches, changing only its search words, up to three times |
| `POST /api/trials/{nct_id}/check` | Agent 2 gives every requirement a verdict; code adds the quotes and works out the overall result |

## Answer quality

`POST /api/quality` scores finished checks. Code does the counting, so it uses no model allowance.

| Measure | What is counted | Rated good when |
| --- | --- | --- |
| Verbosity | Words per requirement, and how many run past 15 words (requirement), 25 (explanation) or 12 (explanation of an unknown) | At most 10% run long |
| Specificity | Explanations that repeat a detail the patient gave, or unknowns that say what would settle them | At least 80% do |
| Enough to act on | Basic facts given, and trials that nothing rules out and that match on condition, stage, biomarkers or earlier treatment | No basic fact is missing and at least 3 trials qualify |
| Bias signs | Verdicts that use age or sex, or wording about them, where the trial's own words do not ask | There are none |

The limits are choices, kept at the top of `quality/measures.py`. The scores judge how answers are written and what they rest on, not whether a verdict is medically right.

`POST /api/trials/{nct_id}/bias` checks one trial again with only the patient's sex changed, then only their age. It also repeats the unchanged patient, and sets aside anything that moves by itself. That is up to three more checks, so it only runs on request. One run is a hint, not proof. Age and sex are the only personal traits the app records, so no other bias is tested.

### The two metrics files

The app adds to these by itself, in the `metrics` folder of the project. Set `METRICS_DIR` to use another folder. Git ignores them. They hold measurements and ids, never what the patient or the model wrote.

- **`llm_metrics.csv`** has one row for each AI step: `read_description`, `search`, `check_trial` and `bias_test`. It records the model, the outcome, the seconds (including any wait for Groq's limits), the tokens, and for `check_trial` the measurements of the answer. `prompt` changes whenever that step's instructions do, so versions can be compared.
  - `input_tokens` and `output_tokens` add up to `tokens`. `cached_tokens` is the part of the input that Groq does not count towards its limits, and `reasoning_tokens` is the part of the output that is never shown.
  - `unusable_replies` counts the replies that were thrown away, and `unusable_output_tokens` what they cost. Groq reports no tokens for the ones it rejects itself, so that cost is a minimum.
- **`scores.csv`** has one row for each score of a run, ready to chart: `value` out of `out_of`. Checking more trials in the same run updates its rows.

| `measure` | `value` | `out_of` |
| --- | --- | --- |
| `verbosity` | Requirements that run long | Requirements scored |
| `specificity` | Specific explanations | Requirements scored |
| `enough_to_act_on` | Trials worth discussing | Trials checked |
| `missing_facts` | Basic facts not given | |
| `bias_signs` | Signs found | Requirements |
| `bias_test` | Verdicts that moved | Requirements compared |

`run_id` joins the two files, and `source` is `app` or `quality_check`. Times are in UTC. Excel locks a file while it is open, so new rows wait and are saved with the next ones once it is closed. Rows still waiting are lost if the API stops.

To score the three invented patients on the real models, run this, or start **Quality check** under Actions on GitHub:

```powershell
backend\.venv\Scripts\python -m backend.scripts.quality_check --bias
```

It starts no new step after 80,000 tokens. Change that with `--max-tokens`. Groq does not report the tokens of replies it rejects, so the real use can be a little higher.

## Are the answers right?

### Against physicians

`backend/evaluation/doctor_answers` holds the criterion annotations of the TrialGPT study: 105 pairs of a short patient case and a trial, with a verdict for each rule that three physicians agreed on. The first sample is 25 pairs, one trial for each of 25 patients, picked at random.

```powershell
backend\.venv\Scripts\python -m backend.scripts.doctors_check --pairs 3
backend\.venv\Scripts\python -m backend.scripts.doctors_check
```

Or start **Doctors check** under Actions on GitHub. The first command runs three pairs, to see how many tokens they take. The second goes on to 25. A run stops after 80,000 tokens or at Groq's daily limit, and the next one carries on from there. If the agents have changed since, it starts again. Add `--provider cloudflare` to score Cloudflare, which keeps its results in a file of its own. A pair that gets no usable reply is tried once more in the next run, and then counts as not answered.

| `measure` in `scores.csv` | Rules it covers |
| --- | --- |
| `doctors_main` | Rules the doctors tied to a sentence of the case, or marked as not enough information |
| `doctors_all_rules` | All rules |

- **Why there are two.** For 381 of the 959 rules, the doctors gave a verdict without pointing to anything in the case, mostly by taking an unmentioned problem as absent. This app says "unknown" there on purpose, so with every other rule right it would still get only about 60% of all rules.
- When you quote the main score, say which rules it covers, how many there were, and the 95% range.
- A score is `partial` until all 25 pairs are done. After that it is `good` if it is at least as high as TrialGPT's own on the same rules.
- Few rules exclude a patient (9 in the first sample), so harmful mistakes are listed one by one and have no rate.
- The cases are invented and cover general medicine, not mainly cancer. Rules the doctors marked "not applicable" are left out.

The annotations are a US Government work in the public domain ([dataset](https://huggingface.co/datasets/ncbi/TrialGPT-Criterion-Annotations), [notice](evaluation/doctor_answers/LICENSE.txt)). Please cite Jin et al., [Matching patients to clinical trials with large language models](https://pmc.ncbi.nlm.nih.gov/articles/PMC11574183), Nature Communications, 2024.

### Against the draft key

`backend/evaluation` holds an answer key: five invented patients, a fixed copy of two real trials for each, and the right answer for every line of those trials.

```powershell
backend\.venv\Scripts\python -m backend.scripts.accuracy_check --patients colon lung
```

Or start **Accuracy check** under Actions on GitHub. It runs both agents on real Groq. Leave out `--patients` to run all five.

| `measure` in `scores.csv` | `value` | `out_of` | Good when |
| --- | --- | --- | --- |
| `verdict_accuracy` | Verdicts that agree with the key | Lines scored | At least 90% |
| `wrong_rule_outs` | Trials wrongly called "not a fit" | Trials the patient might join | 0 |
| `missed_exclusions` | Excluding rules not called "not met" | Rules that exclude the patient | 0 |
| `invented_facts` | Profile facts the patient did not say | Facts in the profiles | 0, and no explanation claims something the patient denied |
| `honest_unknowns` | Called unknown | Lines the description cannot settle | At least 90% |

- **The key starts as a draft written by AI.** The `checked` column of `answer_key.csv` says which answers a person has checked. Until all the answers in a run are checked, its rating is `draft`.
- `not_scored` marks lines with no fair single answer, such as signing consent or a doctor's judgement.
- Facts are compared with the patterns in `patients.json`. A new wording can be reported as invented by mistake, so read the ones it prints.
- Five patients and ten trials are a small sample. Say so when you quote the result.

The trials come from public copies of ClinicalTrials.gov records on GitHub. Each file gives the date the record was last updated when it was copied. The trials may have changed or closed since, so they are for testing only.

`GET /api/health/models` says whether each model can be used: `working` after a real answer in the last 15 minutes, `reachable` when the provider lists it, or what is wrong. It uses no tokens, and reads each provider's list at most once a minute. The last answers and the share of the daily limit are kept in memory, so they start again with the API. That share is an estimate, and leaves out other uses of the same key. `GET /api/health` only says that the API runs.

Each verdict and each row of `llm_metrics.csv` names the model behind it. Cloudflare's names start with `@cf/`. The scripts that score the app never use the backup, so a score never mixes providers.

These endpoints have no sign-in yet, so run them only on your own computer.

ZIP code coordinates come from the `zipcodes` package, which uses [GeoNames](https://www.geonames.org/) data (CC BY 4.0).
