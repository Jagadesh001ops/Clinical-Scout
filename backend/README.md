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

These endpoints have no sign-in yet, so run them only on your own computer.

ZIP code coordinates come from the `zipcodes` package, which uses [GeoNames](https://www.geonames.org/) data (CC BY 4.0).
