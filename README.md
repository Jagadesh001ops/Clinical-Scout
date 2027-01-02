# ClinicalScout

ClinicalScout turns a patient's own description into a short, evidence-backed list of recruiting clinical trials to discuss with their doctor.

It is a portfolio demo. Use invented patients only. It does not give medical advice.

## The problem

Seriously ill patients who look for a trial face three problems at once:

- **Too much to read.** Public registries return long lists written for researchers.
- **Dead ends.** It is hard to tell which trials are still recruiting.
- **Real life.** A trial may fit medically and still be too far away.

## How it works

1. The patient describes their situation in plain language.
2. **Agent 1** turns it into a list of facts, which the patient checks and corrects.
3. The app searches [ClinicalTrials.gov](https://clinicaltrials.gov) live. Code, not a model, removes trials that fail on status, age, sex or distance, and ranks the rest.
4. **Agent 2** reads each trial's requirements and marks every one as met, not met or unknown.
5. Code adds the trial's exact words as proof and works out the overall result from those verdicts.

6. Code scores the answers for length, specificity, whether there is enough to act on, and signs of age or sex bias. Results and scores can be saved as PDF or Markdown.

The best five trials are checked automatically. The others are checked on request, because the free model plan allows about two checks a minute.

## Tech stack

| Part | Technology |
| --- | --- |
| Website | React 19, built with Vite |
| API | FastAPI, Python 3.11 or newer |
| Models | GPT-OSS 20B and 120B on Groq's free plan, with Cloudflare Workers AI as an optional backup |
| Trial data | ClinicalTrials.gov API, version 2 |

## Run it

You need [Docker Desktop](https://docs.docker.com/desktop/) and a free [Groq key](https://console.groq.com/keys).

Copy `backend/.env.example` to a file named `.env` in this folder and add your key. Git ignores `.env`, and the key is never stored in an image.

With Docker Desktop open, run this from this folder:

```powershell
docker compose up --build --watch
```

The website is at http://localhost:3000 and the API at http://localhost:8000/docs. Saved code changes are picked up while it runs; reload the page to see them. Packages are downloaded the first time, and again only when `backend/requirements.txt`, `package.json` or `package-lock.json` changes. After changing `.env`, run the command again.

**Open the sample case** needs no key and no API.

**Backup provider.** When Groq reaches its daily limit, is down, or keeps giving unusable replies, Cloudflare Workers AI can take over. Only the request that failed moves on, so finished trials are kept. It is off until you add both Cloudflare values to `.env` and set `MODEL_BACKUP=on`. Patient descriptions then also go to Cloudflare, so use invented patients only. The first page shows whether each model can be used.

Every run adds rows to two files in the `metrics` folder: `llm_metrics.csv` and `scores.csv`. They hold measurements only, never what the patient wrote. See [backend/README.md](backend/README.md).

The API has no sign-in yet, so run it only on your own computer. Compose keeps both addresses private to it.

### Without Docker

You need Python 3.11 or newer and Node.js 22.12 or newer (22, 24 or 26). Start the API:

```powershell
python -m venv backend\.venv
backend\.venv\Scripts\python -m pip install -r backend\requirements-dev.txt
backend\.venv\Scripts\python -m uvicorn backend.main:app --port 8000
```

In a second window, start the website. It opens at http://localhost:3000.

```powershell
cd clinicalscout-frontend
npm install
npm start
```

## Check it

```powershell
docker compose run --rm --build api-tests
docker compose run --rm --build website-tests
```

Or without Docker:

```powershell
backend\.venv\Scripts\python -m pytest backend
cd clinicalscout-frontend
npm test
```

These tests use no network and no key. To try the real services, open **Actions > Live check > Run workflow** on GitHub. It reads the key from a repository secret named `GROQ_API_KEY`. The same checks can be run locally, as described in [backend/README.md](backend/README.md).

**Actions > Doctors check > Run workflow** compares the app's verdicts with answers that three physicians agreed on, with the models on Groq or on Cloudflare. **Actions > Accuracy check > Run workflow** compares the app's answers with an answer key. The key is a draft until someone has checked it, and so are its scores.

## Folders

```
backend/                  API, trial search, agents and their tests
clinicalscout-frontend/   Website and its tests
.github/workflows/        The live check
compose.yaml              Runs both parts, and their tests, with Docker
```

## Planned

A question loop that settles unknowns, second looks at close calls, saved cases with sign-in, follow-up chat on real cases, a doctor's summary, a research log, and alerts for new trials.

## Team

ClinicalScout began as a project in IBM SkillsBuild, Spring 2026, by Jagadeshwar Muthukumaran and Rishi Senthil Kumar. It no longer uses any IBM service.
