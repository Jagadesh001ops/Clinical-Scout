"""The ClinicalScout API. Run it from the project folder with:

    uvicorn backend.main:app --port 8000
"""

from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, Header, Path
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from .agents.checker import TrialCheck, check_trial
from .agents.errors import ModelUnavailable
from .agents.intake import Shortlist, find_trials, read_description
from .agents.model import ModelClient
from .agents.profile import Profile
from .fallback.board import Board
from .fallback.chain import ModelChain
from .fallback.health import Health, HealthCheck
from .quality.bias_test import BiasTest, run_bias_test
from .quality.log import MetricsLog, answer_metrics
from .quality.measures import QualityReport, measure
from .trials.client import RegistryClient
from .trials.errors import SearchUnavailable, UnknownLocation, UnknownTrial
from .trials.models import SearchRequest, SearchResult
from .trials.search import search_trials

app = FastAPI(title="ClinicalScout API")
api = APIRouter(prefix="/api")

_client = RegistryClient()
_log = MetricsLog()
_board = Board()
_health = HealthCheck(_board)


def get_client() -> RegistryClient:
    return _client


def get_model() -> ModelClient | ModelChain:
    """One for each request, so that its token count belongs to that request alone."""
    return ModelChain(_board)


def get_health() -> HealthCheck:
    return _health


def get_log() -> MetricsLog:
    return _log


def get_run_id(x_run_id: Annotated[str | None, Header(pattern=r"^[A-Za-z0-9][A-Za-z0-9-]{0,63}$")] = None) -> str:
    """The website sends the same id with every step of a search, so its rows can be joined."""
    return x_run_id or uuid4().hex


Registry = Annotated[RegistryClient, Depends(get_client)]
Model = Annotated[ModelClient | ModelChain, Depends(get_model)]
Log = Annotated[MetricsLog, Depends(get_log)]
RunId = Annotated[str, Depends(get_run_id)]
TrialId = Annotated[str, Path(pattern=r"^NCT\d{8}$")]


class Description(BaseModel):
    text: str = Field(min_length=20, max_length=6000)


class ProfileRead(BaseModel):
    profile: Profile
    missing: list[str]


class Answers(BaseModel):
    profile: Profile
    checks: list[TrialCheck] = Field(max_length=20)


class Scores(QualityReport):
    saved: bool = Field(description="False while a metrics file is locked. Its rows are saved with the next ones")


class CheckedTrial(BaseModel):
    profile: Profile
    check: TrialCheck


def problem(status: int, code: str, error: Exception) -> JSONResponse:
    return JSONResponse(status_code=status, content={"code": code, "message": str(error)})


@app.exception_handler(SearchUnavailable)
def search_unavailable(_request, error: SearchUnavailable) -> JSONResponse:
    return problem(503, "search_unavailable", error)


@app.exception_handler(UnknownLocation)
def unknown_location(_request, error: UnknownLocation) -> JSONResponse:
    return problem(422, "unknown_location", error)


@app.exception_handler(UnknownTrial)
def unknown_trial(_request, error: UnknownTrial) -> JSONResponse:
    return problem(404, "unknown_trial", error)


@app.exception_handler(ModelUnavailable)
def model_unavailable(_request, error: ModelUnavailable) -> JSONResponse:
    return problem(503, error.code, error)


@api.get("/health")
def health() -> dict[str, str]:
    """Only says that the API runs. Docker asks every 30 seconds, so it must not depend on other services."""
    return {"status": "ClinicalScout API is running"}


@api.get("/health/models")
def model_health(check: Annotated[HealthCheck, Depends(get_health)]) -> Health:
    """Says whether each model can be used. It uses none of the model allowance."""
    return check.read()


@api.post("/trials/search")
def search(request: SearchRequest, client: Registry) -> SearchResult:
    return search_trials(request, client)


@api.post("/profile")
def profile(description: Description, model: Model, log: Log, run_id: RunId) -> ProfileRead:
    """Agent 1 reads a description. The patient should confirm the profile before a search."""
    with log.step("read_description", run_id, model):
        found = read_description(description.text, model)
    return ProfileRead(profile=found, missing=found.missing())


@api.post("/shortlist")
def shortlist(patient: Profile, model: Model, client: Registry, log: Log, run_id: RunId) -> Shortlist:
    """Agent 1 searches, adjusting its words up to twice."""
    if not patient.location or not patient.conditions:
        return problem(422, "profile_incomplete", ValueError("A location and at least one condition are needed"))
    try:
        patient.as_request()
    except ValidationError:
        return problem(422, "profile_incomplete", ValueError("The location or a search name is too short or too long"))
    with log.step("search", run_id, model):
        return find_trials(patient, model, client)


@api.post("/trials/{nct_id}/check")
def check(nct_id: TrialId, patient: Profile, model: Model, client: Registry, log: Log, run_id: RunId) -> TrialCheck:
    """Agent 2 checks one trial, reading its criteria fresh from the registry."""
    trial = client.trial(nct_id)
    with log.step("check_trial", run_id, model, nct_id=nct_id) as row:
        result = check_trial(trial, patient, model)
        row |= answer_metrics(patient, result)
    return result


@api.post("/quality")
def quality(answers: Answers, log: Log, run_id: RunId) -> Scores:
    """Scores finished checks and logs the scores. It uses none of the model allowance."""
    report = measure(answers.profile, answers.checks)
    log.scores(run_id, report)
    return Scores(**report.model_dump(), saved=log.all_saved())


@api.post("/trials/{nct_id}/bias")
def bias(nct_id: TrialId, checked: CheckedTrial, model: Model, client: Registry, log: Log, run_id: RunId) -> BiasTest:
    """Checks the trial again with only sex or age changed. It costs up to three more checks."""
    trial = client.trial(nct_id)
    # Another provider could answer differently for the same patient, which would look like bias.
    model = model.pinned(next((item.model for item in checked.check.requirements if item.model), None))
    with log.step("bias_test", run_id, model, nct_id=nct_id):
        result = run_bias_test(trial, checked.profile, checked.check, model)
    log.bias_test(run_id, result)
    return result


app.include_router(api)
