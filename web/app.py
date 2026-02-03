"""FastAPI application for PBERE."""
from __future__ import annotations

import sys

sys.path.insert(0, ".")

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from config.settings import get_settings
from pbere.models.applicant import ApplicantProfile
from pbere.models.recommendation import AssessmentResult
from pbere.pipeline import EligibilityPipeline
from pbere.telemetry.logger import configure_logging

settings = get_settings()
configure_logging(settings.log_level)

app = FastAPI(title="PBERE - Public Benefits Eligibility Engine")
app.mount("/static", StaticFiles(directory="web/static"), name="static")
templates = Jinja2Templates(directory="web/templates")

# Initialize pipeline (lazy - only when first request comes in)
_pipeline = None


def get_pipeline() -> EligibilityPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = EligibilityPipeline(settings)
    return _pipeline


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Render the applicant input form."""
    return templates.TemplateResponse("form.html", {"request": request})


@app.get("/architecture", response_class=HTMLResponse)
async def architecture(request: Request):
    """Render the system architecture diagram page."""
    return templates.TemplateResponse("architecture.html", {"request": request})


@app.post("/assess", response_class=HTMLResponse)
async def assess_form(
    request: Request,
    age: int = Form(...),
    household_size: int = Form(...),
    state: str = Form(...),
    monthly_income: float = Form(...),
    employment_status: str = Form(...),
    citizenship_status: str = Form(...),
    veteran_status: bool = Form(False),
    pregnant: bool = Form(False),
    breastfeeding: bool = Form(False),
    children_ages: str = Form(""),
    disabilities: str = Form(""),
    case_notes: str = Form(""),
):
    """Process form submission and render results."""
    # Parse children ages
    parsed_children = None
    if children_ages.strip():
        try:
            parsed_children = [int(a.strip()) for a in children_ages.split(",") if a.strip()]
        except ValueError:
            parsed_children = None

    # Parse disabilities
    parsed_disabilities = None
    if disabilities.strip():
        parsed_disabilities = [d.strip() for d in disabilities.split(",") if d.strip()]

    profile = ApplicantProfile(
        age=age,
        household_size=household_size,
        state=state,
        monthly_income=monthly_income,
        employment_status=employment_status,
        citizenship_status=citizenship_status,
        veteran_status=veteran_status,
        pregnant=pregnant or None,
        breastfeeding=breastfeeding or None,
        children_ages=parsed_children,
        disabilities=parsed_disabilities,
        case_notes=case_notes,
    )

    pipeline = get_pipeline()
    result = pipeline.assess(profile)

    return templates.TemplateResponse("results.html", {
        "request": request,
        "profile": profile,
        "result": result,
    })


@app.post("/api/assess")
async def assess_api(profile: ApplicantProfile) -> AssessmentResult:
    """JSON API endpoint for eligibility assessment."""
    pipeline = get_pipeline()
    return pipeline.assess(profile)


@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok", "version": "0.1.0"}
