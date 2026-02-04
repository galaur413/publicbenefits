"""FastAPI application for PBERE."""
from __future__ import annotations

import sys

sys.path.insert(0, ".")

from pathlib import Path

import yaml
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from config.settings import get_settings
from pbere.generation.prompts import SYSTEM_PROMPT
from pbere.models.applicant import ApplicantProfile
from pbere.models.recommendation import AssessmentResult
from pbere.pipeline import EligibilityPipeline
from pbere.telemetry.logger import configure_logging, metrics_store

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


# ---------------------------------------------------------------------------
# Monitor Dashboard
# ---------------------------------------------------------------------------

@app.get("/monitor", response_class=HTMLResponse)
async def monitor(request: Request):
    """Render the monitor dashboard."""
    stats = metrics_store.get_stats()
    return templates.TemplateResponse("monitor.html", {
        "request": request,
        "stats": stats,
    })


@app.get("/api/monitor/stats")
async def monitor_stats():
    """JSON endpoint returning current metrics for auto-refresh."""
    return metrics_store.get_stats()


# ---------------------------------------------------------------------------
# Tuning Levers
# ---------------------------------------------------------------------------

def _parse_kb_files() -> list[dict]:
    """Parse all knowledge base markdown files and extract frontmatter."""
    kb_path = Path(settings.knowledge_base_path)
    files = []
    for md_file in sorted(kb_path.rglob("*.md")):
        rel_path = md_file.relative_to(kb_path)
        frontmatter = {}
        try:
            content = md_file.read_text(encoding="utf-8")
            if content.startswith("---"):
                parts = content.split("---", 2)
                if len(parts) >= 3:
                    frontmatter = yaml.safe_load(parts[1]) or {}
        except Exception:
            pass
        files.append({
            "path": str(rel_path),
            "filename": md_file.name,
            "program": frontmatter.get("program", ""),
            "section_heading": frontmatter.get("section_heading", ""),
            "effective_date": frontmatter.get("effective_date", ""),
            "tags": frontmatter.get("tags", []),
        })
    return files


@app.get("/tuning", response_class=HTMLResponse)
async def tuning(request: Request):
    """Render the tuning levers reference page."""
    kb_files = _parse_kb_files()

    # Group KB files by program
    kb_by_program: dict[str, list[dict]] = {}
    for f in kb_files:
        prog = f["program"] or "Other"
        kb_by_program.setdefault(prog, []).append(f)

    # Rule descriptions
    rule_descriptions = [
        {"name": "check_required_fields", "description": "Validates that all required fields are present for each program."},
        {"name": "check_state_residency", "description": "Only CA is supported in v1. Non-CA applicants are disallowed."},
        {"name": "check_citizenship", "description": "Checks citizenship requirements per program (SNAP/LIHEAP require eligible status)."},
        {"name": "check_income_ceiling", "description": "Disqualifies if gross income exceeds the most generous threshold for the program."},
        {"name": "check_wic_categorical", "description": "WIC-specific: requires pregnant, postpartum, breastfeeding, or children under 5."},
    ]

    return templates.TemplateResponse("tuning.html", {
        "request": request,
        "settings": settings,
        "system_prompt": SYSTEM_PROMPT,
        "rule_descriptions": rule_descriptions,
        "kb_by_program": kb_by_program,
    })


@app.get("/tuning/kb/{filepath:path}", response_class=HTMLResponse)
async def kb_editor(request: Request, filepath: str, saved: bool = False):
    """View/edit a knowledge base markdown file."""
    kb_path = Path(settings.knowledge_base_path)
    full_path = (kb_path / filepath).resolve()

    # Security: ensure the resolved path is within the knowledge base directory
    if not str(full_path).startswith(str(kb_path.resolve())):
        return HTMLResponse("Forbidden", status_code=403)

    if not full_path.exists():
        return HTMLResponse("File not found", status_code=404)

    content = full_path.read_text(encoding="utf-8")

    # Parse frontmatter
    frontmatter = {}
    body = content
    if content.startswith("---"):
        parts = content.split("---", 2)
        if len(parts) >= 3:
            frontmatter = yaml.safe_load(parts[1]) or {}
            body = parts[2].strip()

    return templates.TemplateResponse("kb_editor.html", {
        "request": request,
        "filepath": filepath,
        "filename": full_path.name,
        "frontmatter": frontmatter,
        "content": content,
        "saved": saved,
    })


@app.post("/tuning/kb/{filepath:path}")
async def kb_save(request: Request, filepath: str):
    """Save changes to a knowledge base file."""
    kb_path = Path(settings.knowledge_base_path)
    full_path = (kb_path / filepath).resolve()

    # Security: ensure the resolved path is within the knowledge base directory
    if not str(full_path).startswith(str(kb_path.resolve())):
        return HTMLResponse("Forbidden", status_code=403)

    if not full_path.exists():
        return HTMLResponse("File not found", status_code=404)

    form_data = await request.form()
    new_content = form_data.get("content", "")
    full_path.write_text(new_content, encoding="utf-8")

    return RedirectResponse(
        url=f"/tuning/kb/{filepath}?saved=true",
        status_code=303,
    )
