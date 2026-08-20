"""FastAPI Router serving the VocalShield Consumer Call Simulator."""

from pathlib import Path

from fastapi import APIRouter, status
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["Consumer Call Simulator"])

TEMPLATE_DIR = Path(__file__).parent / "templates"
INDEX_FILE = TEMPLATE_DIR / "simulator.html"


@router.get(
    "/simulator",
    response_class=HTMLResponse,
    status_code=status.HTTP_200_OK,
    summary="Consumer Call Verification Simulator",
    include_in_schema=False,
)
@router.get(
    "/call-screen",
    response_class=HTMLResponse,
    status_code=status.HTTP_200_OK,
    summary="Consumer Call Verification Simulator",
    include_in_schema=False,
)
async def get_simulator() -> HTMLResponse:
    """Serve the Consumer Mobile Call Screen & In-Call Deepfake Verification Simulator HTML interface."""
    if not INDEX_FILE.exists():
        return HTMLResponse(
            content="<h1>Simulator Template Not Found</h1>",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )

    html_content = INDEX_FILE.read_text(encoding="utf-8")
    return HTMLResponse(content=html_content, status_code=status.HTTP_200_OK)
