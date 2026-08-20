"""FastAPI Router serving the VocalShield AI SecOps Web Dashboard."""

from pathlib import Path

from fastapi import APIRouter, status
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["Web Admin Dashboard"])

TEMPLATE_DIR = Path(__file__).parent / "templates"
INDEX_FILE = TEMPLATE_DIR / "index.html"


@router.get(
    "/",
    response_class=HTMLResponse,
    status_code=status.HTTP_200_OK,
    summary="SecOps Web Dashboard",
    include_in_schema=False,
)
@router.get(
    "/dashboard",
    response_class=HTMLResponse,
    status_code=status.HTTP_200_OK,
    summary="SecOps Web Dashboard",
    include_in_schema=False,
)
async def get_dashboard() -> HTMLResponse:
    """Serve the Web Admin Security Operations Center (SecOps) Dashboard HTML interface."""
    if not INDEX_FILE.exists():
        return HTMLResponse(
            content="<h1>Dashboard Template Not Found</h1>",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )

    html_content = INDEX_FILE.read_text(encoding="utf-8")
    return HTMLResponse(content=html_content, status_code=status.HTTP_200_OK)
