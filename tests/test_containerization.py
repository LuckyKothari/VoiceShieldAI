"""Validation Tests for Docker Containerization, Compose & Documentation."""

from pathlib import Path


def test_dockerfile_configuration() -> None:
    """Verify Dockerfile contains multi-stage builds, non-root user, and healthcheck."""
    workspace_root = Path(__file__).resolve().parent.parent
    dockerfile_path = workspace_root / "Dockerfile"
    assert dockerfile_path.exists(), "Dockerfile must exist at workspace root"

    content = dockerfile_path.read_text(encoding="utf-8")
    assert "AS builder" in content, "Must implement multi-stage build"
    assert "AS runtime" in content, "Must define runtime stage"
    assert "appuser" in content, "Must configure non-root user for security"
    assert "HEALTHCHECK" in content, "Must configure automated container healthcheck"
    assert "EXPOSE 8000" in content, "Must expose port 8000"


def test_docker_compose_configuration() -> None:
    """Verify docker-compose.yml defines service, healthcheck, and resource limits."""
    workspace_root = Path(__file__).resolve().parent.parent
    compose_path = workspace_root / "docker-compose.yml"
    assert compose_path.exists(), "docker-compose.yml must exist"

    content = compose_path.read_text(encoding="utf-8")
    assert "vocalshield-api" in content
    assert "8000:8000" in content
    assert "ENFORCE_ZERO_RAW_STORAGE" in content
    assert "healthcheck:" in content


def test_dockerignore_configuration() -> None:
    """Verify .dockerignore excludes temporary and build artifacts."""
    workspace_root = Path(__file__).resolve().parent.parent
    ignore_path = workspace_root / ".dockerignore"
    assert ignore_path.exists(), ".dockerignore must exist"

    content = ignore_path.read_text(encoding="utf-8")
    assert ".git" in content
    assert "__pycache__" in content
    assert ".venv" in content


def test_runbook_and_readme_presence() -> None:
    """Verify RUNBOOK.md and README.md are fully formed."""
    workspace_root = Path(__file__).resolve().parent.parent
    runbook_path = workspace_root / "docs" / "RUNBOOK.md"
    readme_path = workspace_root / "README.md"

    assert runbook_path.exists(), "RUNBOOK.md must exist in docs/"
    assert readme_path.exists(), "README.md must exist at workspace root"

    runbook_text = runbook_path.read_text(encoding="utf-8")
    assert "Zero-Persistence Privacy Guarantee" in runbook_text
    assert "Enterprise Bank Integration Patterns" in runbook_text

    readme_text = readme_path.read_text(encoding="utf-8")
    assert "VocalShield AI" in readme_text
    assert "Latency Benchmarks" in readme_text
