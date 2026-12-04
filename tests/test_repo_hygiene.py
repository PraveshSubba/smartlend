"""Git hygiene: no secrets, generated data or model files in version control."""
import subprocess

import pytest

from tests.conftest import ROOT


def _tracked() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except Exception:
        pytest.skip("git not available or not a repository")
    return [p.replace("\\", "/") for p in out.splitlines()]


def test_env_file_is_not_tracked():
    assert ".env" not in _tracked()


def test_generated_data_and_models_are_not_tracked():
    bad = [p for p in _tracked() if p.startswith(("data/", "models/")) and not p.endswith(".gitkeep")]
    assert bad == []


def test_env_example_has_placeholders_only():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "POSTGRES_PASSWORD=" in text
    value = [ln.split("=", 1)[1].strip() for ln in text.splitlines() if ln.startswith("POSTGRES_PASSWORD=")][0]
    assert value.lower() in {"change_me", "changeme", "your_password_here", ""}


def test_no_large_files_tracked():
    big = [p for p in _tracked() if (ROOT / p).exists() and (ROOT / p).stat().st_size > 5_000_000]
    assert big == []