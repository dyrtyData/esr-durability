import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def tiny_assets(tmp_path_factory):
    d = tmp_path_factory.mktemp("assets")
    subprocess.run([sys.executable, str(ROOT / "scripts/make_tiny_fixtures.py"), str(d)], check=True,
                   capture_output=True)
    return d


@pytest.fixture
def smoke_cfg(tiny_assets, tmp_path, monkeypatch):
    from esr_durability.config import load_config

    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("JUDGE_PROVIDER", "mock")
    return load_config(ROOT / "configs/smoke.yaml", {
        "run_dir": str(tmp_path / "run"),
        "model": {"base": str(tiny_assets / "tiny-llama")},
        "sae": {"local_path": str(tiny_assets / "tiny-sae.pth")},
        "data": {"download_dir": str(tiny_assets / "downloads")},
    })
