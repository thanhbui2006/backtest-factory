import pytest


@pytest.fixture(autouse=True)
def isolated_runs_dir(tmp_path, monkeypatch):
    """Keep test backtests out of the user's data/runs history."""
    from backend.app.core import runs
    monkeypatch.setattr(runs, "RUNS_DIR", str(tmp_path / "runs"))
    from backend.app.core import templates
    monkeypatch.setattr(templates, "SAVED_PATH", str(tmp_path / "strategies.json"))
    from backend.app.core import trials
    monkeypatch.setattr(trials, "PATH", str(tmp_path / "trials.json"))
    monkeypatch.setattr(trials, "LOCKBOX_PATH", str(tmp_path / "lockbox.json"))
    # Tests read small synthetic files in tests/fixtures, never the user's gigabytes in Data/.
    import os
    from backend.app.data import loader
    fixtures = os.path.join(os.path.dirname(__file__), "fixtures")
    monkeypatch.setenv("BF_DATA_DIR", fixtures)  # worker processes import the loader fresh
    monkeypatch.setattr(loader, "DATA_DIR", fixtures)
    monkeypatch.setattr(loader, "CACHE_DIR", str(tmp_path / ".cache"))
