"""Keep the suite offline: fake models unless PROJECTBRAIN_REAL_MODELS=1."""
import os

import pytest


@pytest.fixture(autouse=True)
def offline_models(monkeypatch, tmp_path):
    # Never append test entries to the real gateway log.
    monkeypatch.setenv("PROJECTBRAIN_AGENT_LOG", str(tmp_path / "gateway.jsonl"))
    if os.environ.get("PROJECTBRAIN_REAL_MODELS") == "1":
        return
    from test_core import FakeModels
    import projectbrain.core

    monkeypatch.setattr(projectbrain.core, "Models", FakeModels)
