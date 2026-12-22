"""Lexical search, CLI and MCP checks on a throwaway project."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from projectbrain.agent import redact_secrets
from projectbrain.core import Brain, LexicalIndex, load_config

SRC = str(Path(__file__).parents[1] / "src")


@pytest.fixture
def env(tmp_path):
    projects = {}
    for name in ("demo_app", "demo_lab"):
        root = tmp_path / name
        root.mkdir()
        (root / "README.md").write_text(f"# Notes\nStorage engine test notes for {name}.\n")
        projects[name] = {"root": str(root)}
    config = tmp_path / "projects.yaml"
    config.write_text(json.dumps({"projects": projects}))
    store = tmp_path / "data" / "qdrant"
    brain = Brain(load_config(config), None, store)
    for name in projects:
        brain.ingest(name)
    variables = dict(os.environ, PYTHONPATH=SRC, PROJECTBRAIN_ENABLED="1",
                     PROJECTBRAIN_AGENT_LOG=str(tmp_path / "gateway.jsonl"))
    return {"config": config, "store": store, "brain": brain, "variables": variables}


def test_project_isolation(env):
    for name in ("demo_app", "demo_lab"):
        results = env["brain"].search(name, "storage", limit=10, use_lexical=True)
        assert results and {r["project"] for r in results} == {name}


def test_bm25_deterministic(env):
    lexical = LexicalIndex(env["store"])
    first = [r["citation"] for r in lexical.search("demo_app", "storage engine", limit=5)]
    assert first and first == [r["citation"] for r in lexical.search("demo_app", "storage engine", limit=5)]


def test_empty_db(tmp_path):
    assert LexicalIndex(tmp_path / "qdrant").search("demo", "query", limit=5) == []


@pytest.mark.parametrize("text", ["API_KEY=test-secret-1234567890 data", "Bearer abcdef1234567890abcdef1234 in auth"])
def test_secret_redaction(text):
    redacted = redact_secrets(text)
    assert "test-secret-1234567890" not in redacted and "abcdef1234567890abcdef1234" not in redacted


def test_cli_search(env):
    result = subprocess.run(
        [sys.executable, "-m", "projectbrain.agent", "search", "demo_app", "storage",
         "--config", str(env["config"]), "--store", str(env["store"])],
        capture_output=True, text=True, env=env["variables"], timeout=60,
    )
    assert json.loads(result.stdout)["available"] is True


@pytest.mark.parametrize("tool,extra", [("projectbrain_search", {"query": "storage"}), ("projectbrain_preflight", {"task": "test"})])
def test_mcp_tools(env, tool, extra):
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": tool, "arguments": {"project": "demo_app", **extra}}}
    result = subprocess.run(
        [sys.executable, "-m", "projectbrain.mcp_server", "--mode", "stdio",
         "--config", str(env["config"]), "--store", str(env["store"])],
        input=json.dumps(request) + "\n", capture_output=True, text=True, env=env["variables"], timeout=60,
    )
    reply = json.loads(result.stdout.splitlines()[0])
    assert json.loads(reply["result"]["content"][0]["text"])["available"] is True
