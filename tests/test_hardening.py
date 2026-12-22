"""Secret filter precision, tolerant config, real test evidence and supervisor verdicts."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from projectbrain.core import Brain, candidates, contains_secret, is_denied_name, load_config
from projectbrain.mcp_server import ProjectBrainMCPBridge
from projectbrain.session import SessionManager, is_path_safe_and_within_project, is_test_command
from projectbrain.supervisor import run_supervisor_review

SRC = Path(__file__).parents[1] / "src"
FAKE_AWS = "AKIA" + "A" * 16


@pytest.mark.parametrize("text,suffix", [
    ('password = os.environ["DB_PASSWORD"]', ".py"),
    ("api_key = getenv('SERVICE_API_KEY')", ".py"),
    ("secret = settings.payment_secret", ".py"),
    ("const password = process.env.DB_PASSWORD", ".js"),
    ("password: ${DB_PASSWORD}", ".yaml"),
])
def test_references_are_not_secrets(text, suffix):
    assert not contains_secret(text, suffix)


@pytest.mark.parametrize("text,suffix", [
    ('password = "correct-horse-battery"', ".py"),
    ("password = correct-horse-battery", ".md"),
    ("password: os.environ-like-literal", ".yaml"),
    ('password = os.getenv("DB", "hardcoded-fallback")', ".py"),
    ('a = os.environ["X"]\npassword = "correct-horse-battery"', ".py"),
    ('password = os.environ["X"]\nsecret = "correct-horse-battery"', ".py"),
    (f"password = load('{FAKE_AWS}')", ".py"),
    ("password: ${" + "x-literal-value", ".yaml"),
    ("-----BEGIN PRIVATE KEY-----", ".py"),
])
def test_literal_secrets_are_still_caught(text, suffix):
    assert contains_secret(text, suffix)


def test_names(tmp_path):
    for name in ("token_utils.py", "password_reset.ts"):
        assert not is_denied_name(name)
    for name in ("secrets.py", "api_keys.py", "credentials.json", "token_list.txt", ".env", "server.key", "secrets_prod.py"):
        assert is_denied_name(name)
    (tmp_path / "token_utils.py").write_text("def parse(): pass\n")
    (tmp_path / "token_real.py").write_text('password = "correct-horse-battery"\n')
    assert [p.name for p, _ in candidates(tmp_path)] == ["token_utils.py"]


def test_own_core_module_is_indexable():
    assert "core.py" in {p.name for p, _ in candidates(SRC / "projectbrain")}


def test_parent_folder_names_do_not_block_a_project(tmp_path):
    root = tmp_path / "private" / "build" / "app"
    (root / "secrets").mkdir(parents=True)
    (root / "a.py").write_text("x = 1\n")
    (root / "secrets" / "b.py").write_text("x = 1\n")
    assert is_path_safe_and_within_project(root / "a.py", root, [])[0]
    assert is_path_safe_and_within_project(root, root, [])[0]
    assert not is_path_safe_and_within_project(root / "secrets" / "b.py", root, [])[0]
    assert not is_path_safe_and_within_project(root / "secrets", root, [])[0]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    root = tmp_path / "app"
    root.mkdir()
    (root / "README.md").write_text("storage notes\n")
    config = tmp_path / "projects.yaml"
    config.write_text(json.dumps({"projects": {
        "demo_app": {"root": str(root), "integration_queries": {"known_regressions": "crash"}},
        "demo_video": {"root": str(tmp_path / "missing")},
    }}))
    return root, config, tmp_path / "data" / "qdrant"


def call(bridge, tool, **arguments):
    return json.loads(bridge.execute_tool(tool, arguments)["content"][0]["text"])


def test_missing_sibling_folder_does_not_break_healthy_project(env):
    _, config, store = env
    bridge = ProjectBrainMCPBridge(config, store)
    assert call(bridge, "projectbrain_status", project="demo_app")["available"]
    assert call(bridge, "projectbrain_history", project="demo_app", query="storage")["available"]
    listed = call(bridge, "projectbrain_list_projects")
    assert [p["name"] for p in listed["projects"]] == ["demo_app"] and "demo_video" in listed["invalid_projects"]
    assert not call(bridge, "projectbrain_status", project="demo_video")["available"]
    with pytest.raises(FileNotFoundError):
        load_config(config)


def test_unindexed_project_is_reported(env):
    _, config, store = env
    bridge = ProjectBrainMCPBridge(config, store)
    result = call(bridge, "projectbrain_search", project="demo_app", query="storage")
    assert result["indexed"] is False and "not indexed" in result["reason"]
    Brain(load_config(config, only="demo_app"), None, store).ingest("demo_app")
    assert call(bridge, "projectbrain_search", project="demo_app", query="storage")["result_count"] == 1
    assert call(bridge, "projectbrain_search", project="demo_app", query="zzzz")["indexed"] is True


@pytest.mark.parametrize("argv,expected", [
    (["pytest", "-q"], True), ([sys.executable, "-m", "pytest"], True), (["uv", "run", "pytest"], True),
    (["cargo", "test"], True), (["true"], False), (["echo", "pytest"], False),
    (["pytest", "--collect-only"], False), (["python3", "-c", "pass"], False), (["python3", "check.py"], False),
])
def test_known_test_commands(argv, expected):
    assert is_test_command(argv) is expected
    assert is_test_command(["python3", "check.py", "-v"], ["python3 check.py"])


def test_a_command_that_is_not_a_test_never_verifies(env):
    root, config, store = env
    sm = SessionManager(config, store)
    session = sm.start_session("demo_app", "claim", agent="generic")["session_id"]
    record = sm.run_trusted_test(session, ["true"])
    assert record["exit_code"] == 0 and record["machine_verified"] is False
    sm.add_structured_claim(session, "handles 1M rps", evidence_refs=[record["evidence_id"]])
    assert sm.get_session(session)["claims"][0]["verification_status"] != "VERIFIED"
    sm.record_evidence(session, inspected_file=str(root / "README.md"))
    assert sm.finish_session(session, validate=True)["checkpoint_id"] is None


@pytest.mark.parametrize("body,run,verdict", [
    ("def test_a(): assert True", True, "APPROVED"),
    ("def test_a(): assert False", True, "BLOCKED"),
    ("def test_a(:", True, "BLOCKED"),
    ("def test_a(): assert True", False, "UNVERIFIED"),
])
def test_supervisor_verdict_follows_the_tests(env, body, run, verdict):
    root, config, store = env
    healthy = json.loads(config.read_text())
    del healthy["projects"]["demo_video"]
    config.write_text(json.dumps(healthy))
    (root / "tests").mkdir()
    (root / "tests" / "test_a.py").write_text(body + "\n")
    assert run_supervisor_review("demo_app", "review", config, store, run)["verdict"] == verdict


def cli(env, module, *args, **extra):
    _, config, store = env
    variables = {**os.environ, "PYTHONPATH": str(SRC), "PROJECTBRAIN_CONFIG": str(config), "PROJECTBRAIN_STORE": str(store), **extra}
    return subprocess.run([sys.executable, "-m", module, *args], capture_output=True, text=True, env=variables, timeout=60)


def test_lexical_cli_needs_no_models_and_obeys_kill_switch(env):
    healthy = json.loads(env[1].read_text())
    del healthy["projects"]["demo_video"]
    env[1].write_text(json.dumps(healthy))
    assert cli(env, "projectbrain.cli", "ingest", "demo_app", "--lexical").returncode == 0
    found = cli(env, "projectbrain.cli", "search", "demo_app", "storage", "--lexical")
    assert json.loads(found.stdout)[0]["source"] == "README.md"
    assert cli(env, "projectbrain.cli", "search", "demo_app", "storage", "--lexical", PROJECTBRAIN_KILL_SWITCH="1").returncode == 1


def test_writeback_without_checkpoint_says_so(env):
    result = json.loads(cli(env, "projectbrain.agent", "writeback", "demo_app", "--decisions", "use sqlite").stdout)
    assert result["checkpoint_created"] is False and "No checkpoint created" in result["reason"]


def test_search_reply_is_compact_but_keeps_warnings(env):
    root, config, store = env
    Brain(load_config(config, only="demo_app"), None, store).ingest("demo_app")
    bridge = ProjectBrainMCPBridge(config, store)
    hit = call(bridge, "projectbrain_search", project="demo_app", query="storage")["results"][0]
    assert set(hit) == {"statement", "evidence_class", "citation"}
    full = call(bridge, "projectbrain_search", project="demo_app", query="storage", details=True)["results"][0]
    assert full["file_hash"] and full["authority_rank"] == 50
    (root / "README.md").write_text("storage changed\n")
    hit = call(bridge, "projectbrain_search", project="demo_app", query="storage")["results"][0]
    assert hit["source_changed"] is True and hit["is_current"] is False
