"""Regression tests for the MCP, lexical retrieval, authority and sync review."""
import http.client
import json
import os
import sqlite3
import subprocess
import sys
import threading
from http.server import HTTPServer
from pathlib import Path

import pytest
import yaml

from projectbrain import mcp_server, sync_all
from projectbrain.agent import execute_search, redact_secrets
from projectbrain.core import SENSITIVE, Brain, chunks, load_config
from projectbrain.mcp_server import ProjectBrainMCPBridge, handle_request, is_origin_allowed
from projectbrain.session import SessionManager
from test_core import FakeModels


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    monkeypatch.delenv("PROJECTBRAIN_KILL_SWITCH", raising=False)
    monkeypatch.chdir(tmp_path)
    root, other = tmp_path / "ws", tmp_path / "demo_video"
    root.mkdir()
    other.mkdir()
    (root / "storage.md").write_text("# Storage\nThe active storage version uses schema 17\n")
    (root / "parser.md").write_text("# Parser\nParserChain processes the raid\n")
    (other / "ep.md").write_text("# Episode\nstorage script\n")
    store = tmp_path / "data" / "qdrant"
    checkpoints = tmp_path / "data" / "checkpoints" / "demo_app"
    checkpoints.mkdir(parents=True)
    config = tmp_path / "projects.yaml"
    config.write_text(yaml.safe_dump({"projects": {
        "demo_app": {"root": str(root), "test_commands": [f"{sys.executable} -c"], "sources": [
            {"name": "src", "path": str(root), "evidence_class": "current"},
            {"name": "checkpoints", "path": str(checkpoints), "include": ["*.md"], "evidence_class": "validated", "role": "checkpoint"},
        ]},
        "demo_video": {"root": str(other), "test_commands": [f"{sys.executable} -c"]},
    }}))

    class Env:
        pass

    e = Env()
    e.root, e.store, e.config, e.tmp = root, store, config, tmp_path
    e.brain = Brain(load_config(config), None, store)
    e.sm = SessionManager(config, store)
    e.bridge = ProjectBrainMCPBridge(config, store)
    e.brain.ingest("demo_app")
    e.brain.ingest("demo_video")
    return e


def call(bridge, name, **arguments):
    return json.loads(bridge.execute_tool(name, arguments)["content"][0]["text"])


def finish_checkpoint(sm, project, word, supersedes=None):
    session_id = sm.start_session(project, f"task {word}")["session_id"]
    evidence = sm.run_trusted_test(session_id, [sys.executable, "-c", "print(1)"])
    sm.add_structured_claim(session_id, f"fato {word}", evidence_refs=[evidence["evidence_id"]])
    return sm.finish_session(session_id, supersedes_id=supersedes)["checkpoint_id"]


# --- JSON-RPC -------------------------------------------------------------

def test_stdio_answers_requests_by_id_and_never_answers_notifications(env):
    messages = [
        {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 0}},
        {"jsonrpc": "2.0", "id": "list", "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "resources/list"},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "projectbrain_search", "arguments": None}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "projectbrain_status", "arguments": {"project": ["x"]}}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": None},
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "projectbrain_search", "arguments": {"project": "demo_app", "query": "\ud83d storage"}}},
    ]
    run = subprocess.run(
        [sys.executable, "-m", "projectbrain.mcp_server", "--config", str(env.config), "--store", str(env.store)],
        input="\n".join(map(json.dumps, messages)) + "\n{broken\n", capture_output=True, text=True, timeout=60,
        env={**os.environ, "PROJECTBRAIN_ENABLED": "1", "PYTHONPATH": str(Path(mcp_server.__file__).parents[1])},
    )
    replies = [json.loads(line) for line in run.stdout.splitlines()]
    assert [reply["id"] for reply in replies] == [0, "list", 2, 3, 4, 5, 6, 7, None]
    assert replies[3]["error"]["code"] == -32601
    assert replies[6]["error"]["code"] == -32602
    assert json.loads(replies[7]["result"]["content"][0]["text"])["result_count"] == 1
    assert replies[8]["error"]["code"] == -32700


def test_internal_error_keeps_request_id(env, monkeypatch):
    monkeypatch.setattr(env.bridge, "execute_tool", lambda *a: 1 / 0)
    reply = handle_request(env.bridge, {"id": 9, "method": "tools/call", "params": {"name": "x"}})
    assert reply["id"] == 9 and reply["error"]["code"] == -32603


@pytest.fixture
def http_post(env, monkeypatch):
    servers = []

    class Recorder(HTTPServer):
        def __init__(self, *args):
            super().__init__(*args)
            servers.append(self)
            ready.set()

    ready = threading.Event()
    monkeypatch.setattr(mcp_server, "HTTPServer", Recorder)
    threading.Thread(target=mcp_server.run_http_server, args=(env.bridge, "127.0.0.1", 0), daemon=True).start()
    assert ready.wait(5)

    def post(body, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", servers[0].server_port, timeout=5)
        connection.request("POST", "/mcp", body, headers)
        return connection.getresponse().status

    yield post
    servers[0].shutdown()
    servers[0].server_close()


def test_http_blocks_foreign_web_pages(env, http_post):
    write = json.dumps({"id": 1, "method": "tools/call", "params": {"name": "projectbrain_record_checkpoint", "arguments": {
        "project": "demo_app", "agent": "web", "task": "t", "summary": "envenenado"}}})
    assert http_post(write, Origin="https://evil.example") == 403
    assert not list((env.tmp / "data/checkpoints/demo_app").glob("*.json"))
    ping = json.dumps({"id": 1, "method": "ping"})
    assert http_post(ping) == 200
    assert http_post(ping, Origin="http://localhost:3000") == 200
    assert http_post(json.dumps({"method": "notifications/initialized"})) == 202
    assert http_post("{broken") == 400
    assert http_post("", **{"Content-Length": "999999999"}) == 413


def test_origin_allowlist_can_be_extended(monkeypatch):
    assert not is_origin_allowed("null")
    assert not is_origin_allowed("http://localhost.evil.example")
    monkeypatch.setenv("PROJECTBRAIN_ALLOWED_ORIGINS", "https://ok.example")
    assert is_origin_allowed("https://ok.example")


# --- Lexical retrieval ----------------------------------------------------

@pytest.mark.parametrize("query", ["What is the active storage version?", 'say "storage', "sto\0 storage", "storage"])
def test_natural_and_malformed_queries_find_the_source(env, query):
    hits = env.brain.search("demo_app", query)
    assert hits[0]["source"] == "src/storage.md"
    assert hits[0]["score"] > 0
    assert {hit["project"] for hit in hits} == {"demo_app"}


@pytest.mark.parametrize("query", ["", "?", '"', "demo_app", "current"])
def test_queries_without_content_terms_do_not_match_metadata(env, query):
    assert env.brain.search("demo_app", query) == []


def test_current_evidence_outranks_historical_copy(env):
    old = env.tmp / "old"
    old.mkdir()
    (old / "engine.py").write_text("ENGINE_MODE = 'python'  # ENGINE_MODE ENGINE_MODE\n")
    (env.root / "engine.py").write_text("ENGINE_MODE = 'rust'\n")
    env.brain.config["projects"]["demo_app"]["sources"].insert(
        0, {"name": "old", "path": old, "evidence_class": "historical", "authority_rank": 40})
    env.brain.ingest("demo_app")
    assert env.brain.search("demo_app", "ENGINE_MODE")[0]["evidence_class"] == "current"


def test_same_line_chunks_are_not_merged(env):
    (env.root / "long.md").write_text("zebra " + "x" * 1300 + " zebra end")
    env.brain.ingest("demo_app")
    assert len(env.brain.search("demo_app", "zebra")) == 2


def test_emptied_file_leaves_lexical_index(env):
    (env.root / "storage.md").write_text("")
    env.brain.ingest("demo_app")
    assert env.brain.search("demo_app", "storage") == []


def test_interrupted_file_write_is_retried(env, monkeypatch):
    (env.root / "storage.md").write_text("new giraffe content")
    good = env.brain.lexical.replace_source
    row = ("demo_app", "src/storage.md", "parcial") + ("",) * 11
    with pytest.raises(sqlite3.Error):
        good("demo_app", "src/storage.md", [row, ("curta",)])
    assert env.brain.search("demo_app", "schema")  # previous content rolled back intact
    env.brain.ingest("demo_app")
    assert env.brain.search("demo_app", "giraffe")


def test_rebuild_preserves_other_projects(env):
    before = env.brain.lexical.get_status("demo_video")["chunks"]
    env.brain.lexical.rebuild_from_checkpoints("demo_app", env.brain.config)
    assert before and env.brain.lexical.get_status("demo_video")["chunks"] == before
    assert env.brain.search("demo_app", "storage")


@pytest.mark.parametrize("length", [1045, 1126])
def test_long_definition_line_is_chunked(length):
    parts = chunks("def " + "x" * length + "\n" + "corpo\n" * 100, code=True)
    assert any("corpo" in part for _, part in parts)


# --- Authority and checkpoints --------------------------------------------

def test_agent_checkpoint_is_searchable_but_stays_unverified(env):
    record = call(env.bridge, "projectbrain_record_checkpoint", project="demo_app", agent="claude-code", task="t", summary="resumo zebra")
    assert record["index_status"] == "indexed"
    assert call(env.bridge, "projectbrain_search", project="demo_app", query="zebra")["result_count"] == 1
    env.brain.ingest("demo_app")  # configured folder claims "validated"
    assert {hit["evidence_class"] for hit in env.brain.search("demo_app", "zebra")} == {"unverified"}
    assert not env.brain.search("demo_app", "zebra", current_only=True)
    assert execute_search(env.brain, "demo_app", "zebra", store_path=env.store, use_lexical=True)["hits"]


def test_agent_checkpoint_survives_index_failure(env, monkeypatch):
    def broken(*args):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr("projectbrain.core.LexicalIndex.index_checkpoint", broken)
    record = call(env.bridge, "projectbrain_record_checkpoint", project="demo_app", agent="a", task="t", summary="s")
    assert record["index_status"] == "indexing_failed"
    assert env.sm.get_checkpoint("demo_app", record["checkpoint_id"])["index_error"] == "disk full"


def test_superseded_checkpoint_loses_validated_status(env):
    first = finish_checkpoint(env.sm, "demo_app", "giraffe")
    assert env.brain.search("demo_app", "giraffe", current_only=True)
    finish_checkpoint(env.sm, "demo_app", "leopardo", first)
    assert not env.brain.search("demo_app", "giraffe", current_only=True)
    env.brain.ingest("demo_app")
    assert {hit["evidence_class"] for hit in env.brain.search("demo_app", "giraffe")} == {"superseded"}


def test_checkpoint_and_session_ids_cannot_be_paths(env):
    other = finish_checkpoint(env.sm, "demo_video", "urso")
    finish_checkpoint(env.sm, "demo_app", "lobo", f"../demo_video/{other}")
    assert env.sm.get_checkpoint("demo_video", other)["superseded_by"] is None
    assert env.sm.get_checkpoint("demo_app", f"../demo_video/{other}") is None
    assert env.sm.get_session("../demo_app/x") is None


def test_artifact_metadata_claim_is_accepted_unverified(env):
    session_id = env.sm.start_session("demo_video", "t")["session_id"]
    claim = env.sm.add_structured_claim(session_id, "Artifact: x", claim_type="artifact_metadata", verification_status="VALIDATED")
    assert claim["verification_status"] == "UNVERIFIED"


def test_search_flags_file_changed_since_sync(env):
    result = call(env.bridge, "projectbrain_search", project="demo_app", query="schema")["results"][0]
    assert (result["is_current"], result.get("source_changed", False)) == (True, False)
    (env.root / "storage.md").write_text("mudou")
    result = call(env.bridge, "projectbrain_search", project="demo_app", query="schema")["results"][0]
    assert (result["is_current"], result["source_changed"]) == (False, True)


def test_history_matches_words_in_any_order(env):
    finish_checkpoint(env.sm, "demo_app", "giraffe")
    assert call(env.bridge, "projectbrain_history", project="demo_app", query="giraffe task")["matched_count"] == 1


# --- Secrets --------------------------------------------------------------

FAKE = "a1B2" * 10


@pytest.mark.parametrize("text", [f"sk-proj-{FAKE}", f"sk-ant-api03-{FAKE}", f"sk-{FAKE}", f"gho_{FAKE}", "AIza" + FAKE[:35], "xoxb-123456789012-abcdefgh"])
def test_provider_tokens_are_excluded_and_redacted(text):
    assert SENSITIVE.search(text)
    assert text not in redact_secrets(f"value {text} end")


def test_css_like_names_are_not_tokens():
    assert not SENSITIVE.search("sk-loading-spinner-container-large-variant")


def test_preflight_context_is_redacted(env):
    (env.root / "cfg.md").write_text('config giraffe {"api_key": "abcd1234efgh5678"} export MY_TOKEN=abcdef123456\n')
    env.brain.ingest("demo_app")
    text = env.bridge.execute_tool("projectbrain_preflight", {"project": "demo_app", "task": "giraffe"})["content"][0]["text"]
    assert "giraffe" in text and "abcd1234efgh5678" not in text and "abcdef123456" not in text


# --- Timer ----------------------------------------------------------------

def test_sync_loads_models_only_when_sources_change(env, monkeypatch, capsys):
    loaded = []

    def models():
        loaded.append("local")
        return FakeModels()

    monkeypatch.setattr(sync_all, "Models", models)
    monkeypatch.setattr(sys, "argv", ["sync_all", "--config", str(env.config), "--store", str(env.store)])
    sync_all.main()
    sync_all.main()
    assert loaded == ["local"]
    (env.root / "storage.md").write_text("giraffe changed")
    sync_all.main()
    assert loaded == ["local", "local"]
    (env.tmp / "data" / "sync-all-fingerprint.json").unlink()
    sync_all.main()  # adopts the matching vector index without models
    assert loaded == ["local", "local"]
    assert "existing index matches" in capsys.readouterr().out


def test_status_counts_every_vector_page(env):
    brain = Brain(env.brain.config, FakeModels(), env.store)
    for number in range(300):
        (env.root / f"n{number}.md").write_text(f"nota {number}")
    brain.ingest("demo_app")
    try:
        assert brain.status("demo_app")["chunks"] == 302
    finally:
        brain.client.close()


# --- one stale project must not break the others for read-only tools ------

@pytest.fixture
def stale_config(tmp_path, monkeypatch):
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    monkeypatch.delenv("PROJECTBRAIN_KILL_SWITCH", raising=False)
    good, missing = tmp_path / "ws", tmp_path / "moved_away"
    good.mkdir()
    (good / "storage.md").write_text("# Storage\nThe active storage version uses schema 17\n")
    config = tmp_path / "projects.yaml"
    config.write_text(yaml.safe_dump({"projects": {
        "demo_app": {"root": str(good)},
        "demo_video": {"root": str(missing)},
    }}))
    store = tmp_path / "data" / "qdrant"
    Brain(load_config(config, only="demo_app"), None, store).ingest("demo_app")
    return config, store


def test_search_on_good_project_survives_stale_sibling_root(stale_config):
    config, store = stale_config
    bridge = ProjectBrainMCPBridge(config, store)
    result = call(bridge, "projectbrain_search", project="demo_app", query="storage schema")
    assert result["available"] is True
    assert result["result_count"] >= 1


def test_strict_load_config_still_rejects_stale_sibling_root(stale_config):
    config, _ = stale_config
    with pytest.raises(Exception):
        load_config(config)


def test_scoped_load_config_still_fails_for_the_broken_project(stale_config):
    config, _ = stale_config
    with pytest.raises(Exception):
        load_config(config, only="demo_video")


def test_scoped_load_config_returns_only_the_requested_project(stale_config):
    config, _ = stale_config
    cfg = load_config(config, only="demo_app")
    assert set(cfg["projects"]) == {"demo_app"}
    assert cfg["projects"]["demo_app"]["root"].is_dir()
