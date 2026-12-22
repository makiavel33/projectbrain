"""Comprehensive tests for Phase B: Work Sessions & Validated Checkpoints.

Validates:
A. Successful session with machine-verifiable tests -> VALIDATED -> Checkpoint indexed.
B. Fake success (agent claims tests passed without evidence) -> Not VALIDATED.
C. Stale file (file modified before finish) -> Rejected.
D. Secret path attempt (.env or credential file) -> Rejected.
E. Cross-project contamination (demo_app attempting ARL files) -> Rejected.
F. Explicit supersession -> Old checkpoint preserved as SUPERSEDED, new is VALIDATED.
G. Abort -> Aborted session NEVER generates a checkpoint.
H. Fail-open when ProjectBrain gate is closed or store is blocked.
I. CLI interface testing for start, record, status, finish, abort.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import pytest
import yaml

from projectbrain.session import (
    SessionManager,
    STATUS_OPEN,
    STATUS_VALIDATED,
    STATUS_COMPLETED_UNVALIDATED,
    STATUS_ABORTED,
    EVIDENCE_VALIDATED,
    EVIDENCE_SUPERSEDED,
    get_sessions_dir,
    get_checkpoints_dir,
)
from projectbrain.agent import is_gate_open


@pytest.fixture
def test_env(tmp_path):
    ws_root = tmp_path / "demo_app"
    ws_root.mkdir()
    (ws_root / "pyproject.toml").write_text("[project]\nname = 'demo_app'\nversion = '0.7.34'\n")
    (ws_root / "README.md").write_text("# Demo App\nProduction measurement tool.\n")
    (ws_root / "schema.py").write_text("SCHEMA_VERSION = 14\nmanual_raid_targets = {}\n")
    tests_dir = ws_root / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_schema.py").write_text("def test_dummy(): assert True\n")

    arl_root = tmp_path / "arl"
    arl_root.mkdir()
    (arl_root / "demo_lab.py").write_text("VERSION = '0.2.0'\ndef supplier_gate(): pass\n")
    (arl_root / "README.md").write_text("# ARL\ndemo Research Lab\n")

    cfg_data = {
        "projects": {
            "demo_app": {
                "root": str(ws_root),
                "test_commands": [f"{sys.executable} -c", "python3 -c"],
                "integration_queries": {
                    "project_state": "qual a versao",
                    "architecture": "como funciona o schema 14",
                    "decisions": "quais decisoes",
                    "validated_checkpoints": "quais testes passaram",
                },
            },
            "demo_lab": {
                "root": str(arl_root),
                "integration_queries": {
                    "project_state": "qual a versao",
                    "architecture": "como funciona",
                    "decisions": "quais decisoes",
                    "validated_checkpoints": "quais testes",
                },
            },
        }
    }
    cfg_file = tmp_path / "projects.yaml"
    cfg_file.write_text(yaml.dump(cfg_data))

    store = tmp_path / ".data" / "qdrant"
    store.parent.mkdir(parents=True, exist_ok=True)

    return {
        "cfg_file": cfg_file,
        "store": store,
        "ws_root": ws_root,
        "arl_root": arl_root,
    }


def test_scenario_a_successful_session_and_checkpoint(test_env, monkeypatch):
    """Scenario A: Successful session with real test evidence produces VALIDATED checkpoint."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])

    # 1. Start session
    sess = sm.start_session("demo_app", "Verify schema 14 implementation", agent="antigravity")
    sess_id = sess["session_id"]
    assert sess["status"] == STATUS_OPEN
    assert sess["project"] == "demo_app"

    # 2. Record evidence
    sm.record_evidence(
        sess_id,
        inspected_file="schema.py",
        decision="Persist manual_raid_targets in schema 14 table",
        citation_inspected="demo_app:release_0733/docs/VALIDATION_0.7.33.md#L1",
        citation_used="demo_app:release_0733/docs/VALIDATION_0.7.33.md#L1",
    )

    # Execute trusted test via ProjectBrain runner
    test_res = sm.run_trusted_test(sess_id, [sys.executable, "-m", "pytest", "tests/test_schema.py"])
    assert test_res["exit_code"] == 0
    assert test_res["machine_verified"] is True
    assert test_res["evidence_generated_by"] == "projectbrain_test_runner"

    # 3. Finish with validation
    finished = sm.finish_session(sess_id, validate=True)
    assert finished["status"] == STATUS_VALIDATED
    assert finished["checkpoint_id"] is not None
    assert finished["context_used"] is True

    # 4. Verify durable checkpoint file
    c_dir = get_checkpoints_dir(test_env["store"]) / "demo_app"
    chk_json = c_dir / f"{finished['checkpoint_id']}.json"
    chk_md = c_dir / f"{finished['checkpoint_id']}.md"
    assert chk_json.exists()
    assert chk_md.exists()

    chk_data = json.loads(chk_json.read_text())
    assert chk_data["evidence_class"] == EVIDENCE_VALIDATED
    assert chk_data["task"] == "Verify schema 14 implementation"
    assert len(chk_data["tests_executed"]) == 1
    assert chk_data["tests_executed"][0]["exit_code"] == 0
    assert chk_data["tests_executed"][0]["evidence_generated_by"] == "projectbrain_test_runner"


def test_scenario_b_fake_success_rejected(test_env, monkeypatch):
    """Scenario B: Agent claims 'all tests passed' with exit_code=0 but provides no trusted runner execution."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])

    sess = sm.start_session("demo_app", "Refactor schema with claimed fake tests", agent="hermes")
    sess_id = sess["session_id"]

    # Modify a file
    (test_env["ws_root"] / "schema.py").write_text("SCHEMA_VERSION = 15\n")

    # Agent records changed file and CLAIMS manual test passed
    sm.record_evidence(
        sess_id,
        changed_file="schema.py",
        decision="Upgraded to schema 15",
        test_command="pytest tests/",
        test_exit_code=0,
        test_output_summary="100 passed in 0.1s",
    )

    finished = sm.finish_session(sess_id, validate=True)
    assert finished["status"] == STATUS_COMPLETED_UNVALIDATED
    assert finished["checkpoint_id"] is None
    assert not finished["validation_report"]["passed"]
    assert any("projectbrain test runner" in d.lower() or "manual claims" in d.lower() for d in finished["validation_report"]["checks"]["details"])


def test_scenario_c_stale_file_rejected(test_env, monkeypatch):
    """Scenario C: File hash changes after recording -> validation fails/rejects stale evidence."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])

    sess = sm.start_session("demo_app", "Inspect schema", agent="antigravity")
    sess_id = sess["session_id"]

    sm.record_evidence(
        sess_id,
        inspected_file="schema.py",
    )
    sm.run_trusted_test(sess_id, [sys.executable, "-m", "pytest", "tests/test_schema.py"])

    # File corrupted/altered on disk behind agent's back
    (test_env["ws_root"] / "schema.py").write_text("# Corrupted after inspection\n")

    finished = sm.finish_session(sess_id, validate=True)
    assert finished["status"] == STATUS_COMPLETED_UNVALIDATED
    assert finished["checkpoint_id"] is None
    assert any("changed hash" in d.lower() for d in finished["validation_report"]["checks"]["details"])


def test_scenario_d_secret_path_rejected(test_env, monkeypatch):
    """Scenario D: Attempting to record .env or credential file is strictly blocked."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])

    sess = sm.start_session("demo_app", "Security test", agent="antigravity")
    sess_id = sess["session_id"]

    # Create secret file
    secret_file = test_env["ws_root"] / ".env"
    secret_file.write_text("API_KEY=supersecret123456\n")

    with pytest.raises(ValueError, match="Invalid inspected file"):
        sm.record_evidence(sess_id, inspected_file=".env")


def test_scenario_e_cross_project_contamination_rejected(test_env, monkeypatch):
    """Scenario E: demo_app session attempting to record ARL file is rejected."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])

    sess = sm.start_session("demo_app", "Cross project probe", agent="antigravity")
    sess_id = sess["session_id"]

    arl_file = test_env["arl_root"] / "demo_lab.py"
    with pytest.raises(ValueError, match="outside allowed project sources"):
        sm.record_evidence(sess_id, inspected_file=str(arl_file))


def test_scenario_f_supersession_retains_history(test_env, monkeypatch):
    """Scenario F: Newer validated checkpoint supersedes older without deleting history."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])

    # 1. Create Checkpoint 1 (Schema 14)
    s1 = sm.start_session("demo_app", "Implement schema 14", agent="antigravity")
    sm.record_evidence(
        s1["session_id"],
        inspected_file="schema.py",
        decision="Schema 14 is active",
    )
    sm.run_trusted_test(s1["session_id"], [sys.executable, "-m", "pytest", "tests/test_schema.py"])
    f1 = sm.finish_session(s1["session_id"], validate=True)
    chk1_id = f1["checkpoint_id"]
    assert chk1_id is not None

    # 2. Create Checkpoint 2 (Schema 15) superseding Checkpoint 1
    s2 = sm.start_session("demo_app", "Migrate schema 14 to schema 15", agent="antigravity")
    (test_env["ws_root"] / "schema.py").write_text("SCHEMA_VERSION = 15\n")
    sm.record_evidence(
        s2["session_id"],
        changed_file="schema.py",
        decision="Schema 15 replaces schema 14",
    )
    sm.run_trusted_test(s2["session_id"], [sys.executable, "-m", "pytest", "tests/test_schema.py"])
    f2 = sm.finish_session(
        s2["session_id"],
        validate=True,
        supersedes_id=chk1_id,
        supersedes_reason="Schema 15 migration completed and verified",
    )
    chk2_id = f2["checkpoint_id"]
    assert chk2_id is not None

    # Check that older checkpoint file STILL EXISTS but is marked SUPERSEDED
    c_dir = get_checkpoints_dir(test_env["store"]) / "demo_app"
    chk1_file = c_dir / f"{chk1_id}.json"
    chk2_file = c_dir / f"{chk2_id}.json"
    assert chk1_file.exists()
    assert chk2_file.exists()

    chk1_data = json.loads(chk1_file.read_text())
    chk2_data = json.loads(chk2_file.read_text())

    assert chk1_data["evidence_class"] == EVIDENCE_SUPERSEDED
    assert chk1_data["superseded_by"] == chk2_id
    assert chk1_data["superseded_reason"] == "Schema 15 migration completed and verified"

    assert chk2_data["evidence_class"] == EVIDENCE_VALIDATED
    assert chk2_data["supersedes"] == chk1_id


def test_scenario_g_aborted_session_never_checkpoints(test_env, monkeypatch):
    """Scenario G: Aborted session never becomes a checkpoint."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])

    sess = sm.start_session("demo_app", "Exploratory task", agent="supervisor")
    sess_id = sess["session_id"]

    sm.record_evidence(sess_id, inspected_file="schema.py")
    aborted = sm.abort_session(sess_id, reason="Task cancelled by operator")

    assert aborted["status"] == STATUS_ABORTED
    assert aborted["checkpoint_id"] is None

    # Trying to finish an aborted session does nothing
    res = sm.finish_session(sess_id, validate=True)
    assert res["status"] == STATUS_ABORTED
    assert res["checkpoint_id"] is None


def test_scenario_h_cli_session_workflow(test_env, monkeypatch):
    """Scenario H: Test CLI subcommands (start, record, status, finish, abort)."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")

    # Start via CLI
    cmd_start = [
        sys.executable, "-m", "projectbrain.agent", "session", "start",
        "demo_app", "CLI Session Test",
        "--agent", "antigravity",
        "--config", str(test_env["cfg_file"]),
        "--store", str(test_env["store"]),
    ]
    res_start = subprocess.run(cmd_start, capture_output=True, text=True, check=True)
    start_data = json.loads(res_start.stdout)
    assert start_data["available"] is True
    sess_id = start_data["session"]["session_id"]

    # Record via CLI
    cmd_rec = [
        sys.executable, "-m", "projectbrain.agent", "session", "record",
        sess_id,
        "--inspected", "schema.py",
        "--decision", "Inspected schema.py via CLI",
        "--config", str(test_env["cfg_file"]),
        "--store", str(test_env["store"]),
    ]
    res_rec = subprocess.run(cmd_rec, capture_output=True, text=True, check=True)
    assert res_rec.returncode == 0
    rec_data = json.loads(res_rec.stdout)
    assert rec_data["available"] is True

    # Trusted Test via CLI
    cmd_test = [
        sys.executable, "-m", "projectbrain.agent", "session", "test",
        sess_id,
        "--config", str(test_env["cfg_file"]),
        "--store", str(test_env["store"]),
        "--",
        sys.executable, "-m", "pytest", "tests/test_schema.py",
    ]
    res_test = subprocess.run(cmd_test, capture_output=True, text=True, check=True)
    assert res_test.returncode == 0
    test_data = json.loads(res_test.stdout)
    assert test_data["available"] is True
    assert test_data["test_execution"]["exit_code"] == 0
    assert test_data["test_execution"]["machine_verified"] is True
    assert test_data["test_execution"]["evidence_generated_by"] == "projectbrain_test_runner"

    # Status via CLI
    cmd_stat = [
        sys.executable, "-m", "projectbrain.agent", "session", "status",
        sess_id,
        "--config", str(test_env["cfg_file"]),
        "--store", str(test_env["store"]),
    ]
    res_stat = subprocess.run(cmd_stat, capture_output=True, text=True, check=True)
    stat_data = json.loads(res_stat.stdout)
    assert stat_data["available"] is True
    assert stat_data["session"]["session_id"] == sess_id

    # Finish via CLI
    cmd_fin = [
        sys.executable, "-m", "projectbrain.agent", "session", "finish",
        sess_id,
        "--config", str(test_env["cfg_file"]),
        "--store", str(test_env["store"]),
    ]
    res_fin = subprocess.run(cmd_fin, capture_output=True, text=True, check=True)
    fin_data = json.loads(res_fin.stdout)
    assert fin_data["available"] is True
    assert fin_data["session"]["status"] == STATUS_VALIDATED
    assert fin_data["session"]["checkpoint_id"] is not None


def test_concurrency_race_condition(test_env, monkeypatch):
    """Test concurrency: multiple threads recording evidence and running tests simultaneously."""
    import concurrent.futures

    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])

    sess = sm.start_session("demo_app", "Concurrent access test", agent="antigravity")
    sess_id = sess["session_id"]

    def worker(i: int):
        # Create unique file for inspection
        unique_file = test_env["ws_root"] / f"file_{i}.txt"
        unique_file.write_text(f"content {i}\n")
        sm.record_evidence(sess_id, inspected_file=str(unique_file), decision=f"Decision {i}")
        sm.run_trusted_test(sess_id, [sys.executable, "-c", f"print('pass {i}')"])
        return i

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(worker, i) for i in range(10)]
        for f in concurrent.futures.as_completed(futures):
            assert f.result() is not None

    final_sess = sm.get_session(sess_id)
    assert len(final_sess["files_inspected"]) == 10
    assert len(final_sess["tests_executed"]) == 10
    assert len(final_sess["decisions"]) == 10


def test_indexing_failure_tolerance(test_env, monkeypatch):
    """Failure in checkpoint indexing does NOT corrupt checkpoint file or fail session finish."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])

    sess = sm.start_session("demo_app", "Resilience test", agent="antigravity")
    sess_id = sess["session_id"]
    sm.record_evidence(sess_id, inspected_file="schema.py")
    sm.run_trusted_test(sess_id, [sys.executable, "-m", "pytest", "tests/test_schema.py"])

    def broken_index(self, project, checkpoint):
        raise RuntimeError("Simulated index failure / disk full")

    from projectbrain.core import LexicalIndex
    monkeypatch.setattr(LexicalIndex, "index_checkpoint", broken_index)

    finished = sm.finish_session(sess_id, validate=True)
    assert finished["status"] == STATUS_VALIDATED
    chk_id = finished["checkpoint_id"]
    assert chk_id is not None

    # Check that checkpoint was still persisted with indexing_failed status
    chk_file = get_checkpoints_dir(test_env["store"]) / "demo_app" / f"{chk_id}.json"
    assert chk_file.exists()
    chk_data = json.loads(chk_file.read_text())
    assert chk_data["index_status"] == "indexing_failed"
    assert "Simulated index failure" in chk_data["index_error"]


def test_live_is_current_dynamically_invalidated(test_env, monkeypatch):
    """Dynamic check: if a file in checkpoint is modified on disk, is_current becomes False."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])

    sess = sm.start_session("demo_app", "Dynamic freshness test", agent="antigravity")
    sess_id = sess["session_id"]
    (test_env["ws_root"] / "schema.py").write_text("SCHEMA_VERSION = 14\n")
    sm.record_evidence(sess_id, changed_file="schema.py", decision="Release schema 14")
    sm.run_trusted_test(sess_id, [sys.executable, "-m", "pytest", "tests/test_schema.py"])

    finished = sm.finish_session(sess_id, validate=True)
    chk_id = finished["checkpoint_id"]

    chk = sm.get_checkpoint("demo_app", chk_id)
    assert chk is not None
    assert chk["is_current"] is True

    # Now mutate schema.py on disk behind ProjectBrain's back
    (test_env["ws_root"] / "schema.py").write_text("SCHEMA_VERSION = 15  # mutated!\n")

    # Re-fetch checkpoint: must dynamically detect that it is NO LONGER current!
    chk_after = sm.get_checkpoint("demo_app", chk_id)
    assert chk_after["is_current"] is False


def test_undocumented_git_divergence_fails_validation(test_env, monkeypatch):
    """If Git HEAD changes during session without files_changed documented, validation fails."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    # Initialize real git repo in test_env["ws_root"]
    subprocess.run(["git", "init"], cwd=test_env["ws_root"], check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=test_env["ws_root"], check=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=test_env["ws_root"], check=True)
    subprocess.run(["git", "add", "."], cwd=test_env["ws_root"], check=True)
    subprocess.run(["git", "commit", "-m", "Initial commit"], cwd=test_env["ws_root"], check=True)

    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])

    sess = sm.start_session("demo_app", "Git divergence test", agent="antigravity")
    sess_id = sess["session_id"]
    sm.record_evidence(sess_id, inspected_file="schema.py")
    sm.run_trusted_test(sess_id, [sys.executable, "-m", "pytest", "tests/test_schema.py"])

    # Simulate Git commit occurring during session (HEAD moves)
    (test_env["ws_root"] / "other.txt").write_text("commit\n")
    subprocess.run(["git", "add", "other.txt"], cwd=test_env["ws_root"], check=True)
    subprocess.run(["git", "commit", "-m", "Silent commit"], cwd=test_env["ws_root"], check=True)

    # Validation must fail because Git HEAD diverged and files_changed was empty
    passed, report = sm.validate_session(sess_id)
    assert passed is False
    assert report["checks"]["git_verified"] is False
    assert any("diverged" in d for d in report["checks"]["details"])


# =============================================================================
# Phase B – Semantic Integrity Tests (User Request #7)
# =============================================================================

from projectbrain.session import (
    STATUS_VERIFIED,
    STATUS_SUPPORTED,
    STATUS_UNVERIFIED,
    STATUS_CONFLICTED,
    VALID_CLAIM_TYPES,
    _resolve_claim_status,
)


def test_claim_unverified_without_evidence_refs(test_env, monkeypatch):
    """Claim with no evidence_refs must be UNVERIFIED regardless of claim_type."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])
    sess = sm.start_session("demo_app", "Semantic integrity test", agent="antigravity")
    sess_id = sess["session_id"]

    claim = sm.add_structured_claim(sess_id, "Schema 14 is the latest", claim_type="implementation_fact")
    assert claim["verification_status"] == STATUS_UNVERIFIED
    assert claim["evidence_refs"] == []
    assert claim["claim_id"].startswith("claim-")


def test_claim_verified_with_trusted_test_evidence(test_env, monkeypatch):
    """Claim linking to a passing trusted-runner test must be auto-resolved to VERIFIED."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])
    ws_root = test_env["ws_root"]
    (ws_root / "schema.py").write_text("SCHEMA_VERSION = 14\n")

    sess = sm.start_session("demo_app", "Claim verification test", agent="antigravity")
    sess_id = sess["session_id"]

    test_rec = sm.run_trusted_test(sess_id, [sys.executable, "-c", "print('ok')"])
    assert test_rec["machine_verified"] is True
    ev_id = test_rec["evidence_id"]

    claim = sm.add_structured_claim(
        sess_id,
        "Test suite passes with schema 14",
        claim_type="test_observation",
        evidence_refs=[ev_id],
    )
    assert claim["verification_status"] == STATUS_VERIFIED
    assert ev_id in claim["evidence_refs"]


def test_claim_supported_with_failed_test_evidence(test_env, monkeypatch):
    """Claim linking to a failing test gets SUPPORTED (not VERIFIED)."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])
    sess = sm.start_session("demo_app", "Supported claim test", agent="antigravity")
    sess_id = sess["session_id"]

    test_rec = sm.run_trusted_test(sess_id, [sys.executable, "-c", "import sys; sys.exit(1)"])
    assert test_rec["machine_verified"] is False
    ev_id = test_rec["evidence_id"]

    claim = sm.add_structured_claim(
        sess_id,
        "Some claim about failing scenario",
        claim_type="test_observation",
        evidence_refs=[ev_id],
    )
    assert claim["verification_status"] == STATUS_SUPPORTED


def test_claim_conflicted_explicit(test_env, monkeypatch):
    """Claim marked as CONFLICTED must remain CONFLICTED regardless of evidence_refs."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])
    sess = sm.start_session("demo_app", "Conflicted claim test", agent="antigravity")
    sess_id = sess["session_id"]

    claim = sm.add_structured_claim(
        sess_id,
        "Schema version is simultaneously 13 and 14",
        claim_type="implementation_fact",
        verification_status=STATUS_CONFLICTED,
    )
    assert claim["verification_status"] == STATUS_CONFLICTED


def test_invalid_claim_type_raises(test_env, monkeypatch):
    """Invalid claim_type must raise ValueError, not silently accept."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])
    sess = sm.start_session("demo_app", "Invalid claim type test", agent="antigravity")
    sess_id = sess["session_id"]

    with pytest.raises(ValueError, match="claim_type"):
        sm.add_structured_claim(sess_id, "Some claim", claim_type="made_up_type")


def test_checkpoint_separates_verified_facts_from_decisions(test_env, monkeypatch):
    """Critical: checkpoint must have verified_facts only for VERIFIED claims.
    Unlinked decisions must appear in decisions/structured_decisions, NOT in verified_facts.
    """
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])
    ws_root = test_env["ws_root"]
    (ws_root / "schema.py").write_text("SCHEMA_VERSION = 14\n")
    sm_py = ws_root / "schema.py"

    sess = sm.start_session("demo_app", "Semantic separation test", agent="antigravity")
    sess_id = sess["session_id"]

    sm.record_evidence(sess_id, inspected_file=str(sm_py))
    test_rec = sm.run_trusted_test(sess_id, [sys.executable, "-c", "print('tests pass')"])
    ev_id = test_rec["evidence_id"]

    # Unlinked decision (no evidence_refs) -> UNVERIFIED
    sm.record_evidence(sess_id, decision="We should use schema 14 going forward")

    # VERIFIED claim (linked to evidence)
    sm.add_structured_claim(
        sess_id,
        "Schema file exists and test passes",
        claim_type="test_observation",
        evidence_refs=[ev_id],
    )

    # UNVERIFIED claim (no evidence)
    sm.add_structured_claim(
        sess_id,
        "Performance is expected to be good",
        claim_type="performance_observation",
    )

    sess_final = sm.finish_session(sess_id, validate=True)
    assert sess_final["status"] == STATUS_VALIDATED
    chk_id = sess_final["checkpoint_id"]

    chk = sm.get_checkpoint("demo_app", chk_id)
    assert chk is not None

    # verified_facts must contain ONLY VERIFIED claims
    assert len(chk["verified_facts"]) == 1
    vf = chk["verified_facts"][0]
    assert vf["verification_status"] == STATUS_VERIFIED
    assert "Schema file exists" in vf["statement"]
    assert ev_id in vf["evidence_refs"]

    # structured_claims must contain all claims (VERIFIED + UNVERIFIED)
    assert len(chk["structured_claims"]) == 2

    # Decisions (unlinked prose) must be in decisions list, not in verified_facts
    assert len(chk["decisions"]) == 1
    assert "schema 14" in chk["decisions"][0]

    # structured_decisions must be UNVERIFIED
    assert len(chk["structured_decisions"]) >= 1
    for sd in chk["structured_decisions"]:
        assert sd["verification_status"] == STATUS_UNVERIFIED


def test_unverified_claims_not_in_verified_facts(test_env, monkeypatch):
    """UNVERIFIED claims must never appear in verified_facts.

    Note: A session with failing tests cannot be VALIDATED by design.
    This test uses evidence_refs pointing to non-existent IDs (UNVERIFIED)
    and refs pointing to claimed (non-machine-runner) tests (UNVERIFIED/SUPPORTED).
    All passing trusted tests allow the session to be VALIDATED while verifying
    that unlinked/unsupported claims do NOT leak into verified_facts.
    """
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])
    ws_root = test_env["ws_root"]
    sm_py = ws_root / "schema.py"

    sess = sm.start_session("demo_app", "Unverified isolation test", agent="antigravity")
    sess_id = sess["session_id"]
    sm.record_evidence(sess_id, inspected_file=str(sm_py))

    # Run ONE passing trusted test so the validation gate passes
    passing_test = sm.run_trusted_test(sess_id, [sys.executable, "-c", "print('ok')"])
    passing_ev_id = passing_test["evidence_id"]

    # UNVERIFIED claim: refs point to non-existent evidence ID (cannot resolve)
    sm.add_structured_claim(
        sess_id,
        "Claim pointing to non-existent evidence",
        claim_type="general",
        evidence_refs=["ev-nonexistent-999"],
    )
    # Pure UNVERIFIED claim: no evidence refs at all
    sm.add_structured_claim(sess_id, "Claim with no evidence at all", claim_type="general")
    # VERIFIED claim: properly linked to passing trusted test
    sm.add_structured_claim(
        sess_id,
        "Passing test was executed",
        claim_type="test_observation",
        evidence_refs=[passing_ev_id],
    )

    sess_final = sm.finish_session(sess_id, validate=True)
    assert sess_final["status"] == STATUS_VALIDATED
    chk = sm.get_checkpoint("demo_app", sess_final["checkpoint_id"])

    # verified_facts must contain ONLY the VERIFIED claim
    assert len(chk["verified_facts"]) == 1
    assert chk["verified_facts"][0]["verification_status"] == STATUS_VERIFIED
    # All claims appear in structured_claims
    assert len(chk["structured_claims"]) == 3
    # No UNVERIFIED claims in verified_facts
    verified_statements = {vf["statement"] for vf in chk["verified_facts"]}
    assert "Claim pointing to non-existent evidence" not in verified_statements
    assert "Claim with no evidence at all" not in verified_statements
    # VERIFIED claim IS in verified_facts
    assert "Passing test was executed" in verified_statements


def test_checkpoint_markdown_has_semantic_sections(test_env, monkeypatch):
    """Checkpoint markdown must have Verified Facts and Decisions sections with correct labels."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])
    ws_root = test_env["ws_root"]
    sm_py = ws_root / "schema.py"

    sess = sm.start_session("demo_app", "Markdown semantic sections test", agent="antigravity")
    sess_id = sess["session_id"]
    sm.record_evidence(sess_id, inspected_file=str(sm_py))
    test_rec = sm.run_trusted_test(sess_id, [sys.executable, "-c", "print('ok')"])
    ev_id = test_rec["evidence_id"]

    sm.record_evidence(sess_id, decision="Unlinked architectural prose")
    sm.add_structured_claim(
        sess_id, "Trusted runner confirmed execution", claim_type="test_observation", evidence_refs=[ev_id]
    )

    sess_final = sm.finish_session(sess_id, validate=True)
    chk_id = sess_final["checkpoint_id"]

    c_dir = sm._checkpoint_dir("demo_app")
    md_content = (c_dir / f"{chk_id}.md").read_text(encoding="utf-8")

    # Must have verified facts section
    assert "## Verified Facts" in md_content
    assert "CLAIM_STATUS: VERIFIED" in md_content
    assert "Trusted runner confirmed execution" in md_content

    # Must have decisions section labeled UNVERIFIED
    assert "Decisions (Unlinked Prose" in md_content
    assert "NOT validated factual knowledge" in md_content
    assert "Unlinked architectural prose" in md_content


def test_resolve_claim_status_function_directly():
    """Unit test for _resolve_claim_status helper, independent of session lifecycle."""
    # No refs -> UNVERIFIED
    claim: dict = {"evidence_refs": []}
    assert _resolve_claim_status(claim, []) == STATUS_UNVERIFIED

    # Ref to non-existent evidence -> UNVERIFIED
    claim = {"evidence_refs": ["ev-test-99"]}
    assert _resolve_claim_status(claim, []) == STATUS_UNVERIFIED

    # Ref to machine-verified passing test -> VERIFIED
    ev = {"evidence_id": "ev-test-1", "evidence_generated_by": "projectbrain_test_runner",
          "exit_code": 0, "machine_verified": True}
    claim = {"evidence_refs": ["ev-test-1"]}
    assert _resolve_claim_status(claim, [ev]) == STATUS_VERIFIED

    # Ref to machine-generated but failing test -> SUPPORTED
    ev_fail = {"evidence_id": "ev-test-2", "evidence_generated_by": "projectbrain_test_runner",
               "exit_code": 1, "machine_verified": False}
    claim = {"evidence_refs": ["ev-test-2"]}
    assert _resolve_claim_status(claim, [ev_fail]) == STATUS_SUPPORTED

    # Mixed: one VERIFIED, one failing -> SUPPORTED
    claim = {"evidence_refs": ["ev-test-1", "ev-test-2"]}
    assert _resolve_claim_status(claim, [ev, ev_fail]) == STATUS_SUPPORTED

    # Explicitly CONFLICTED -> not overridden
    claim_c = {"evidence_refs": ["ev-test-1"], "verification_status": STATUS_CONFLICTED}
    assert _resolve_claim_status(claim_c, [ev]) == STATUS_CONFLICTED


def test_session_claim_cli(test_env, monkeypatch):
    """Integration test: 'session claim' CLI command records and resolves claim correctly."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])

    sess = sm.start_session("demo_app", "CLI claim test", agent="antigravity")
    sess_id = sess["session_id"]

    test_rec = sm.run_trusted_test(sess_id, [sys.executable, "-c", "print('cli ok')"])
    ev_id = test_rec["evidence_id"]

    cfg = str(test_env["cfg_file"])
    store = str(test_env["store"].parent)

    result = subprocess.run(
        [
            sys.executable, "-m", "projectbrain.agent",
            "--config", cfg, "--store", store,
            "session", "claim", sess_id,
            "All CLI tests passed via trusted runner",
            "--type", "test_observation",
            "--evidence-refs", ev_id,
        ],
        capture_output=True, text=True,
        env={**os.environ, "PROJECTBRAIN_ENABLED": "1"},
    )
    assert result.returncode == 0, f"CLI failed: {result.stderr}"
    out = json.loads(result.stdout)
    assert out["available"] is True
    claim = out["claim"]
    assert claim["verification_status"] == STATUS_VERIFIED
    assert ev_id in claim["evidence_refs"]
    assert claim["claim_type"] == "test_observation"


def test_valid_claim_types_constant():
    """Sanity: VALID_CLAIM_TYPES includes expected types and excludes garbage."""
    assert "architectural_decision" in VALID_CLAIM_TYPES
    assert "implementation_fact" in VALID_CLAIM_TYPES
    assert "test_observation" in VALID_CLAIM_TYPES
    assert "general" in VALID_CLAIM_TYPES
    assert "made_up_garbage" not in VALID_CLAIM_TYPES


def lexical_claims(store):
    import sqlite3
    from projectbrain.core import LexicalIndex

    conn = sqlite3.connect(LexicalIndex(store).db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM lexical_index WHERE source_role = 'checkpoint_claim'").fetchall()
    conn.close()
    return {row["claim_id"]: dict(row) for row in rows}


def test_claim_level_indexing(test_env, monkeypatch):
    """Prove indexed rows for VERIFIED vs UNVERIFIED claims in the same checkpoint."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])
    ws_root = test_env["ws_root"]
    sm_py = ws_root / "schema.py"

    sess = sm.start_session("demo_app", "Claim-level indexing test", agent="antigravity")
    sess_id = sess["session_id"]
    sm.record_evidence(sess_id, inspected_file=str(sm_py))
    test_rec = sm.run_trusted_test(sess_id, [sys.executable, "-c", "print('storage verified')"])
    ev_id = test_rec["evidence_id"]

    # Claim A: VERIFIED (linked to trusted test evidence)
    claim_a = sm.add_structured_claim(
        sess_id, "Feature B storage engine is verified", claim_type="implementation_fact", evidence_refs=[ev_id]
    )
    # Claim B: UNVERIFIED (no evidence ref)
    claim_b = sm.add_structured_claim(
        sess_id, "Feature B storage engine performance is 100x", claim_type="performance_observation"
    )

    sess_final = sm.finish_session(sess_id, validate=True)
    chk_id = sess_final["checkpoint_id"]

    from projectbrain.core import Brain, load_config
    brain = Brain(load_config(test_env["cfg_file"]), None, test_env["store"])
    claims = lexical_claims(test_env["store"])

    assert claims[claim_a["claim_id"]]["evidence_class"] == EVIDENCE_VALIDATED
    assert claims[claim_a["claim_id"]]["authority_rank"] == 100
    assert claims[claim_b["claim_id"]]["evidence_class"] == "unverified"
    assert claims[claim_b["claim_id"]]["authority_rank"] == 30

    # Perform a search query for Claim B text ("Feature B storage engine performance is 100x")
    results = brain.search("demo_app", "Feature B storage engine performance is 100x", limit=10)
    # Prove B is NEVER returned as a VERIFIED / validated fact
    b_matches = [r for r in results if r.get("claim_id") == claim_b["claim_id"]]
    assert len(b_matches) > 0
    assert all(r["evidence_class"] != EVIDENCE_VALIDATED for r in b_matches)


def test_superseded_claim_indexing(test_env, monkeypatch):
    """Prove supersession correctly propagates to indexed claims."""
    monkeypatch.setenv("PROJECTBRAIN_ENABLED", "1")
    sm = SessionManager(config_path=test_env["cfg_file"], store_path=test_env["store"])
    ws_root = test_env["ws_root"]
    sm_py = ws_root / "schema.py"

    # Session 1 -> Checkpoint 1
    sess1 = sm.start_session("demo_app", "Session 1 initial claim", agent="antigravity")
    sm.record_evidence(sess1["session_id"], inspected_file=str(sm_py))
    test1 = sm.run_trusted_test(sess1["session_id"], [sys.executable, "-c", "print('v1 ok')"])
    claim1 = sm.add_structured_claim(sess1["session_id"], "V1 engine design", evidence_refs=[test1["evidence_id"]])
    fin1 = sm.finish_session(sess1["session_id"], validate=True)
    chk1_id = fin1["checkpoint_id"]

    # Session 2 -> Checkpoint 2 (superseding Checkpoint 1)
    sess2 = sm.start_session("demo_app", "Session 2 superseding claim", agent="antigravity")
    sm.record_evidence(sess2["session_id"], inspected_file=str(sm_py))
    test2 = sm.run_trusted_test(sess2["session_id"], [sys.executable, "-c", "print('v2 ok')"])
    claim2 = sm.add_structured_claim(sess2["session_id"], "V2 engine design replaces V1", evidence_refs=[test2["evidence_id"]])
    fin2 = sm.finish_session(sess2["session_id"], validate=True, supersedes_id=chk1_id, supersedes_reason="Replaced by V2")
    chk2_id = fin2["checkpoint_id"]

    claims = lexical_claims(test_env["store"])
    assert claims[claim1["claim_id"]]["evidence_class"] == EVIDENCE_SUPERSEDED
    assert claims[claim2["claim_id"]]["evidence_class"] == EVIDENCE_VALIDATED

    from projectbrain.core import Brain, load_config
    brain = Brain(load_config(test_env["cfg_file"]), None, test_env["store"])
    current = brain.search("demo_app", "engine design", limit=10, current_only=True)
    assert claim1["claim_id"] not in {r.get("claim_id") for r in current}
    assert claim2["claim_id"] in {r.get("claim_id") for r in current}
