"""Session and Checkpoint management for ProjectBrain (Phase B).

Provides durable work sessions and validated checkpoints so ProjectBrain
can safely learn from completed engineering work without blindly trusting
unverified agent claims.

Key rules:
- Stored under ProjectBrain data only (e.g. .data/sessions, .data/checkpoints).
- Never modify source projects merely to create a session or checkpoint.
- VALIDATED requires programmatic, empirical evidence (files exist, SHA-256 match,
  machine-verifiable test outputs, no secrets/excluded paths, project isolation).
- Never delete useful history: relations CURRENT, VALIDATED, HISTORICAL, SUPERSEDED.
- Supersession requires explicit evidence or replacement rationale, never mere timestamp.
"""
from __future__ import annotations

import contextlib
import copy
import fcntl
import fnmatch
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from .agent import (
    ALLOWED_PROJECTS,
    PRECEDENCE_POLICY,
    EXECUTION_POLICY,
    emit_warning,
    git_snapshot,
    redact_secrets,
    resolve_default_config,
    resolve_default_store,
    is_gate_open,
)
from .core import Brain, Models, candidates, commit, load_config, DENY_DIR, DENY_NAME, contains_secret, is_denied_name, INDEX_SCHEMA_VERSION, LexicalIndex

LOG = logging.getLogger(__name__)

# Valid session statuses
STATUS_OPEN = "OPEN"
STATUS_COMPLETED_UNVALIDATED = "COMPLETED_UNVALIDATED"
STATUS_VALIDATED = "VALIDATED"
STATUS_FAILED = "FAILED"
STATUS_ABORTED = "ABORTED"

# Checkpoint evidence classes
EVIDENCE_CURRENT = "current"
EVIDENCE_VALIDATED = "validated"
EVIDENCE_UNVERIFIED = "unverified"
EVIDENCE_HISTORICAL = "historical"
EVIDENCE_SUPERSEDED = "superseded"

# Verification statuses for claims
STATUS_VERIFIED = "VERIFIED"
STATUS_SUPPORTED = "SUPPORTED"
STATUS_UNVERIFIED = "UNVERIFIED"
STATUS_CONFLICTED = "CONFLICTED"

# Valid claim types
VALID_CLAIM_TYPES = frozenset({
    "architectural_decision",
    "implementation_fact",
    "test_observation",
    "regression_fix",
    "performance_observation",
    "api_contract",
    "schema_change",
    "dependency_update",
    "configuration",
    "artifact_metadata",
    "general",
})


def _resolve_claim_status(claim: dict, tests_executed: List[dict]) -> str:
    """Resolve the verification_status of a claim based on its evidence_refs.

    Rules:
    - VERIFIED: all evidence_refs resolve to a machine-generated test (projectbrain_test_runner)
      with exit_code==0 AND machine_verified==True. At least one ref required.
    - SUPPORTED: has evidence_refs that resolve to existing evidence records but not all
      satisfy machine_verified+exit_code==0.
    - UNVERIFIED: no evidence_refs provided, or none could be resolved.
    - CONFLICTED: explicitly passed in by caller (used when contradictory evidence exists).
    """
    if claim.get("verification_status") == STATUS_CONFLICTED:
        return STATUS_CONFLICTED

    refs = claim.get("evidence_refs") or []
    if not refs:
        return STATUS_UNVERIFIED

    ev_index = {t.get("evidence_id"): t for t in tests_executed if t.get("evidence_id")}
    resolved = [ev_index[r] for r in refs if r in ev_index]

    if not resolved:
        return STATUS_UNVERIFIED

    all_machine_verified = all(
        ev.get("evidence_generated_by") == "projectbrain_test_runner"
        and ev.get("exit_code") == 0
        and ev.get("machine_verified") is True
        for ev in resolved
    )
    if all_machine_verified:
        return STATUS_VERIFIED

    return STATUS_SUPPORTED


@contextlib.contextmanager
def file_lock(lock_path: Path, timeout: float = 10.0) -> Iterator[None]:
    """Acquire exclusive flock on lock_path to prevent concurrent corruption."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(lock_path, "w")
    start = time.perf_counter()
    acquired = False
    try:
        while time.perf_counter() - start < timeout:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except (IOError, OSError):
                time.sleep(0.05)
        if not acquired:
            raise TimeoutError(f"Could not acquire lock on {lock_path} after {timeout}s")
        yield
    finally:
        try:
            if acquired:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except (IOError, OSError):
            pass
        try:
            f.close()
        except (IOError, OSError):
            pass


def atomic_write_json(path: Path, data: dict) -> None:
    """Atomically write JSON data using tempfile in same directory + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=str(path.parent),
        prefix=f".tmp-{path.name}-",
        delete=False,
    ) as tf:
        tmp_name = tf.name
        tf.write(content)
        tf.flush()
        os.fsync(tf.fileno())
    os.replace(tmp_name, path)


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write text data using tempfile in same directory + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = text.encode("utf-8")
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=str(path.parent),
        prefix=f".tmp-{path.name}-",
        delete=False,
    ) as tf:
        tmp_name = tf.name
        tf.write(content)
        tf.flush()
        os.fsync(tf.fileno())
    os.replace(tmp_name, path)


def get_sessions_dir(store_path: Path) -> Path:
    """Return local sessions directory inside ProjectBrain store parent."""
    base = store_path.resolve().parent if store_path.name == "qdrant" else store_path.resolve()
    path = base / "sessions"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_checkpoints_dir(store_path: Path) -> Path:
    """Return local checkpoints directory inside ProjectBrain store parent."""
    base = store_path.resolve().parent if store_path.name == "qdrant" else store_path.resolve()
    path = base / "checkpoints"
    path.mkdir(parents=True, exist_ok=True)
    return path


def is_path_safe_and_within_project(path: Path, root: Path, allowed_sources: List[Path]) -> Tuple[bool, str]:
    """Verify that a path is strictly inside allowed project sources and contains no secret/denied patterns."""
    try:
        resolved = path.resolve(strict=True)
    except (OSError, ValueError):
        return False, f"File does not exist or inaccessible: {path}"

    if path.is_symlink() or resolved.is_symlink():
        return False, f"Symlinks not allowed: {path}"

    # Check project isolation: must be within root or one of allowed_sources
    within_root = False
    inside = ()
    all_bases = [root.resolve()] + [s.resolve() for s in allowed_sources]
    for base in all_bases:
        try:
            if resolved == base or (base.is_dir() and resolved.is_relative_to(base)):
                within_root = True
                # Folders above the project say nothing about its content.
                inside = (resolved.name,) if resolved == base and base.is_file() else resolved.relative_to(base).parts
                break
        except (ValueError, AttributeError):
            continue

    if not within_root:
        return False, f"Path {path} is outside allowed project sources (cross-project violation)"

    # Check deny rules
    for part in inside[:-1] if resolved.is_file() else inside:
        if part.startswith(".") and part not in {".", ".."}:
            if part in {".git", ".env"} or DENY_NAME.search(part):
                return False, f"Path contains denied/hidden component: {part}"
        if part in DENY_DIR or DENY_NAME.search(part):
            return False, f"Path contains denied directory/name: {part}"

    name = resolved.name
    if name in {".git", ".env"} or name in DENY_DIR and not resolved.is_file() and inside or is_denied_name(name) and inside or name.startswith(".env"):
        return False, f"Denied file name or secret pattern: {name}"

    if resolved.is_file():
        try:
            raw = resolved.read_bytes()
            if b"\0" in raw:
                return False, f"Binary content not allowed in evidence inspection: {name}"
            if contains_secret(raw.decode("utf-8", errors="ignore"), resolved.suffix):
                return False, f"File {name} contains unredacted credentials or private keys"
        except OSError as exc:
            return False, f"Error reading file {path}: {exc}"

    return True, "OK"


def is_checkpoint_id(project: str, checkpoint_id: Any) -> bool:
    """Accept only a plain checkpoint ID of this project, never a path."""
    return isinstance(checkpoint_id, str) and re.fullmatch(rf"chk-{re.escape(project)}-[A-Za-z0-9_-]+", checkpoint_id) is not None


def calculate_file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


TEST_RUNNERS = (
    ("pytest",), ("py.test",), ("tox",), ("nox",),
    ("cargo", "test"), ("cargo", "nextest"), ("go", "test"), ("npm", "test"), ("npm", "run", "test"),
    ("pnpm", "test"), ("yarn", "test"), ("bun", "test"), ("npx", "jest"), ("npx", "vitest"),
    ("jest",), ("vitest",), ("ctest",), ("make", "test"), ("make", "check"),
    ("mvn", "test"), ("gradle", "test"), ("gradlew", "test"), ("flutter", "test"), ("dart", "test"),
)


def is_test_command(argv: List[str], configured: Optional[List[str]] = None) -> bool:
    """Whether a command runs tests: a known runner or a project `test_commands` prefix."""
    for entry in configured or []:
        prefix = shlex.split(entry)
        if argv[:len(prefix)] == prefix:
            return True
    # Flags that make a runner exit 0 without running any test.
    if {"--collect-only", "--co", "--version", "--help", "-h", "--no-run", "--fixtures"} & set(argv):
        return False
    command = [Path(argv[0]).name, *argv[1:]]
    if command[0] in {"uv", "poetry", "pipenv"} and command[1:2] == ["run"]:
        command = command[2:]
    if command and re.fullmatch(r"python[\d.]*", Path(command[0]).name) and command[1:2] == ["-m"]:
        return command[2:3] in (["pytest"], ["unittest"])
    return any(tuple(command[:len(runner)]) == runner for runner in TEST_RUNNERS)


class SessionManager:
    """Manages engineering work sessions, programmatic validation and checkpoints."""

    def __init__(self, config_path: Optional[Path] = None, store_path: Optional[Path] = None):
        self.config_path = config_path or resolve_default_config()
        self.store_path = store_path or resolve_default_store()
        self.config = load_config(self.config_path, skip_invalid=True)

    def _project_info(self, project: str) -> Tuple[Path, List[Path]]:
        if project in self.config.get("invalid_projects", {}):
            raise ValueError(f"Project '{project}' has an invalid configuration: {self.config['invalid_projects'][project]}")
        if project not in self.config["projects"]:
            raise ValueError(f"Project '{project}' is not configured in projects.yaml")
        cfg = self.config["projects"][project]
        root = cfg["root"]
        allowed_sources = [item["path"] for item in cfg.get("sources", [])] or [root]
        return root, allowed_sources

    def _session_dir(self, project: str) -> Path:
        s_dir = get_sessions_dir(self.store_path) / project
        s_dir.mkdir(parents=True, exist_ok=True)
        return s_dir

    def _session_file(self, project: str, session_id: str) -> Path:
        s_dir = self._session_dir(project)
        return s_dir / f"{session_id}.json"

    def _session_lock_file(self, project: str, session_id: str) -> Path:
        s_dir = get_sessions_dir(self.store_path) / project
        s_dir.mkdir(parents=True, exist_ok=True)
        return s_dir / f".{session_id}.lock"

    def _checkpoint_dir(self, project: str) -> Path:
        c_dir = get_checkpoints_dir(self.store_path) / project
        c_dir.mkdir(parents=True, exist_ok=True)
        return c_dir

    def _project_checkpoint_lock_file(self, project: str) -> Path:
        c_dir = self._checkpoint_dir(project)
        return c_dir / ".checkpoints.lock"

    def start_session(
        self,
        project: str,
        task: str,
        agent: str = "generic",
        preflight_citations: Optional[List[str]] = None,
    ) -> dict:
        """Start a new engineering session capturing initial state and preflight."""
        if project not in ALLOWED_PROJECTS:
            raise ValueError(f"Project '{project}' is not in the agent allowlist")
        root, allowed_sources = self._project_info(project)

        session_id = f"session-{project}-{int(time.time())}-{uuid.uuid4().hex[:8]}"
        git_info = git_snapshot(root)

        initial_files: Dict[str, dict] = {}
        for rel in ("pyproject.toml", "README.md", "VERSION"):
            fpath = root / rel
            if fpath.is_file() and not fpath.is_symlink():
                try:
                    initial_files[rel] = {
                        "sha256": calculate_file_hash(fpath),
                        "mtime": datetime.fromtimestamp(fpath.stat().st_mtime, timezone.utc).isoformat(),
                    }
                except OSError:
                    pass

        session_data = {
            "session_id": session_id,
            "project": project,
            "agent": agent,
            "task": redact_secrets(task),
            "status": STATUS_OPEN,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "git_start": git_info,
            "git_finish": None,
            "initial_file_hashes": initial_files,
            "files_inspected": [],
            "files_changed": [],
            "tests_executed": [],
            "commands_executed": [],
            "decisions": [],
            "regressions_addressed": [],
            "claims": [],
            "preflight_citations": preflight_citations or [],
            "citations_inspected": [],
            "citations_used": [],
            "stale_citations_rejected": [],
            "conflicts_detected": [],
            "context_used": False,
            "validation_report": None,
            "checkpoint_id": None,
        }

        s_file = self._session_file(project, session_id)
        lock_file = self._session_lock_file(project, session_id)
        with file_lock(lock_file):
            atomic_write_json(s_file, session_data)
        return session_data

    def get_session(self, session_id: str, project: Optional[str] = None) -> Optional[dict]:
        """Load session by ID. If project is not provided, searches across allowed projects."""
        if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", session_id):
            return None
        projects = [project] if project else list(self.config["projects"].keys())
        for p in projects:
            s_file = self._session_file(p, session_id)
            if s_file.exists():
                try:
                    return json.loads(s_file.read_text(encoding="utf-8"))
                except Exception as exc:
                    emit_warning(f"Error reading session {s_file}: {exc}")
                    return None
        return None

    def save_session(self, session_data: dict) -> None:
        """Persist session data atomically with updated timestamp."""
        session_data["updated_at"] = datetime.now(timezone.utc).isoformat()
        s_file = self._session_file(session_data["project"], session_data["session_id"])
        atomic_write_json(s_file, session_data)

    def run_trusted_test(
        self,
        session_id: str,
        command_argv: List[str],
        cwd: Optional[Path] = None,
        timeout: int = 120,
    ) -> dict:
        """Execute a test command directly by ProjectBrain as trusted test runner."""
        session = self.get_session(session_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")
        if session["status"] != STATUS_OPEN:
            raise ValueError(f"Cannot run tests in a session with status {session['status']}")

        project = session["project"]
        root, allowed_sources = self._project_info(project)

        work_dir = (cwd or root).resolve()
        safe, reason = is_path_safe_and_within_project(work_dir, root, allowed_sources)
        if not safe:
            raise ValueError(f"Invalid test working directory: {reason}")

        if not command_argv:
            raise ValueError("Empty test command")

        recognized = is_test_command(command_argv, self.config["projects"][project].get("test_commands"))
        start_time = datetime.now(timezone.utc)
        start_mono = time.perf_counter()

        try:
            res = subprocess.run(
                command_argv,
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            duration_s = round(time.perf_counter() - start_mono, 3)
            end_time = datetime.now(timezone.utc)
            exit_code = res.returncode
            stdout_text = res.stdout or ""
            stderr_text = res.stderr or ""
        except subprocess.TimeoutExpired as exc:
            duration_s = round(time.perf_counter() - start_mono, 3)
            end_time = datetime.now(timezone.utc)
            exit_code = 124
            stdout_text = (exc.stdout or "").decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr_text = f"Test command timed out after {timeout}s"
        except Exception as exc:
            duration_s = round(time.perf_counter() - start_mono, 3)
            end_time = datetime.now(timezone.utc)
            exit_code = 127
            stdout_text = ""
            stderr_text = f"Failed to execute command: {type(exc).__name__}: {exc}"

        stdout_bytes = stdout_text.encode("utf-8", errors="ignore")
        stderr_bytes = stderr_text.encode("utf-8", errors="ignore")
        stdout_sha = hashlib.sha256(stdout_bytes).hexdigest()
        stderr_sha = hashlib.sha256(stderr_bytes).hexdigest()

        combined_output = (stdout_text + ("\n" + stderr_text if stderr_text else "")).strip()
        lines = [line.strip() for line in combined_output.splitlines() if line.strip()]
        summary = lines[-1] if lines else ("exit 0" if exit_code == 0 else f"exit {exit_code}")
        if len(summary) > 500:
            summary = summary[:500] + "..."
        summary_redacted = redact_secrets(summary)

        evidence_id = f"ev-test-{len(session.get('tests_executed', [])) + 1}"
        test_record = {
            "evidence_id": evidence_id,
            "argv": [redact_secrets(arg) for arg in command_argv],
            "command": redact_secrets(" ".join(command_argv)),
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_seconds": duration_s,
            "exit_code": exit_code,
            "stdout_sha256": stdout_sha,
            "stderr_sha256": stderr_sha,
            "output_summary": summary_redacted,
            "working_directory": str(work_dir),
            "evidence_generated_by": "projectbrain_test_runner",
            "machine_verified": (exit_code == 0 and recognized),
            "recognized_test_command": recognized,
            "claimed": False,
        }

        lock_file = self._session_lock_file(project, session_id)
        with file_lock(lock_file):
            current_sess = self.get_session(session_id) or session
            current_sess["tests_executed"].append(test_record)
            self.save_session(current_sess)

        return test_record

    def record_evidence(
        self,
        session_id: str,
        inspected_file: Optional[str] = None,
        changed_file: Optional[str] = None,
        test_command: Optional[str] = None,
        test_exit_code: Optional[int] = None,
        test_output_summary: Optional[str] = None,
        command_run: Optional[str] = None,
        decision: Optional[str] = None,
        regression_fixed: Optional[str] = None,
        citation_inspected: Optional[str] = None,
        citation_used: Optional[str] = None,
        stale_citation_rejected: Optional[str] = None,
        conflict_detected: Optional[str] = None,
    ) -> dict:
        """Safely record evidence during work, redacting secrets and computing hashes."""
        session = self.get_session(session_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")
        project = session["project"]

        lock_file = self._session_lock_file(project, session_id)
        with file_lock(lock_file):
            session = self.get_session(session_id)
            if not session:
                raise ValueError(f"Session {session_id} not found")
            if session["status"] != STATUS_OPEN:
                raise ValueError(f"Cannot record evidence in a session with status {session['status']}")

            root, allowed_sources = self._project_info(project)

            if inspected_file:
                p = Path(inspected_file)
                fpath = p if p.is_absolute() else (root / p)
                safe, reason = is_path_safe_and_within_project(fpath, root, allowed_sources)
                if not safe:
                    raise ValueError(f"Invalid inspected file: {reason}")
                rel = fpath.relative_to(root).as_posix() if fpath.is_relative_to(root) else str(fpath)
                record = {
                    "path": rel,
                    "absolute_path": str(fpath),
                    "sha256": calculate_file_hash(fpath),
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                }
                if not any(item["path"] == rel and item["sha256"] == record["sha256"] for item in session["files_inspected"]):
                    session["files_inspected"].append(record)

            if changed_file:
                p = Path(changed_file)
                fpath = p if p.is_absolute() else (root / p)
                safe, reason = is_path_safe_and_within_project(fpath, root, allowed_sources)
                if not safe:
                    raise ValueError(f"Invalid changed file: {reason}")
                rel = fpath.relative_to(root).as_posix() if fpath.is_relative_to(root) else str(fpath)
                record = {
                    "path": rel,
                    "absolute_path": str(fpath),
                    "sha256": calculate_file_hash(fpath),
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                }
                session["files_changed"] = [item for item in session["files_changed"] if item["path"] != rel]
                session["files_changed"].append(record)

            if test_command:
                # Caller-supplied manual test entry is ALWAYS flagged as claimed and NOT machine verified!
                evidence_id = f"ev-claimed-{len(session.get('tests_executed', [])) + 1}"
                test_rec = {
                    "evidence_id": evidence_id,
                    "argv": [redact_secrets(test_command)],
                    "command": redact_secrets(test_command),
                    "exit_code": test_exit_code,
                    "output_summary": redact_secrets(test_output_summary or ""),
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                    "evidence_generated_by": "agent_claimed",
                    "machine_verified": False,
                    "claimed": True,
                }
                session["tests_executed"].append(test_rec)

            if command_run:
                session["commands_executed"].append({
                    "command": redact_secrets(command_run),
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                })

            if decision:
                session["decisions"].append(redact_secrets(decision))

            if regression_fixed:
                session["regressions_addressed"].append(redact_secrets(regression_fixed))

            if citation_inspected and citation_inspected not in session["citations_inspected"]:
                session["citations_inspected"].append(citation_inspected)

            if citation_used:
                if citation_used not in session["citations_used"]:
                    session["citations_used"].append(citation_used)
                session["context_used"] = True

            if stale_citation_rejected and stale_citation_rejected not in session["stale_citations_rejected"]:
                session["stale_citations_rejected"].append(stale_citation_rejected)

            if conflict_detected and conflict_detected not in session["conflicts_detected"]:
                session["conflicts_detected"].append(redact_secrets(conflict_detected))

            self.save_session(session)
            return session

    def add_structured_claim(
        self,
        session_id: str,
        statement: str,
        claim_type: str = "general",
        evidence_refs: Optional[List[str]] = None,
        verification_status: Optional[str] = None,
    ) -> dict:
        """Record a structured factual claim with explicit binding to evidence IDs.

        verification_status is automatically resolved from evidence_refs unless
        STATUS_CONFLICTED is passed explicitly.  Unlinked prose (no evidence_refs) is
        always UNVERIFIED and will not be promoted to verified facts in the checkpoint.

        Returns the created claim record.
        """
        if claim_type not in VALID_CLAIM_TYPES:
            raise ValueError(
                f"claim_type '{claim_type}' is invalid. Accepted values: {sorted(VALID_CLAIM_TYPES)}"
            )

        session = self.get_session(session_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")
        if session["status"] != STATUS_OPEN:
            raise ValueError(
                f"Cannot add a claim to a session with status {session['status']}"
            )

        project = session["project"]
        lock_file = self._session_lock_file(project, session_id)

        with file_lock(lock_file):
            session = self.get_session(session_id)
            if not session:
                raise ValueError(f"Session {session_id} not found")
            if session["status"] != STATUS_OPEN:
                raise ValueError(
                    f"Cannot add a claim to a session with status {session['status']}"
                )

            claim_id = f"claim-{len(session.get('claims', [])) + 1}-{session_id[-8:]}"
            clean_statement = redact_secrets(statement) or ""
            refs = [r.strip() for r in (evidence_refs or []) if r.strip()]

            # Build preliminary claim so we can resolve status
            claim: Dict[str, Any] = {
                "claim_id": claim_id,
                "statement": clean_statement,
                "claim_type": claim_type,
                "evidence_refs": refs,
                "verification_status": verification_status or STATUS_UNVERIFIED,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            }
            # Auto-resolve unless caller explicitly set CONFLICTED
            if verification_status != STATUS_CONFLICTED:
                claim["verification_status"] = _resolve_claim_status(
                    claim, session.get("tests_executed", [])
                )

            session.setdefault("claims", []).append(claim)
            self.save_session(session)
            return claim

    def validate_session(self, session_id: str) -> Tuple[bool, dict]:
        """Programmatically validate session evidence against live disk and tests."""
        session = self.get_session(session_id)
        if not session:
            return False, {"passed": False, "reason": f"Session {session_id} not found"}

        project = session["project"]
        root, allowed_sources = self._project_info(project)

        checks: Dict[str, Any] = {
            "files_integrity": True,
            "isolation_and_safety": True,
            "tests_verified": True,
            "git_verified": True,
            "conflicts_resolved": len(session.get("conflicts_detected", [])) == 0,
            "details": [],
        }

        all_file_records = session.get("files_inspected", []) + session.get("files_changed", [])
        if not all_file_records and not session.get("tests_executed"):
            checks["files_integrity"] = False
            checks["details"].append("Empty session: no inspected/changed file and no test recorded")

        for f_rec in all_file_records:
            p_str = f_rec.get("absolute_path") or f_rec.get("path")
            p = Path(p_str)
            target = p if p.is_absolute() else (root / p)
            safe, reason = is_path_safe_and_within_project(target, root, allowed_sources)
            if not safe:
                checks["isolation_and_safety"] = False
                checks["details"].append(f"Security/isolation violation in file {p_str}: {reason}")
                continue

            current_hash = calculate_file_hash(target)
            if current_hash != f_rec.get("sha256"):
                checks["files_integrity"] = False
                checks["details"].append(
                    f"Stale/corrupted: file {f_rec.get('path')} has a changed hash "
                    f"(recorded: {f_rec.get('sha256')[:8]}, current: {current_hash[:8]})"
                )

        tests = session.get("tests_executed", [])
        if tests:
            trusted_passed = [
                t for t in tests
                if t.get("evidence_generated_by") == "projectbrain_test_runner"
                and t.get("exit_code") == 0
                and t.get("machine_verified") is True
            ]
            failing_tests = [t for t in tests if t.get("exit_code") != 0]
            if failing_tests:
                checks["tests_verified"] = False
                checks["details"].append(f"Failing tests detected ({len(failing_tests)} failed)")
            elif not trusted_passed:
                checks["tests_verified"] = False
                checks["details"].append("No test proven to pass in the ProjectBrain test runner (manual claims are not enough for VALIDATED)")
        else:
            if session.get("files_changed"):
                checks["tests_verified"] = False
                checks["details"].append("Files changed but no test was run by the ProjectBrain runner")

        # Live Git validation
        git_current = git_snapshot(root)
        session["git_finish"] = git_current

        git_start = session.get("git_start") or {}
        if git_start.get("available") and git_current.get("available"):
            if git_start.get("head") != git_current.get("head"):
                has_changed_files = bool(session.get("files_changed"))
                if not has_changed_files and not session.get("conflicts_detected"):
                    checks["git_verified"] = False
                    checks["details"].append(
                        f"Git HEAD diverged with no documented change: start {git_start.get('head')[:8]}, current {git_current.get('head')[:8]}"
                    )

        if not checks["conflicts_resolved"]:
            checks["details"].append("Conflicts detected in the session were not resolved")

        passed = (
            checks["files_integrity"]
            and checks["isolation_and_safety"]
            and checks["tests_verified"]
            and checks["git_verified"]
            and checks["conflicts_resolved"]
        )

        validation_report = {
            "passed": passed,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "checks": checks,
            "git_head": git_current.get("head"),
            "git_branch": git_current.get("branch"),
        }
        session["validation_report"] = validation_report
        self.save_session(session)
        return passed, validation_report

    def check_checkpoint_current(self, checkpoint: dict) -> bool:
        """Evaluate whether a checkpoint's files and Git state still match the live project."""
        project = checkpoint["project"]
        root, allowed_sources = self._project_info(project)

        # Check Git HEAD if available
        if checkpoint.get("git_head"):
            current_git = git_snapshot(root)
            if current_git.get("available") and current_git.get("head") != checkpoint["git_head"]:
                return False

        # Check all files_changed and files_inspected recorded during the session
        tracked_files = checkpoint.get("files_changed", []) + checkpoint.get("files_inspected", [])
        if not tracked_files:
            # If no files were tracked, check if any files in project root have changed since checkpoint timestamp
            pass
        for f_rec in tracked_files:
            p_str = f_rec.get("absolute_path") or f_rec.get("path")
            target = Path(p_str) if Path(p_str).is_absolute() else (root / p_str)
            if not target.exists() or target.is_symlink():
                return False
            try:
                if calculate_file_hash(target) != f_rec.get("sha256"):
                    return False
            except OSError:
                return False

        return True

    def get_checkpoint(self, project: str, checkpoint_id: str) -> Optional[dict]:
        """Load a checkpoint JSON file and compute live is_current dynamically."""
        if not is_checkpoint_id(project, checkpoint_id):
            return None
        c_dir = self._checkpoint_dir(project)
        chk_file = c_dir / f"{checkpoint_id}.json"
        if not chk_file.exists():
            return None
        try:
            chk_data = json.loads(chk_file.read_text(encoding="utf-8"))
            chk_data["is_current"] = (
                chk_data.get("evidence_class") == EVIDENCE_VALIDATED
                and not bool(chk_data.get("superseded_by"))
                and self.check_checkpoint_current(chk_data)
            )
            return chk_data
        except Exception as exc:
            emit_warning(f"Error loading checkpoint {chk_file}: {exc}")
            return None

    def _write_checkpoint_markdown(self, chk: dict) -> Path:
        """Write indexable Markdown representation of the checkpoint.

        Sections are clearly separated by claim verification_status so that
        RAG retrieval can distinguish machine-verified facts from unlinked prose.
        Only VERIFIED facts appear under 'Verified Facts'; all other structured
        claims show their badge explicitly.
        """
        c_dir = self._checkpoint_dir(chk["project"])
        md_file = c_dir / f"{chk['checkpoint_id']}.md"
        status_label = "SUPERSEDED" if chk.get("superseded_by") else str(chk.get("evidence_class", "validated")).upper()
        lines = [
            f"# Checkpoint: {chk['checkpoint_id']} ({status_label})",
            f"- Project: {chk['project']}",
            f"- Agent: {chk['agent']}",
            f"- Date: {chk['timestamp']}",
            f"- Task: {chk['task']}",
            f"- Git HEAD: {chk.get('git_head')}",
            f"- Evidence Class: {chk.get('evidence_class', 'validated')}",
        ]
        if chk.get("declared_version"):
            lines.append(f"- Declared Version: {chk['declared_version']}")
        if chk.get("summary"):
            lines.extend(["", "## Summary", str(chk["summary"])])
        if chk.get("verification_summary"):
            lines.extend(["", "## Verification Reported by Agent (Unverified)", str(chk["verification_summary"])])
        if chk.get("supersedes"):
            lines.append(f"- Supersedes: {chk['supersedes']} (Reason: {chk.get('supersedes_reason')})")
        if chk.get("superseded_by"):
            lines.append(f"- Superseded By: {chk['superseded_by']} (Reason: {chk.get('superseded_reason')})")

        # Verified Facts: ONLY claims bound to machine-generated evidence
        verified_facts = chk.get("verified_facts") or []
        if verified_facts:
            lines.append("\n## Verified Facts")
            lines.append("<!-- CLAIM_STATUS: VERIFIED - bound to machine-generated test evidence -->")
            for vf in verified_facts:
                refs_str = ", ".join(vf.get("evidence_refs") or []) or "--"
                lines.append(
                    f"- [{vf.get('claim_type', 'general')}] {vf['statement']} "
                    f"(evidence: {refs_str})"
                )

        # Non-verified structured claims with explicit status badge
        all_claims = chk.get("structured_claims") or []
        non_verified = [c for c in all_claims if c.get("verification_status") != STATUS_VERIFIED]
        if non_verified:
            lines.append("\n## Structured Claims (Non-Verified)")
            lines.append("<!-- These claims are SUPPORTED, UNVERIFIED or CONFLICTED. -->")
            lines.append("<!-- They are NOT ground truth and must not be indexed as validated facts. -->")
            for c in non_verified:
                status_badge = c.get("verification_status", STATUS_UNVERIFIED)
                refs_str = ", ".join(c.get("evidence_refs") or []) or "none"
                lines.append(
                    f"- [{status_badge}][{c.get('claim_type', 'general')}] {c['statement']} "
                    f"(refs: {refs_str})"
                )

        # Decisions: unlinked prose, always UNVERIFIED
        decisions = chk.get("decisions") or []
        if decisions:
            lines.append("\n## Decisions (Unlinked Prose - UNVERIFIED)")
            lines.append("<!-- Engineering decisions recorded as free text by agent. -->")
            lines.append("<!-- NOT validated factual knowledge - do not index as verified. -->")
            for d in decisions:
                lines.append(f"- {d}")

        if chk.get("regressions_addressed"):
            lines.append("\n## Regressions Addressed")
            for r in chk["regressions_addressed"]:
                lines.append(f"- {r}")

        if chk.get("tests_executed"):
            lines.append("\n## Tests Executed")
            for t in chk["tests_executed"]:
                runner_badge = t.get("evidence_generated_by", "claimed")
                ev_id = t.get("evidence_id", "--")
                lines.append(
                    f"- [{ev_id}] `{t.get('command')}` "
                    f"(exit: {t.get('exit_code')}, runner: {runner_badge})"
                )

        if chk.get("files_changed"):
            lines.append("\n## Files Changed")
            for f in chk["files_changed"]:
                lines.append(f"- {f.get('path')} (SHA-256: {f.get('sha256')})")

        if chk.get("blockers"):
            lines.append("\n## Blockers")
            lines.extend(f"- {item}" for item in chk["blockers"])
        if chk.get("next_steps"):
            lines.append("\n## Next Steps")
            lines.extend(f"- {item}" for item in chk["next_steps"])

        atomic_write_text(md_file, "\n".join(lines) + "\n")
        return md_file

    def record_agent_checkpoint(
        self,
        project: str,
        agent: str,
        task: str,
        summary: str,
        changed_files: Optional[List[str]] = None,
        decisions: Optional[List[str]] = None,
        verification_summary: Optional[str] = None,
        blockers: Optional[List[str]] = None,
        next_steps: Optional[List[str]] = None,
        declared_version: Optional[str] = None,
    ) -> dict:
        """Persist an agent-reported checkpoint without running commands or loading models.

        These checkpoints are deliberately UNVERIFIED. Existing evidence validation
        remains the only route to a VALIDATED checkpoint.
        """
        if project not in ALLOWED_PROJECTS:
            raise ValueError(f"Project '{project}' is not in the agent allowlist")

        def clean_text(value: Optional[str], field: str, required: bool = False, limit: int = 4000) -> Optional[str]:
            if value is None:
                if required:
                    raise ValueError(f"Missing required field: {field}")
                return None
            if not isinstance(value, str):
                raise ValueError(f"Invalid field: {field} must be a string")
            cleaned = (redact_secrets(value) or "").strip()
            if required and not cleaned:
                raise ValueError(f"Empty required field: {field}")
            if len(cleaned) > limit:
                raise ValueError(f"Campo {field} exceeds the limit of {limit} caracteres")
            return cleaned

        def clean_list(values: Optional[List[str]], field: str, max_items: int = 30) -> List[str]:
            if values is None:
                return []
            if not isinstance(values, list) or len(values) > max_items:
                raise ValueError(f"Campo {field} must contain at most {max_items} itens")
            return [clean_text(value, field, required=True, limit=1000) or "" for value in values]

        agent = clean_text(agent, "agent", required=True, limit=80) or ""
        task = clean_text(task, "task", required=True, limit=1000) or ""
        summary = clean_text(summary, "summary", required=True, limit=6000) or ""
        verification_summary = clean_text(verification_summary, "verification_summary", limit=2000)
        declared_version = clean_text(declared_version, "declared_version", limit=100)
        decisions = clean_list(decisions, "decisions")
        blockers = clean_list(blockers, "blockers")
        next_steps = clean_list(next_steps, "next_steps")
        changed_files = clean_list(changed_files, "changed_files", max_items=100)

        # Resolve and fingerprint each changed file through the existing isolation,
        # symlink, hidden-path, and secret checks before opening a write session.
        root, allowed_sources = self._project_info(project)
        file_records = []
        for raw_path in changed_files:
            rel_path = Path(raw_path)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                raise ValueError(f"Changed path must be relative to the project: {raw_path}")
            full_path = root / rel_path
            safe, reason = is_path_safe_and_within_project(full_path, root, allowed_sources)
            if not safe:
                raise ValueError(f"Invalid changed file: {reason}")
            file_records.append({
                "path": rel_path.as_posix(),
                "absolute_path": str(full_path.resolve()),
                "sha256": calculate_file_hash(full_path),
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            })

        session = self.start_session(project=project, task=task, agent=agent)
        session_id = session["session_id"]
        try:
            for decision in decisions:
                self.record_evidence(session_id, decision=decision)

            timestamp = datetime.now(timezone.utc).isoformat()
            checkpoint_id = f"chk-{project}-{int(time.time())}-{uuid.uuid4().hex[:6]}"
            git_finish = git_snapshot(root)
            validation_report = {
                "passed": False,
                "timestamp": timestamp,
                "checks": {"agent_reported": True, "machine_verified": False},
                "details": ["Checkpoint declared by the agent; automatic validation not run."],
                "git_head": git_finish.get("head"),
                "git_branch": git_finish.get("branch"),
            }
            checkpoint_data = {
                "checkpoint_id": checkpoint_id,
                "session_id": session_id,
                "project": project,
                "agent": agent,
                "task": task,
                "summary": summary,
                "declared_version": declared_version,
                "timestamp": timestamp,
                "git_head": git_finish.get("head"),
                "git_branch": git_finish.get("branch"),
                "files_changed": file_records,
                "files_inspected": session.get("files_inspected", []),
                "tests_executed": [],
                "verification_summary": verification_summary,
                "decisions": decisions,
                "structured_decisions": [
                    {"statement": item, "claim_type": "architectural_decision", "verification_status": STATUS_UNVERIFIED}
                    for item in decisions
                ],
                "structured_claims": [],
                "verified_facts": [],
                "regressions_addressed": [],
                "citations_used": [],
                "context_used": False,
                "blockers": blockers,
                "next_steps": next_steps,
                "evidence_class": EVIDENCE_UNVERIFIED,
                "supersedes": None,
                "supersedes_reason": None,
                "superseded_by": None,
                "superseded_reason": None,
                "confidence": 0.5,
                "validation_report": validation_report,
                "index_status": "pending",
            }

            session_lock = self._session_lock_file(project, session_id)
            checkpoint_lock = self._project_checkpoint_lock_file(project)
            with file_lock(session_lock), file_lock(checkpoint_lock):
                current_session = self.get_session(session_id, project=project)
                if not current_session or current_session.get("status") != STATUS_OPEN:
                    raise ValueError("The session is not open to receive the checkpoint")
                current_session["git_finish"] = git_finish
                current_session["status"] = STATUS_COMPLETED_UNVALIDATED
                current_session["validation_report"] = validation_report
                current_session["checkpoint_id"] = checkpoint_id
                current_session["summary"] = summary
                current_session["declared_version"] = declared_version
                current_session["blockers"] = blockers
                current_session["next_steps"] = next_steps
                current_session["verification_summary"] = verification_summary
                current_session["files_changed"] = file_records
                chk_file = self._checkpoint_dir(project) / f"{checkpoint_id}.json"
                atomic_write_json(chk_file, checkpoint_data)
                self._write_checkpoint_markdown(checkpoint_data)
                self.save_session(current_session)
            # The checkpoint is already durable; an indexing problem is only reported.
            try:
                if self._index_checkpoint(project, checkpoint_data):
                    checkpoint_data["index_status"] = "indexed"
            except Exception as exc:
                emit_warning(f"Failed to index checkpoint {checkpoint_id}: {exc}")
                checkpoint_data["index_status"] = "indexing_failed"
                checkpoint_data["index_error"] = str(exc)
            if checkpoint_data["index_status"] != "pending":
                with file_lock(checkpoint_lock):
                    atomic_write_json(chk_file, checkpoint_data)
            return checkpoint_data
        except Exception:
            try:
                self.abort_session(session_id, "Failed to save MCP checkpoint")
            except Exception:
                pass
            raise


    def _index_checkpoint(self, project: str, chk: dict) -> bool:
        """Safely index new checkpoint markdown and individual claims into ProjectBrain lexical index only.
        
        This is purely lexical - no Models(), no Qdrant, no vector search.
        Returns False when indexing was deferred; raises when it failed.
        """
        # Check gate but don't load models
        open_gate, reason = is_gate_open(project, self.store_path)
        if not open_gate:
            LOG.info(f"Gate fechado ({reason}); checkpoint indexing deferred.")
            return False

        c_dir = self._checkpoint_dir(project)
        md_file = c_dir / f"{chk['checkpoint_id']}.md"
        if not md_file.exists():
            return False

        # Callers fail open and record the outcome in index_status
        LexicalIndex(self.store_path).index_checkpoint(project, chk)
        return True

    def finish_session(
        self,
        session_id: str,
        validate: bool = True,
        supersedes_id: Optional[str] = None,
        supersedes_reason: Optional[str] = None,
    ) -> dict:
        """Finish a session with strict transactional boundary and concurrency locking."""
        session = self.get_session(session_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")
        if session["status"] in {STATUS_VALIDATED, STATUS_ABORTED, STATUS_FAILED}:
            return session

        project = session["project"]
        root, _ = self._project_info(project)

        sess_lock = self._session_lock_file(project, session_id)
        chk_lock = self._project_checkpoint_lock_file(project)

        with file_lock(sess_lock), file_lock(chk_lock):
            session = self.get_session(session_id)
            if not session:
                raise ValueError(f"Session {session_id} not found")
            if session["status"] in {STATUS_VALIDATED, STATUS_ABORTED, STATUS_FAILED}:
                return session

            session["git_finish"] = git_snapshot(root)

            if not validate:
                session["status"] = STATUS_COMPLETED_UNVALIDATED
                self.save_session(session)
                return session

            # Step 1: Programmatic validation
            passed, report = self.validate_session(session_id)
            session = self.get_session(session_id) or session
            session["validation_report"] = report

            if not passed:
                session["status"] = STATUS_COMPLETED_UNVALIDATED
                self.save_session(session)
                return session

            # Step 2: Build new checkpoint data
            checkpoint_id = f"chk-{project}-{int(time.time())}-{uuid.uuid4().hex[:6]}"
            c_dir = self._checkpoint_dir(project)

            # Resolve all claims with live evidence before building checkpoint
            all_claims = session.get("claims", [])
            tests_executed = session.get("tests_executed", [])
            resolved_claims = []
            for c in all_claims:
                rc = dict(c)
                if rc.get("verification_status") != STATUS_CONFLICTED:
                    rc["verification_status"] = _resolve_claim_status(rc, tests_executed)
                resolved_claims.append(rc)

            # verified_facts: claims machine-linked to trusted test evidence (VERIFIED only)
            verified_facts = [
                c for c in resolved_claims
                if c.get("verification_status") == STATUS_VERIFIED
            ]
            # structured_decisions: prose decisions from record_evidence (unlinked)
            structured_decisions = [
                {"statement": d, "claim_type": "architectural_decision",
                 "verification_status": STATUS_UNVERIFIED}
                for d in session.get("decisions", [])
            ]

            checkpoint_data = {
                "checkpoint_id": checkpoint_id,
                "session_id": session_id,
                "project": project,
                "agent": session["agent"],
                "task": session["task"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "git_head": (session.get("git_finish") or session.get("git_start") or {}).get("head"),
                "git_branch": (session.get("git_finish") or session.get("git_start") or {}).get("branch"),
                "files_changed": session.get("files_changed", []),
                "files_inspected": session.get("files_inspected", []),
                "tests_executed": tests_executed,
                "decisions": session.get("decisions", []),
                "structured_decisions": structured_decisions,
                "structured_claims": resolved_claims,
                "verified_facts": verified_facts,
                "regressions_addressed": session.get("regressions_addressed", []),
                "citations_used": session.get("citations_used", []),
                "context_used": session.get("context_used", False),
                "evidence_class": EVIDENCE_VALIDATED,
                "supersedes": supersedes_id,
                "supersedes_reason": redact_secrets(supersedes_reason or "") if supersedes_id else None,
                "superseded_by": None,
                "superseded_reason": None,
                "confidence": 1.0,
                "validation_report": report,
                "index_status": "pending",
            }


            # Step 3: Persist NEW checkpoint atomically
            chk_file = c_dir / f"{checkpoint_id}.json"
            atomic_write_json(chk_file, checkpoint_data)
            self._write_checkpoint_markdown(checkpoint_data)

            # Step 4: If superseding, update old checkpoint atomically
            if supersedes_id:
                old_chk_file = c_dir / f"{supersedes_id}.json"
                if is_checkpoint_id(project, supersedes_id) and old_chk_file.exists():
                    try:
                        old_data = json.loads(old_chk_file.read_text(encoding="utf-8"))
                        old_data["superseded_by"] = checkpoint_id
                        old_data["superseded_reason"] = redact_secrets(supersedes_reason or "Replaced by a new checkpoint")
                        old_data["evidence_class"] = EVIDENCE_SUPERSEDED
                        old_data["updated_at"] = datetime.now(timezone.utc).isoformat()
                        atomic_write_json(old_chk_file, old_data)
                        self._write_checkpoint_markdown(old_data)
                        self._index_checkpoint(project, old_data)
                    except Exception as exc:
                        emit_warning(f"Error updating old checkpoint {supersedes_id}: {exc}")
                else:
                    emit_warning(f"Checkpoint referenced for supersession {supersedes_id} not found")

            # Step 5: Index in the lexical index with transactional error handling
            try:
                if self._index_checkpoint(project, checkpoint_data):
                    checkpoint_data["index_status"] = "indexed"
                    atomic_write_json(chk_file, checkpoint_data)
            except Exception as exc:
                emit_warning(f"Failed to index checkpoint {checkpoint_id}: {exc}")
                checkpoint_data["index_status"] = "indexing_failed"
                checkpoint_data["index_error"] = str(exc)
                atomic_write_json(chk_file, checkpoint_data)

            # Step 6: Mark session as VALIDATED and link checkpoint_id
            session["status"] = STATUS_VALIDATED
            session["checkpoint_id"] = checkpoint_id
            self.save_session(session)

            checkpoint_data["is_current"] = True
            return session

    def abort_session(self, session_id: str, reason: str = "Aborted by agent") -> dict:
        """Abort a session under lock. An aborted session NEVER generates a checkpoint."""
        session = self.get_session(session_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")

        project = session["project"]
        lock_file = self._session_lock_file(project, session_id)
        with file_lock(lock_file):
            session = self.get_session(session_id)
            if not session:
                raise ValueError(f"Session {session_id} not found")
            session["status"] = STATUS_ABORTED
            session["abort_reason"] = redact_secrets(reason)
            session["updated_at"] = datetime.now(timezone.utc).isoformat()
            self.save_session(session)
            return session
