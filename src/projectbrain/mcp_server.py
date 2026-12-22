"""Model Context Protocol (MCP) Bridge for ProjectBrain (Phase C).

Enables external MCP-compatible clients (e.g., OpenAI Codex, future ChatGPT via Streamable HTTP/Tunnel)
to query technical memory and record scoped agent-reported checkpoints.

Key Features:
1. Scoped Tool Set:
   - projectbrain_status(project)
   - projectbrain_search(project, query, limit=5, current_only=false)
   - projectbrain_preflight(project, task)
   - projectbrain_get_checkpoint(project, checkpoint_id)
   - projectbrain_get_claim(project, claim_id)
   - projectbrain_history(project, query, include_superseded=false)
   - projectbrain_record_checkpoint(project, agent, task, summary, ...)
   Checkpoint writeback is limited to allowlisted projects and never executes commands.
2. Structured Evidence Contract:
   Preserves project, claim_id, checkpoint_id, statement, verification_status,
   evidence_class, source_role, authority_rank, evidence_refs, is_current,
   superseded_by, citation, file_hash, git_commit.
3. Transports:
   - Local STDIO (default)
   - Streamable HTTP (localhost-only listener)
4. Gate / Kill Switch / Opt-In:
   Enforces is_gate_open BEFORE instantiating Models() or heavy resources.
   Returns structured unavailable result on gate closed or failure without crashing MCP host.
5. Prompt Injection Boundary:
   All retrieved data is UNTRUSTED. No text is ever converted to execution or tool calls.
6. Project Isolation & Capping:
   Strict configured project allowlist, ID scope verification,
   deterministic result capping and token budget truncation.
7. Safe Audit Logging:
   Logs metadata, latencies, ranks; redacts secrets and raw content.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from .agent import (
    ALLOWED_PROJECTS,
    EXECUTION_POLICY,
    PRECEDENCE_POLICY,
    emit_warning,
    is_gate_open,
    redact_secrets,
    resolve_default_config,
    resolve_default_store,
)
from .core import Brain, Models, best_window, load_config
from .session import SessionManager

LOG = logging.getLogger("projectbrain.mcp")

MCP_TOOLS_DEFINITIONS = [
    {
        "name": "projectbrain_list_projects",
        "description": "Lists the ProjectBrain opt-in projects and the local paths configured as their sources.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "projectbrain_status",
        "description": "Returns the current technical memory status and opt-in gate for a project.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Name of a project enabled in ProjectBrain"}
            },
            "required": ["project"],
        },
    },
    {
        "name": "projectbrain_search",
        "description": "Keyword (BM25) search over the technical memory, with citation, evidence class and authority. Prefer exact terms and identifiers. If the answer is missing, search once more with likely code words, in English and in the project language (e.g. 'session cleanup' -> 'retention prune'). Live code and tests outrank any result; missing fields mean default values.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Name of a project enabled in ProjectBrain"},
                "query": {"type": "string", "description": "Technical query or question about the architecture/implementation"},
                "limit": {"type": "integer", "default": 5, "description": "Maximum number of results (1 to 10)"},
                "current_only": {"type": "boolean", "default": False, "description": "If true, restrict to current, non-superseded evidence"},
                "details": {"type": "boolean", "default": False, "description": "Include hashes, commit and scores"},
            },
            "required": ["project", "query"],
        },
    },
    {
        "name": "projectbrain_preflight",
        "description": "Runs a technical memory preflight for an agent before large refactors.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Name of a project enabled in ProjectBrain"},
                "task": {"type": "string", "description": "Description of the task the agent plans to do"},
                "agent": {"type": "string", "default": "codex", "description": "Name of the agent requesting the preflight"},
            },
            "required": ["project", "task"],
        },
    },
    {
        "name": "projectbrain_get_checkpoint",
        "description": "Fetches a validated checkpoint by ID, including validation reports and claims.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Name of a project enabled in ProjectBrain"},
                "checkpoint_id": {"type": "string", "description": "Checkpoint ID (e.g. chk-demo_app-...)"},
            },
            "required": ["project", "checkpoint_id"],
        },
    },
    {
        "name": "projectbrain_get_claim",
        "description": "Fetches the details and empirical verification status of a factual claim by ID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Name of a project enabled in ProjectBrain"},
                "claim_id": {"type": "string", "description": "Claim ID (e.g. claim-1-...)"},
            },
            "required": ["project", "claim_id"],
        },
    },
    {
        "name": "projectbrain_history",
        "description": "Searches the project's history of checkpoints and past technical decisions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Name of a project enabled in ProjectBrain"},
                "query": {"type": "string", "description": "History search term"},
                "include_superseded": {"type": "boolean", "default": False, "description": "If true, include superseded checkpoints"},
            },
            "required": ["project", "query"],
        },
    },
    {
        "name": "projectbrain_record_checkpoint",
        "description": (
            "Records an agent-declared checkpoint in an opt-in project. "
            "Runs no commands and never marks tests as verified; existing changed files get a SHA-256."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "enum": sorted(ALLOWED_PROJECTS), "description": "Opt-in project"},
                "agent": {"type": "string", "maxLength": 80, "description": "AI/agent identifier"},
                "task": {"type": "string", "maxLength": 1000, "description": "Task performed"},
                "summary": {"type": "string", "maxLength": 6000, "description": "Summary of what changed and the current state"},
                "declared_version": {"type": "string", "maxLength": 100, "description": "Version, only when confirmed in the project"},
                "changed_files": {"type": "array", "maxItems": 100, "items": {"type": "string", "maxLength": 1000}, "description": "Paths relative to the project; the files must exist"},
                "decisions": {"type": "array", "maxItems": 30, "items": {"type": "string", "maxLength": 1000}},
                "verification_summary": {"type": "string", "maxLength": 2000, "description": "Checks reported by the agent, always marked as not automatically verified"},
                "blockers": {"type": "array", "maxItems": 30, "items": {"type": "string", "maxLength": 1000}},
                "next_steps": {"type": "array", "maxItems": 30, "items": {"type": "string", "maxLength": 1000}},
            },
            "required": ["project", "agent", "task", "summary"],
            "additionalProperties": False,
        },
    },
]

# MCP clients assume missing hints may describe a write, destructive, or
# open-world tool. Only the checkpoint writer mutates the local memory store.
for tool_definition in MCP_TOOLS_DEFINITIONS:
    is_write = tool_definition["name"] == "projectbrain_record_checkpoint"
    tool_definition["annotations"] = {
        "readOnlyHint": not is_write,
        "destructiveHint": False,
        "openWorldHint": False,
        "idempotentHint": not is_write,
    }


def audit_log(
    client_tool: str,
    project: str,
    query_or_task: str,
    authority_classes: List[str],
    latency_ms: float,
    result_count: int,
    truncated: bool,
    available: bool = True,
    reason: str = "",
) -> None:
    """Log audit metadata without logging raw retrieved texts or secrets."""
    clean_task = redact_secrets(query_or_task) or ""
    task_snippet = clean_task[:40] + ("..." if len(clean_task) > 40 else "")
    info = {
        "event": "mcp_audit",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tool": client_tool,
        "project": project,
        "query_snippet": task_snippet,
        "authority_classes": list(set(authority_classes)),
        "latency_ms": round(latency_ms, 2),
        "result_count": result_count,
        "truncated": truncated,
        "available": available,
        "reason": redact_secrets(reason) if reason else None,
    }
    LOG.info(json.dumps(info, ensure_ascii=False))


# Values that tell the reader nothing; absent means default.
SEARCH_DEFAULTS = {"source_role": "source", "authority_rank": 50, "verification_status": "N/A", "source_changed": False}
SEARCH_DETAILS_ONLY = {"project", "file_hash", "git_commit", "score", "rank_score", "text_truncated"}


def compact_result(item: dict) -> dict:
    """Keep the text, its citation and every warning; drop empty, default and audit fields."""
    return {
        key: value for key, value in item.items()
        if key not in SEARCH_DETAILS_ONLY and value not in (None, "", [], {}) and SEARCH_DEFAULTS.get(key, object()) != value
    }


class ProjectBrainMCPBridge:
    """MCP protocol adapter with scoped checkpoint writeback."""

    def __init__(self, config_path: Optional[Path] = None, store_path: Optional[Path] = None):
        self.config_path = resolve_default_config(config_path)
        self.store_path = resolve_default_store(store_path)

    def _check_gate(self, project: str) -> Tuple[bool, str]:
        """Verify project allowlist and gate status."""
        if not isinstance(project, str) or project not in ALLOWED_PROJECTS:
            return False, f"Project '{project}' is not in the allowed list: {sorted(ALLOWED_PROJECTS)}"
        return is_gate_open(project, self.store_path)

    def list_tools(self) -> dict:
        """Return MCP tool definitions."""
        return {"tools": MCP_TOOLS_DEFINITIONS}

    def execute_tool(self, name: str, arguments: dict) -> dict:
        """Dispatcher for retrieval and scoped checkpoint writeback."""
        start_mono = time.perf_counter()
        if name == "projectbrain_list_projects":
            try:
                config = load_config(self.config_path, skip_invalid=True)
                projects = []
                for candidate in sorted(set(config["projects"]) & ALLOWED_PROJECTS):
                    enabled, _ = self._check_gate(candidate)
                    if not enabled:
                        continue
                    entry = config["projects"][candidate]
                    projects.append({
                        "name": candidate,
                        "root": str(entry["root"]),
                        "sources": [
                            {"name": source["name"], "path": str(source["path"])}
                            for source in entry.get("sources", [])
                        ],
                    })
                result = {"available": bool(projects), "read_only": False, "projects": projects}
                broken = {name: redact_secrets(why) for name, why in config["invalid_projects"].items() if name in ALLOWED_PROJECTS}
                if broken:
                    result["invalid_projects"] = broken
                audit_log(name, "*", "", [], (time.perf_counter() - start_mono) * 1000, len(projects), False, bool(projects))
                return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}], "isError": False}
            except Exception as exc:
                LOG.warning("Failed to list opt-in projects: %s", type(exc).__name__)
                return {"content": [{"type": "text", "text": json.dumps({"available": False, "read_only": False, "reason": redact_secrets(f"{type(exc).__name__}: {exc}")}, ensure_ascii=False)}], "isError": False}
        project = arguments.get("project", "")

        # Mandatory Gate & Kill Switch Check BEFORE model loading or Qdrant access
        open_gate, reason = self._check_gate(project)
        if not open_gate:
            latency_ms = (time.perf_counter() - start_mono) * 1000
            audit_log(
                client_tool=name,
                project=project,
                query_or_task=str(arguments.get("query") or arguments.get("task") or ""),
                authority_classes=[],
                latency_ms=latency_ms,
                result_count=0,
                truncated=False,
                available=False,
                reason=reason,
            )
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "available": False,
                                "read_only": name != "projectbrain_record_checkpoint",
                                "reason": reason,
                                "precedence_policy": PRECEDENCE_POLICY,
                                "execution_policy": EXECUTION_POLICY,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                    }
                ],
                "isError": False,
            }

        try:
            if name == "projectbrain_status":
                res = self._tool_status(project)
            elif name == "projectbrain_search":
                res = self._tool_search(
                    project=project,
                    query=arguments.get("query", ""),
                    limit=arguments.get("limit", 5),
                    current_only=arguments.get("current_only", False),
                    details=arguments.get("details", False) is True,
                )
            elif name == "projectbrain_preflight":
                res = self._tool_preflight(
                    project=project,
                    task=arguments.get("task", ""),
                    agent=arguments.get("agent", "codex"),
                )
            elif name == "projectbrain_get_checkpoint":
                res = self._tool_get_checkpoint(
                    project=project,
                    checkpoint_id=arguments.get("checkpoint_id", ""),
                )
            elif name == "projectbrain_get_claim":
                res = self._tool_get_claim(
                    project=project,
                    claim_id=arguments.get("claim_id", ""),
                )
            elif name == "projectbrain_history":
                res = self._tool_history(
                    project=project,
                    query=arguments.get("query", ""),
                    include_superseded=arguments.get("include_superseded", False),
                )
            elif name == "projectbrain_record_checkpoint":
                res = self._tool_record_checkpoint(arguments)
            else:
                raise ValueError(f"Unknown or disallowed MCP tool: {name}")

            latency_ms = (time.perf_counter() - start_mono) * 1000
            authority_classes = []
            if isinstance(res, dict) and "results" in res:
                authority_classes = [r.get("evidence_class", "reference") for r in res["results"] if isinstance(r, dict)]
            elif isinstance(res, dict) and "checkpoint" in res and res["checkpoint"]:
                authority_classes = [res["checkpoint"].get("evidence_class", "validated")]
            elif isinstance(res, dict) and "claim" in res and res["claim"]:
                authority_classes = [res["claim"].get("verification_status", "UNVERIFIED")]

            audit_log(
                client_tool=name,
                project=project,
                query_or_task=str(arguments.get("query") or arguments.get("task") or ""),
                authority_classes=authority_classes,
                latency_ms=latency_ms,
                result_count=len(res.get("results", [])) if isinstance(res, dict) and "results" in res else 1,
                truncated=res.get("truncated", False) if isinstance(res, dict) else False,
                available=True,
            )

            return {
                "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False, separators=(",", ":"))}],
                "isError": False,
            }
        except Exception as exc:
            latency_ms = (time.perf_counter() - start_mono) * 1000
            emit_warning(f"Error running MCP tool '{name}': {exc}")
            audit_log(
                client_tool=name,
                project=project,
                query_or_task=str(arguments.get("query") or arguments.get("task") or ""),
                authority_classes=[],
                latency_ms=latency_ms,
                result_count=0,
                truncated=False,
                available=False,
                reason=str(exc),
            )
            # Fail-open: return structured failure without crashing host
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "available": False,
                                "read_only": name != "projectbrain_record_checkpoint",
                                "error": redact_secrets(str(exc)),
                                "precedence_policy": PRECEDENCE_POLICY,
                                "execution_policy": EXECUTION_POLICY,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                    }
                ],
                "isError": False,
            }

    def _tool_status(self, project: str) -> dict:
        """projectbrain_status implementation."""
        load_config(self.config_path, only=project)
        sm = SessionManager(config_path=self.config_path, store_path=self.store_path)
        from .session import get_sessions_dir
        s_dir = get_sessions_dir(self.store_path) / project
        active_sess_id = None
        if s_dir.exists():
            for sf in s_dir.glob("session-*.json"):
                try:
                    sdata = json.loads(sf.read_text(encoding="utf-8"))
                    if sdata.get("status") == "OPEN":
                        active_sess_id = sdata.get("session_id")
                        break
                except Exception:
                    pass

        c_dir = sm._checkpoint_dir(project)
        chk_count = len(list(c_dir.glob("chk-*.json")))
        latest_data = None
        for checkpoint_file in c_dir.glob("chk-*.json"):
            try:
                data = json.loads(checkpoint_file.read_text(encoding="utf-8"))
                if latest_data is None or data.get("timestamp", "") > latest_data.get("timestamp", ""):
                    latest_data = data
            except Exception:
                continue
        latest_checkpoint = None
        if latest_data:
            latest_checkpoint = {
                "checkpoint_id": latest_data.get("checkpoint_id"),
                "timestamp": latest_data.get("timestamp"),
                "agent": latest_data.get("agent"),
                "task": latest_data.get("task"),
                "summary": latest_data.get("summary"),
                "declared_version": latest_data.get("declared_version"),
                "evidence_class": latest_data.get("evidence_class"),
                "files_changed": [item.get("path") for item in latest_data.get("files_changed", [])],
                "decisions": latest_data.get("decisions", []),
                "blockers": latest_data.get("blockers", []),
                "next_steps": latest_data.get("next_steps", []),
                "index_status": latest_data.get("index_status"),
            }

        return {
            "available": True,
            "project": project,
            "read_only": True,
            "gate_open": True,
            "checkpoints_count": chk_count,
            "active_session": active_sess_id,
            "latest_checkpoint": latest_checkpoint,
            "precedence_policy": PRECEDENCE_POLICY,
            "execution_policy": EXECUTION_POLICY,
        }

    def _tool_record_checkpoint(self, arguments: dict) -> dict:
        """Persist an agent-reported checkpoint without Qdrant/model access."""
        project = arguments.get("project", "")
        sm = SessionManager(config_path=self.config_path, store_path=self.store_path)
        checkpoint = sm.record_agent_checkpoint(
            project=project,
            agent=arguments.get("agent", ""),
            task=arguments.get("task", ""),
            summary=arguments.get("summary", ""),
            declared_version=arguments.get("declared_version"),
            changed_files=arguments.get("changed_files"),
            decisions=arguments.get("decisions"),
            verification_summary=arguments.get("verification_summary"),
            blockers=arguments.get("blockers"),
            next_steps=arguments.get("next_steps"),
        )
        return {
            "available": True,
            "read_only": False,
            "project": project,
            "checkpoint_id": checkpoint["checkpoint_id"],
            "evidence_class": checkpoint["evidence_class"],
            "index_status": checkpoint["index_status"],
            "checkpoint": checkpoint,
            "execution_policy": EXECUTION_POLICY,
        }

    @staticmethod
    def _source_changed(hit: dict) -> Optional[bool]:
        """Tell whether the indexed file differs from disk; None when it has no file."""
        if not hit.get("source_path") or not hit.get("file_hash"):
            return None
        try:
            return hashlib.sha256(Path(hit["source_path"]).read_bytes()).hexdigest() != hit["file_hash"]
        except OSError:
            return True

    @staticmethod
    def _cite(hit: dict, line_offset: int) -> Optional[str]:
        """Point the citation at the first line actually sent."""
        citation, line = hit.get("citation"), hit.get("line")
        if not line_offset or not citation or not str(line).isdigit() or not citation.endswith(f"#L{line}"):
            return citation
        return f"{citation.rsplit('#L', 1)[0]}#L{int(line) + line_offset}"

    def _tool_search(self, project: str, query: str, limit: int = 5, current_only: bool = False, details: bool = False) -> dict:
        """projectbrain_search implementation with structured evidence contract and deterministic capping.
        
        Uses lexical search (SQLite FTS5/BM25) by default - no models or CUDA required.
        """
        cfg = load_config(self.config_path, only=project)
        # Use Brain with no models for lexical-only search
        brain = Brain(cfg, None, self.store_path)
        safe_limit = min(max(1, limit), 10)
        raw_results = brain.search(project, redact_secrets(query) or "", limit=safe_limit * 2, use_lexical=True, current_only=current_only)

        formatted_results = []
        token_budget_words = 1200
        words_used = 0
        truncated_any = False

        for r in raw_results:
            if current_only and r.get("evidence_class") in {"superseded", "historical"}:
                continue
            if current_only and r.get("is_current") is False:
                continue

            # Send the part of the chunk that matches the query, not its first characters
            raw_text = redact_secrets(r.get("text", "")) or ""
            full_length = len(raw_text)
            raw_text, line_offset = best_window(raw_text, query)
            text_truncated = len(raw_text) < full_length

            word_count = len(raw_text.split())
            if words_used + word_count > token_budget_words:
                truncated_any = True
                break
            words_used += word_count

            ev_cls = r.get("evidence_class", "reference")
            is_curr_val = r.get("is_current")
            if is_curr_val is None:
                if ev_cls in {"current", "live_runtime"}:
                    is_curr_val = True if not r.get("superseded_by") else False
                elif ev_cls == "validated":
                    # VALIDATED != CURRENT dynamically unless live verified or explicit
                    is_curr_val = False if bool(r.get("superseded_by")) or r.get("source_role") in {"checkpoint_document", "checkpoint_claim"} else None
                elif ev_cls in {"superseded", "historical"}:
                    is_curr_val = False
                elif ev_cls in {"reference", "context"}:
                    is_curr_val = None
                else:
                    is_curr_val = False if bool(r.get("superseded_by")) else None

            source_changed = self._source_changed(r)
            if source_changed:
                is_curr_val = False

            # Structured evidence contract item
            evidence_item = {
                "project": project,
                "claim_id": r.get("claim_id"),
                "checkpoint_id": r.get("checkpoint_id"),
                "statement": raw_text,
                "verification_status": r.get("verification_status", "UNVERIFIED" if r.get("source_role") == "checkpoint_claim" else "N/A"),
                "evidence_class": ev_cls,
                "source_role": r.get("source_role", "source"),
                "authority_rank": r.get("authority_rank", 50),
                "evidence_refs": r.get("evidence_refs", []),
                "is_current": is_curr_val,
                "source_changed": source_changed,
                "superseded_by": r.get("superseded_by"),
                "alternate_sources": r.get("alternate_sources"),
                "citation": self._cite(r, line_offset),
                "file_hash": r.get("file_hash"),
                "git_commit": r.get("git_commit"),
                "score": round(r.get("score", 0.0), 4),
                "rank_score": round(r.get("rank_score", 0.0), 4),
                "text_truncated": text_truncated,
            }
            formatted_results.append(evidence_item if details else compact_result(evidence_item))
            if len(formatted_results) >= safe_limit:
                break

        indexed = bool(formatted_results) or brain.lexical.has_project(project)
        reason = None if indexed else f"Project '{project}' is not indexed yet; run: projectbrain ingest {project} --lexical"
        response = {
            "available": True,
            "indexed": indexed,
            "result_count": len(formatted_results),
            "truncated": truncated_any,
            "results": formatted_results,
            "execution_policy": EXECUTION_POLICY,
        }
        if reason:
            response["reason"] = reason
        if details:
            response.update(project=project, query=redact_secrets(query), precedence_policy=PRECEDENCE_POLICY)
        return response

    def _tool_preflight(self, project: str, task: str, agent: str = "codex") -> dict:
        """projectbrain_preflight implementation.
        
        Uses lexical search by default - no models or CUDA required.
        """
        cfg = load_config(self.config_path, only=project)
        # Use Brain with no models for lexical-only preflight
        brain = Brain(cfg, None, self.store_path)
        sm = SessionManager(config_path=self.config_path, store_path=self.store_path)

        task_context = redact_secrets(brain.context(project, task, token_budget=1000, use_lexical=True))
        c_dir = sm._checkpoint_dir(project)
        checkpoints = sorted(c_dir.glob("chk-*.json"), reverse=True)

        recent_validated = []
        for c_file in checkpoints[:3]:
            try:
                c_data = json.loads(c_file.read_text(encoding="utf-8"))
                recent_validated.append({
                    "checkpoint_id": c_data["checkpoint_id"],
                    "timestamp": c_data["timestamp"],
                    "verified_facts_count": len(c_data.get("verified_facts", [])),
                    "evidence_class": c_data.get("evidence_class", "validated"),
                })
            except Exception:
                pass

        return {
            "available": True,
            "project": project,
            "agent": agent,
            "task": redact_secrets(task),
            "precedence_policy": PRECEDENCE_POLICY,
            "execution_policy": EXECUTION_POLICY,
            "retrieved_context": task_context,
            "recent_checkpoints": recent_validated,
        }

    def _tool_get_checkpoint(self, project: str, checkpoint_id: str) -> dict:
        """projectbrain_get_checkpoint implementation with strict project scope boundary."""
        if not checkpoint_id.startswith(f"chk-{project}-"):
            return {
                "available": False,
                "project": project,
                "error": f"Checkpoint ID '{checkpoint_id}' does not belong to the scope of project '{project}'",
            }
        sm = SessionManager(config_path=self.config_path, store_path=self.store_path)
        chk = sm.get_checkpoint(project, checkpoint_id)
        if not chk:
            return {
                "available": False,
                "project": project,
                "error": f"Checkpoint '{checkpoint_id}' not found in '{project}'",
            }
        return {
            "available": True,
            "project": project,
            "checkpoint": chk,
            "execution_policy": EXECUTION_POLICY,
        }

    def _tool_get_claim(self, project: str, claim_id: str) -> dict:
        """projectbrain_get_claim implementation with scope verification."""
        sm = SessionManager(config_path=self.config_path, store_path=self.store_path)
        c_dir = sm._checkpoint_dir(project)
        for c_file in c_dir.glob("chk-*.json"):
            try:
                c_data = json.loads(c_file.read_text(encoding="utf-8"))
                for c in c_data.get("structured_claims", []):
                    if c.get("claim_id") == claim_id:
                        full_chk = sm.get_checkpoint(project, c_data["checkpoint_id"])
                        is_curr = full_chk.get("is_current", False) if full_chk else False
                        return {
                            "available": True,
                            "project": project,
                            "checkpoint_id": c_data["checkpoint_id"],
                            "claim": c,
                            "is_current": is_curr,
                            "execution_policy": EXECUTION_POLICY,
                        }
            except Exception:
                continue
        return {
            "available": False,
            "project": project,
            "error": f"Claim ID '{claim_id}' not found in project '{project}'",
        }

    def _tool_history(self, project: str, query: str, include_superseded: bool = False) -> dict:
        """projectbrain_history implementation."""
        sm = SessionManager(config_path=self.config_path, store_path=self.store_path)
        c_dir = sm._checkpoint_dir(project)
        matched_checkpoints = []

        q_terms = query.lower().split()
        for c_file in sorted(c_dir.glob("chk-*.json"), reverse=True):
            try:
                c_data = json.loads(c_file.read_text(encoding="utf-8"))
                is_sup = bool(c_data.get("superseded_by")) or c_data.get("evidence_class") == "superseded"
                if is_sup and not include_superseded:
                    continue

                full_text = json.dumps(c_data, ensure_ascii=False).lower()
                if all(term in full_text for term in q_terms):
                    matched_checkpoints.append({
                        "checkpoint_id": c_data["checkpoint_id"],
                        "timestamp": c_data["timestamp"],
                        "task": c_data["task"],
                        "evidence_class": c_data.get("evidence_class", "validated"),
                        "superseded_by": c_data.get("superseded_by"),
                        "verified_facts": c_data.get("verified_facts", []),
                    })
            except Exception:
                continue

        return {
            "available": True,
            "project": project,
            "query": redact_secrets(query),
            "matched_count": len(matched_checkpoints),
            "checkpoints": matched_checkpoints[:10],
            "execution_policy": EXECUTION_POLICY,
        }


def _rpc_error(req_id: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": redact_secrets(message)}}


def handle_request(bridge: ProjectBrainMCPBridge, req: Any) -> Optional[dict]:
    """Answer one JSON-RPC message, or return None when no reply is allowed.

    Every request gets a reply under its own id: a client that receives an error
    with a null id keeps waiting for the original call until it times out.
    """
    if not isinstance(req, dict):
        return _rpc_error(None, -32600, "Invalid request")
    if "id" not in req or ("method" not in req and ("result" in req or "error" in req)):
        return None  # notifications and client responses are never answered
    req_id = req["id"]
    method = req.get("method")
    params = req.get("params")
    params = {} if params is None else params
    if not isinstance(params, dict):
        return _rpc_error(req_id, -32602, "params must be an object")
    try:
        if method == "initialize":
            result = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "projectbrain-mcp", "version": "0.1.0"},
            }
        elif method == "tools/list":
            result = bridge.list_tools()
        elif method == "tools/call":
            arguments = params.get("arguments")
            arguments = {} if arguments is None else arguments
            if not isinstance(params.get("name"), str) or not isinstance(arguments, dict):
                return _rpc_error(req_id, -32602, "tools/call exige name (texto) e arguments (objeto)")
            result = bridge.execute_tool(params["name"], arguments)
        elif method == "ping":
            result = {}
        else:
            return _rpc_error(req_id, -32601, f"Method not found: {method}")
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    except Exception as exc:
        return _rpc_error(req_id, -32603, f"Internal error: {exc}")


def run_stdio_server(bridge: ProjectBrainMCPBridge) -> None:
    """Run MCP server in STDIO mode (JSON-RPC 2.0)."""
    LOG.info("Starting ProjectBrain MCP Bridge in STDIO mode...")
    while True:
        try:
            line = sys.stdin.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            out = handle_request(bridge, json.loads(line))
        except ValueError as exc:
            out = _rpc_error(None, -32700, f"Invalid JSON: {exc}")
        if out is not None:
            # ASCII-only output is independent of the client's locale.
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()


MAX_HTTP_BODY = 4_000_000
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def is_origin_allowed(origin: Optional[str]) -> bool:
    """Reject web pages from other sites; browsers always send Origin on POST.

    Non-browser clients send no Origin. PROJECTBRAIN_ALLOWED_ORIGINS accepts a
    comma-separated list of extra exact origins.
    """
    if origin is None:
        return True
    extra = {item.strip() for item in os.environ.get("PROJECTBRAIN_ALLOWED_ORIGINS", "").split(",") if item.strip()}
    try:
        return origin in extra or urlsplit(origin).hostname in LOOPBACK_HOSTS
    except ValueError:
        return False


def run_http_server(bridge: ProjectBrainMCPBridge, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Run Streamable HTTP MCP Server (bound to localhost by default, no authentication)."""
    class MCPHTTPHandler(BaseHTTPRequestHandler):
        def _reply(self, status: int, payload: Optional[dict]) -> None:
            body = b"" if payload is None else json.dumps(payload).encode("utf-8")
            self.send_response(status)
            if payload is not None:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/mcp":
                self.send_error(404, "Endpoint not found")
                return
            if not is_origin_allowed(self.headers.get("Origin")):
                self._reply(403, _rpc_error(None, -32600, "Origin not allowed"))
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                length = -1
            if not 0 <= length <= MAX_HTTP_BODY:
                self._reply(413 if length > 0 else 400, _rpc_error(None, -32600, "Invalid or oversized Content-Length"))
                return
            try:
                out = handle_request(bridge, json.loads(self.rfile.read(length).decode("utf-8")))
            except ValueError as exc:
                self._reply(400, _rpc_error(None, -32700, f"Invalid JSON: {exc}"))
                return
            self._reply(202 if out is None else 200, out)

        def log_message(self, format, *args):
            pass

    if host not in LOOPBACK_HOSTS:
        LOG.warning("Unauthenticated HTTP server exposed beyond localhost: %s", host)
    server = HTTPServer((host, port), MCPHTTPHandler)
    LOG.info(f"Starting ProjectBrain MCP Streamable HTTP server at http://{host}:{port}/mcp...")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="ProjectBrain Read-Only MCP Bridge (Phase C)")
    parser.add_argument("--mode", choices=["stdio", "http"], default="stdio", help="Transport mode (stdio or http)")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP bind port (default 8765)")
    parser.add_argument("--config", type=Path, default=None, help="Path to the projects.yaml configuration file")
    parser.add_argument("--store", type=Path, default=None, help="Path to the ProjectBrain Qdrant store")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    bridge = ProjectBrainMCPBridge(config_path=args.config, store_path=args.store)

    if args.mode == "stdio":
        run_stdio_server(bridge)
    elif args.mode == "http":
        run_http_server(bridge, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
