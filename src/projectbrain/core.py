"""Local, project-isolated retrieval. No generative model judges success."""
from __future__ import annotations

import contextlib
import hashlib
import fnmatch
import json
import math
import logging
import os
import re
import sqlite3
import subprocess
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple, Optional, List, Dict, Any

import yaml

LOG = logging.getLogger(__name__)
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMBED_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
RERANK_MODEL = "Qwen/Qwen3-Reranker-0.6B"
RERANK_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
INDEX_SCHEMA_VERSION = 3
ALLOWED = {".md", ".markdown", ".txt", ".rst", ".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java", ".kt", ".kts", ".gradle", ".c", ".h", ".cpp", ".hpp", ".sh", ".yaml", ".yml", ".toml", ".json", ".sql"}
DENY_DIR = {".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules", "build", "dist", "target", "__pycache__", ".next", ".cache", "coverage", ".pytest_cache", "secrets", "credentials", "captures", "private"}
DENY_NAME = re.compile(r"(^\.env($|\.)|(^|[._-])(secrets?|tokens?|credentials?|passwords?|passwd|private[._-]?keys?|api[._-]?keys?)([._-]|$)|\.(pem|key|p12|pfx|crt|pcap|pcapng|mp4|mov|avi|mkv|zip|tar|gz|db|sqlite|png|jpg|jpeg|gif|webp|pdf)$)", re.I)
SENSITIVE = re.compile(r"(?i)(-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----|(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|aws[_-]?(?:access[_-]?key[_-]?id|secret[_-]?access[_-]?key)|secret|password|passwd)\s*[:=]\s*['\"]?[^\s'\"]{8,}|\b(?:ghp|github_pat|sk|hf)_[A-Za-z0-9_-]{20,}\b|(?-i:\bsk-(?:proj|ant|svcacct|or)-[A-Za-z0-9_-]{20,}|\bsk-[A-Za-z0-9]{32,}|\bgh[opsur]_[A-Za-z0-9]{20,}|\bAIza[0-9A-Za-z_-]{35}|\bxox[abeoprs]-[A-Za-z0-9-]{16,})|\bAKIA[0-9A-Z]{16}\b|\bBearer\s+[A-Za-z0-9._-]{20,}\b)")

CODE_SUFFIXES = {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java", ".kt", ".kts", ".gradle", ".c", ".h", ".cpp", ".hpp"}
# Groovy calls need no "=": storePassword "literal"
_GRADLE_SECRET = re.compile(r"""(?i)(?:password|passwd|secret|token|api_?key)\w*[ \t(]+['"][^'"$\n]{4,}['"]""")
_SECRET_WORD = r"(?:secrets?|tokens?|credentials?|passwords?|passwd|private[._-]?keys?|api[._-]?keys?)"
_ONLY_SECRET_WORD = re.compile(rf"{_SECRET_WORD}(?:[._-](?:prod|production|dev|staging|local|test))?", re.I)
# Unquoted values that only point at a secret held elsewhere.
_PLACEHOLDER_VALUE = re.compile(r"\$\{[A-Za-z_]\w*\}|\$\{\{[^}\n]*\}\}|<[A-Za-z_][\w -]*>")
_CODE_REFERENCE = re.compile(r"(?:await\s+)?[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\s*[(\[]|(?:os|process|self|this|settings|config|cfg|args|env)\.[A-Za-z_]")
_ASSIGNED_VALUE = re.compile(r"[:=]\s*(['\"]?)")


def contains_secret(text: str, suffix: str = "") -> bool:
    """True when text holds a literal secret, not just code that reads one.

    `password = os.environ["DB_PASSWORD"]` in a source file and
    `password: ${DB_PASSWORD}` anywhere are references. Quoted values, known key
    formats and private keys always count.
    """
    if suffix.lower() in {".gradle", ".kts"} and _GRADLE_SECRET.search(text):
        return True
    for match in SENSITIVE.finditer(text):
        found = match.group()
        assigned = _ASSIGNED_VALUE.search(found)
        if not assigned or found.startswith("-----") or re.match(r"(?i)bearer\s", found):
            return True
        start = match.start() + assigned.end()
        value = text[start:start + 300]
        if _PLACEHOLDER_VALUE.match(value) and SENSITIVE.search(found[assigned.end():]) is None:
            continue
        if not assigned.group(1) and suffix.lower() in CODE_SUFFIXES and _CODE_REFERENCE.match(value):
            # The rest of the line may still carry a literal, e.g. getenv("X", "literal").
            line = value.split("\n", 1)[0]
            if not re.search(r"""(?i)(?:get|getenv)\([^)]*,\s*['"][^'"]{8,}['"]""", line):
                continue
        return True
    return False


def is_denied_name(name: str) -> bool:
    """Deny secret-like names, but keep code that merely handles secrets (token_utils.py)."""
    if not DENY_NAME.search(name):
        return False
    path = Path(name)
    if path.suffix.lower() not in CODE_SUFFIXES or name.startswith("."):
        return True
    return _ONLY_SECRET_WORD.fullmatch(path.stem) is not None


# English and Portuguese words that carry no topic (search supports both); ignored when a question is relaxed to "any term".
LEXICAL_STOPWORDS = frozenset(
    "a o as os e é ou um uma uns umas de do da dos das em no na nos nas por para pra com sem sobre que qual quais "
    "como quando onde quem foi foram ser são está estão tem ao aos à às se seu sua este esta esse essa isso "
    "the an of to in on at for with from and or is are was were be what which how when where who does do did this that it".split()
)
HISTORICAL_TERMS = frozenset("historico histórico historica histórica antigo antiga anterior old legacy history previous".split())
LEXICAL_EVIDENCE_WEIGHT = {"current": 1.25, "validated": 1.15, "planned": 0.8, "unverified": 0.8, "historical": 0.6, "superseded": 0.5}


def checkpoints_base(store_path: Path) -> Path:
    """Checkpoint directory for a store; must match session.get_checkpoints_dir."""
    return (store_path.parent if store_path.name == "qdrant" else store_path) / "checkpoints"


def load_config(path: Path, *, only: str | None = None, skip_invalid: bool = False) -> dict:
    """Load and strictly validate projects.yaml.

    With ``only``, read-only callers get just that project: the other entries are
    left out of the result and are not path-validated, so one stale path elsewhere
    cannot break them. The requested project is validated exactly as in strict mode.
    With ``skip_invalid``, broken projects are left out and explained under
    ``invalid_projects``, so the healthy ones keep working.
    Sync/ingest paths must keep calling this without either option.
    """
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict) or not isinstance(data.get("projects"), dict):
        raise ValueError("Configuration requires a 'projects' map")
    if only is not None:
        if only not in data["projects"]:
            raise ValueError(f"Project '{only}' is not configured in projects.yaml")
        data["projects"] = {only: data["projects"][only]}
    if skip_invalid:
        valid, invalid = {}, {}
        for name in data["projects"]:
            try:
                valid[name] = load_config(path, only=name)["projects"][name]
            except (ValueError, OSError, KeyError, TypeError) as exc:
                invalid[str(name)] = f"{type(exc).__name__}: {exc}"
                LOG.warning("Project %s ignored: %s", name, exc)
        data["projects"], data["invalid_projects"] = valid, invalid
        return data
    for name, cfg in data["projects"].items():
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or not isinstance(cfg, dict) or not cfg.get("root"):
            raise ValueError(f"Invalid project: {name}")
        original_root = Path(cfg["root"]).expanduser()
        if original_root.is_symlink():
            raise ValueError(f"Symlinked root not allowed: {original_root}")
        root = original_root.resolve(strict=True)
        if not root.is_dir():
            raise ValueError(f"Root is not a directory: {root}")
        cfg["root"] = root
        integration_queries = cfg.get("integration_queries", {})
        if not isinstance(integration_queries, dict) or any(key not in {"project_state", "decisions", "architecture", "validated_checkpoints", "known_regressions"} or not isinstance(value, str) or not value.strip() for key, value in integration_queries.items()):
            raise ValueError(f"Invalid integration_queries: {name}")
        if not isinstance(cfg.get("respect_gitignore", False), bool):
            raise ValueError(f"respect_gitignore must be true or false: {name}")
        test_commands = cfg.get("test_commands", [])
        if not isinstance(test_commands, list) or any(not isinstance(item, str) or not item.strip() for item in test_commands):
            raise ValueError(f"Invalid test_commands: {name}")
        sources = cfg.get("sources")
        if sources is not None:
            if not isinstance(sources, list) or not sources:
                raise ValueError(f"Invalid sources: {name}")
            labels = set()
            for item in sources:
                if not isinstance(item, dict) or not re.fullmatch(r"[a-zA-Z0-9_-]+", str(item.get("name", ""))):
                    raise ValueError(f"Source has no safe name: {name}")
                if item["name"] in labels:
                    raise ValueError(f"Duplicate source: {item['name']}")
                labels.add(item["name"])
                original_source = Path(item["path"]).expanduser()
                if original_source.is_symlink():
                    raise ValueError(f"Symlinked source not allowed: {original_source}")
                item["path"] = original_source.resolve(strict=True)
                if not isinstance(item.get("include", ["*"]), list):
                    raise ValueError("include must be a list of globs")
                if item.get("evidence_class", "reference") not in {"current", "validated", "historical", "planned", "generated", "reference", "superseded"}:
                    raise ValueError("invalid evidence_class")
                overrides = item.get("evidence_overrides", {})
                if not isinstance(overrides, dict) or any(not isinstance(pattern, str) or evidence not in {"current", "validated", "historical", "planned", "generated", "reference", "superseded"} for pattern, evidence in overrides.items()):
                    raise ValueError("invalid evidence_overrides")
    return data


def git_visible_files(root: Path) -> set[str] | None:
    """Files under root that Git tracks or would track; None outside a repository.

    A repository that Git cannot read is an error: indexing everything instead
    could expose files the user chose to ignore.
    """
    folder = root if root.is_dir() else root.parent
    if not any((parent / ".git").exists() for parent in (folder, *folder.parents)):
        return None
    env = {key: value for key, value in os.environ.items() if key not in {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"}}
    try:
        listed = subprocess.run(
            ["git", "-c", "core.fsmonitor=false", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=folder, env=env, capture_output=True, check=True, timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise OSError(f"Git could not list the files of {folder}: {exc}") from exc
    return {os.fsdecode(name) for name in listed.split(b"\0") if name}


def candidates(root: Path, include: list[str] | None = None, gitignore: bool = False):
    patterns = include or ["*"]
    visible = git_visible_files(root) if gitignore else None

    def wanted(path):
        relative = path.relative_to(root).as_posix() if root.is_dir() else path.name
        if visible is not None and relative not in visible:
            return False
        return any(fnmatch.fnmatch(relative, pattern) for pattern in patterns)

    def safe_file(path):
        name = path.name
        if name.startswith(".") or name in {"id_rsa", "id_ed25519", "id_ecdsa"} or path.is_symlink() or path.suffix.lower() not in ALLOWED or not wanted(path):
            return
        if is_denied_name(name):
            LOG.warning("Skipped for its secret-like name: %s", path)
            return
        try:
            if path.stat().st_size > 2_000_000:
                return
            raw = path.read_bytes()
            if b"\0" in raw or contains_secret(raw.decode("utf-8"), path.suffix):
                LOG.warning("Skipped for sensitive content: %s", path)
                return
            yield path, raw.decode("utf-8")
        except UnicodeError as exc:
            LOG.warning("Skipped for invalid UTF-8: %s: %s", path, exc)
        except OSError as exc:
            raise OSError(f"Failed to read {path}; index kept for a later retry") from exc

    if root.is_file():
        yield from safe_file(root)
        return

    def scan_error(exc):
        raise exc

    for base, dirs, files in os.walk(root, followlinks=False, onerror=scan_error):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in DENY_DIR and not DENY_NAME.search(d) and not (Path(base) / d).is_symlink())
        for name in sorted(files):
            path = Path(base) / name
            yield from safe_file(path)


def chunks(text: str, max_chars: int = 1200, overlap: int = 150, code: bool = False):
    """Preserve Markdown headings and code blocks; split oversized spans on lines."""
    overlap = min(overlap, max_chars // 2)  # a non-positive step would crash or drop text
    if code:
        lines = text.splitlines(keepends=True)
        starts = [i for i, line in enumerate(lines) if re.match(r"^(?:async )?def \w+|^class \w+", line)]
        if starts:
            boundaries = [0] + [i for i in starts if i != 0] + [len(lines)]
            result = []
            for first, end in zip(boundaries, boundaries[1:]):
                section = "".join(lines[first:end])
                header = lines[first].strip() if first in starts else ""
                reserve = len(header) + 1 if header else 0
                for local_line, part in chunks(section, max_chars=max(100, max_chars - reserve), overlap=overlap):
                    if header and not part.startswith(header):
                        part = header + "\n" + part
                    result.append((first + local_line, part))
            return result
    lines = text.splitlines(keepends=True)
    blocks, current, start = [], [], 1
    for n, line in enumerate(lines, 1):
        boundary = bool(re.match(r"^#{1,6} \S", line) or (not line.strip() and current))
        if boundary and current:
            blocks.append((start, "".join(current)))
            current, start = [], n
        current.append(line)
    if current:
        blocks.append((start, "".join(current)))
    result, buf, first = [], "", 1
    for line_no, block in blocks:
        if len(buf) + len(block) > max_chars and buf:
            result.append((first, buf.strip()))
            buf = buf[-overlap:] if overlap else ""
            first = line_no
        if len(block) > max_chars:
            for offset in range(0, len(block), max_chars - overlap):
                piece = block[offset:offset + max_chars].strip()
                if piece:
                    result.append((line_no + block[:offset].count("\n"), piece))
            buf = ""
        else:
            if not buf:
                first = line_no
            buf += block
    if buf.strip():
        result.append((first, buf.strip()))
    return result


CODE_CHUNK_VERSION = 2  # raise when split_code changes, so indexed code is split again
CODE_CHUNK_CHARS = 700
_CODE_LANGUAGES = {
    ".rs": "rust", ".ts": "script", ".tsx": "script", ".js": "script", ".jsx": "script",
    ".go": "other", ".java": "other", ".kt": "other",
}
_DECLARATION = {
    "rust": re.compile(
        r"""^ {0,8}(?:pub(?:\([^)]*\))? +)?(?:default +|async +|unsafe +|const +(?=fn|unsafe|async|extern)|extern +"[^"]*" +)*"""
        r"""(?:fn|struct|enum|union|trait|impl|mod|macro_rules!)(?=\W)"""),
    "script": re.compile(
        r"""^(?:export +)?(?:default +)?(?:declare +|abstract +|async +)*(?:(?:function|class|interface|enum)\b|type +\w+"""
        r"""|(?:const|let) +\w+[^=\n]*= *(?:async\b|function\b|\(|memo\(|forwardRef|useCallback))"""),
    "other": re.compile(
        r"""^(?: {0,8}|\t{0,2})(?:func +[\w(]|(?:(?:public|private|protected|internal|static|final|open|override|suspend|abstract|data|sealed|synchronized) +)*"""
        r"""(?:class|interface|enum|record|object|fun)\b|(?:(?:public|private|protected|static|final|synchronized|abstract) +)+[\w<>\[\], ?.]+\()"""),
}
_LEADING_NOTE = re.compile(r"^\s*(?:///|//|#!?\[|/\*|\*|@\w)")
_CONTAINER = re.compile(r"\b(?:impl|trait|class|object|interface|mod)\b")


def split_code(text: str, suffix: str, max_chars: int = CODE_CHUNK_CHARS, overlap: int = 80):
    """Split brace languages at declarations, keeping comments with their function.

    Small neighbours share a chunk. Every later part of a long function repeats its
    signature, and methods repeat the line of the impl or class that holds them.
    """
    pattern = _DECLARATION[_CODE_LANGUAGES[suffix]]
    lines = text.splitlines(keepends=True)
    sections, parents = [], []
    for index, line in enumerate(lines):
        if not pattern.match(line):
            continue
        indent = len(line) - len(line.lstrip())
        signature = line.strip().rstrip("{").strip()[:200]
        while parents and parents[-1][0] >= indent:
            parents.pop()
        header = [name for _, name in parents]
        if line.rstrip().endswith("{") and _CONTAINER.search(signature):
            parents.append((indent, signature))
        floor = sections[-1][0] + 1 if sections else 0
        while index > floor and _LEADING_NOTE.match(lines[index - 1]):
            index -= 1
        sections.append((index, header, signature))
    if not sections:
        return chunks(text)
    if sections[0][0] > 0:
        sections.insert(0, (0, [], ""))

    result, pending, first, context = [], "", 0, []

    def emit(line_index, header, body):
        if body.strip():
            result.append((line_index + 1, "\n".join([*header, body.strip("\n")])))

    for (start, header, signature), end in zip(sections, [s[0] for s in sections[1:]] + [len(lines)]):
        section = "".join(lines[start:end])
        if pending and (len(pending) + len(section) > max_chars or header != context):
            emit(first, context, pending)
            pending = ""
        if len(section) <= max_chars:
            if not pending:
                first, context = start, header
            pending += section
            continue
        full_header = [*header, signature] if signature else header
        room = max(200, max_chars - sum(len(name) + 1 for name in full_header))
        part, part_start = [], start
        for number in range(start, end):
            for offset in range(0, len(lines[number]), room):
                piece = lines[number][offset:offset + room]
                if part and sum(map(len, part)) + len(piece) > room:
                    emit(part_start, header if part_start == start else full_header, "".join(part))
                    kept = []
                    while part and len(part[-1]) + sum(map(len, kept)) <= overlap:
                        kept.insert(0, part.pop())
                    part, part_start = kept, number - len(kept)
                part.append(piece)
        emit(part_start, header if part_start == start else full_header, "".join(part))
    if pending:
        emit(first, context, pending)
    return result


def split_source(path: Path, text: str):
    """Pick the splitter for a file."""
    suffix = path.suffix.lower()
    if suffix in _CODE_LANGUAGES:
        return split_code(text, suffix)
    return chunks(text, code=suffix == ".py")


def commit(root: Path):
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=2, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


class Models:
    min_score = 4.0
    def __init__(self, device=None):
        import torch
        from sentence_transformers import SentenceTransformer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.embedder = SentenceTransformer(EMBED_MODEL, device=self.device, revision=EMBED_REVISION)
        except RuntimeError as exc:
            if self.device != "cuda" or "out of memory" not in str(exc).lower():
                raise
            LOG.warning("CUDA out of memory; switching to CPU")
            torch.cuda.empty_cache()
            self.device = "cpu"
            self.embedder = SentenceTransformer(EMBED_MODEL, device="cpu", revision=EMBED_REVISION)
        self._reranker = None

    @property
    def reranker(self):
        """Load the second model only for searches that rerank."""
        if self._reranker is None:
            import torch
            from sentence_transformers import CrossEncoder
            try:
                self._reranker = CrossEncoder(RERANK_MODEL, device=self.device, revision=RERANK_REVISION)
            except RuntimeError as exc:
                if self.device != "cuda" or "out of memory" not in str(exc).lower():
                    raise
                LOG.warning("CUDA out of memory; reranker running on CPU")
                torch.cuda.empty_cache()
                self._reranker = CrossEncoder(RERANK_MODEL, device="cpu", revision=RERANK_REVISION)
        return self._reranker

    def encode(self, texts):
        return self.embedder.encode(texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False).tolist()

    def rerank(self, query, texts):
        return self.reranker.predict([(query, t) for t in texts]).tolist()


SNIPPET_CHARS = 700


def _fold(value: str) -> str:
    value = unicodedata.normalize("NFKD", value)
    return "".join(char for char in value if not unicodedata.combining(char)).lower()


def best_window(text: str, query: str, limit: int = SNIPPET_CHARS) -> Tuple[str, int]:
    """Return the run of whole lines that best matches the query, and its line offset.

    Cutting a chunk at its first characters often drops the very line that matched.
    Terms are compared by their first letters, a cheap way to match word variants.
    """
    if len(text) <= limit:
        return text, 0
    stems = {word[:6] for word in re.findall(r"\w+", _fold(query)) if len(word) > 2 and word not in LEXICAL_STOPWORDS}
    lines = text.splitlines(keepends=True)
    best = (-1.0, 0, 1)
    for start in range(len(lines)):
        end, size = start + 1, len(lines[start])
        while end < len(lines) and size + len(lines[end]) <= limit:
            size += len(lines[end])
            end += 1
        body = _fold("".join(lines[start:end]))
        score = sum(1 + 0.1 * min(body.count(stem), 3) for stem in stems if stem in body)
        if score > best[0]:
            best = (score, start, end)
        if end == len(lines):
            break
    _, start, end = best
    window = "".join(lines[start:end])
    if len(window) > limit:  # one very long line
        folded = _fold(window)
        found = [folded.find(stem) for stem in stems if stem in folded]
        left = max(0, min(min(found, default=0) - limit // 4, len(window) - limit))
        window = window[left:left + limit]
    return window.strip("\n"), start


class LexicalIndex:
    """Lightweight lexical search using SQLite FTS5/BM25.
    
    Does not load PyTorch, sentence-transformers, Qdrant, or any embedding models.
    Indexes text from checkpoints and project sources for fast keyword search.
    """
    
    def __init__(self, store_path: Path):
        self.store_path = store_path
        self.db_path = store_path.parent / "lexical.db"
        self._init_db()
    
    def _init_db(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS lexical_index USING fts5(
                project, source, text, evidence_class, source_role, authority_rank,
                file_hash, git_commit, line, type, status, checkpoint_id, claim_id, source_path,
                tokenize='porter unicode61'
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS lexical_meta (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        conn.commit()
        conn.close()
    
    def index_document(self, project: str, source: str, text: str, evidence_class: str,
                       source_role: str, authority_rank: int, file_hash: str,
                       git_commit: str, line: int, doc_type: str, status: str,
                       checkpoint_id: str = None, claim_id: str = None, source_path: str = None):
        """Index a single document chunk."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            INSERT INTO lexical_index 
            (project, source, text, evidence_class, source_role, authority_rank,
             file_hash, git_commit, line, type, status, checkpoint_id, claim_id, source_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (project, source, text, evidence_class, source_role, authority_rank,
              file_hash, git_commit or "", line, doc_type, status,
              checkpoint_id or "", claim_id or "", source_path or ""))
        conn.commit()
        conn.close()
    
    def get_meta(self, key: str) -> str | None:
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn:
            row = conn.execute("SELECT value FROM lexical_meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str):
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("INSERT OR REPLACE INTO lexical_meta (key, value) VALUES (?, ?)", (key, value))

    def has_project(self, project: str) -> bool:
        conn = sqlite3.connect(self.db_path)
        try:
            return conn.execute("SELECT 1 FROM lexical_index WHERE project = ? LIMIT 1", (project,)).fetchone() is not None
        finally:
            conn.close()

    def replace_source(self, project: str, source: str, rows: List[tuple]):
        """Swap every chunk of one source in a single transaction.

        An interrupted sync must not leave half a file under its final hash,
        because the next run would then consider it unchanged.
        """
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                "DELETE FROM lexical_index WHERE project = ? AND source = ? AND source_role NOT IN ('checkpoint_document', 'checkpoint_claim')",
                (project, source),
            )
            conn.executemany("""
                INSERT INTO lexical_index
                (project, source, text, evidence_class, source_role, authority_rank,
                 file_hash, git_commit, line, type, status, checkpoint_id, claim_id, source_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, rows)

    def index_checkpoint(self, project: str, checkpoint: dict):
        """Index a checkpoint's markdown and claims. Idempotent - won't duplicate existing entries."""
        c_dir = checkpoints_base(self.store_path) / project
        checkpoint_id = checkpoint.get("checkpoint_id") or ""
        superseded = bool(checkpoint.get("superseded_by")) or checkpoint.get("evidence_class") == "superseded"

        # Skip when already indexed, unless the checkpoint was superseded since.
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn, conn:
            indexed = {row[0] for row in conn.execute(
                "SELECT DISTINCT evidence_class FROM lexical_index WHERE project = ? AND checkpoint_id = ?",
                (project, checkpoint_id),
            )}
            if indexed and (not superseded or indexed == {"superseded"}):
                return
            conn.execute("DELETE FROM lexical_index WHERE project = ? AND checkpoint_id = ?", (project, checkpoint_id))

        md_file = c_dir / f"{checkpoint_id}.md"
        if md_file.exists():
            content = md_file.read_text(encoding="utf-8")
            self.index_document(
                project=project,
                source=f"checkpoints/{checkpoint_id}.md",
                text=content,
                evidence_class="superseded" if superseded else checkpoint.get("evidence_class", "validated"),
                source_role="checkpoint_document",
                authority_rank=60,
                file_hash=hashlib.sha256(content.encode()).hexdigest(),
                git_commit=checkpoint.get("git_head", "") or "",
                line=1,
                doc_type="md",
                status="active",
                checkpoint_id=checkpoint_id,
                source_path=str(md_file.resolve()),
            )
        
        # Index individual claims
        for claim in checkpoint.get("structured_claims", []):
            claim_id = claim.get("claim_id")
            if not claim_id:
                continue
            stmt = claim.get("statement", "")
            if not stmt:
                continue
            self.index_document(
                project=project,
                source=f"checkpoints/{checkpoint_id}/{claim_id}",
                text=stmt,
                evidence_class="superseded" if superseded else "validated" if claim.get("verification_status") == "VERIFIED" else "unverified",
                source_role="checkpoint_claim",
                authority_rank=100 if claim.get("verification_status") == "VERIFIED" else 30,
                file_hash=hashlib.sha256(stmt.encode()).hexdigest(),
                git_commit=checkpoint.get("git_head", "") or "",
                line=1,
                doc_type="claim",
                status="active",
                checkpoint_id=checkpoint_id,
                claim_id=claim_id,
            )
    
    def rebuild_from_checkpoints(self, project: str, config: dict):
        """Rebuild lexical index from all checkpoints AND configured sources for a project.
        
        Rebuilds in temporary index, validates, then replaces only this project's
        rows in one transaction. The database is shared by all projects.
        """
        c_dir = checkpoints_base(self.store_path) / project
        
        # Create temporary database for rebuild
        temp_db_path = self.db_path.with_suffix(".db.tmp")
        temp_db_path.unlink(missing_ok=True)
        temp_conn = sqlite3.connect(temp_db_path)
        temp_conn.execute("PRAGMA journal_mode=WAL")
        temp_conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS lexical_index USING fts5(
                project, source, text, evidence_class, source_role, authority_rank,
                file_hash, git_commit, line, type, status, checkpoint_id, claim_id, source_path,
                tokenize='porter unicode61'
            )
        """)
        temp_conn.commit()
        temp_conn.close()
        
        # Create temporary LexicalIndex for rebuild - override db_path
        temp_lexical = LexicalIndex(self.store_path)
        temp_lexical.db_path = temp_db_path
        # Re-initialize the temp database with correct schema
        temp_lexical._init_db()
        
        try:
            # 1. Index configured sources
            project_config = config.get("projects", {}).get(project, {})
            configured = project_config.get("sources")
            source_sets = configured or [{"name": "", "path": project_config.get("root"), "include": ["*"], "evidence_class": "reference"}]
            
            # We need a Brain instance with models=None for lexical ingestion
            from .core import Brain
            brain = Brain(config, None, self.store_path)
            
            # Use the existing _ingest_lexical logic but for temp index
            root = project_config.get("root")
            if root and root.exists():
                git_commit = commit(root)
                for item in source_sets:
                    base = item["path"]
                    for path, text in candidates(base, item.get("include"), project_config.get("respect_gitignore", False)):
                        relative = path.relative_to(base).as_posix() if base.is_dir() else path.name
                        source = f"{item['name']}/{relative}" if item["name"] else relative
                        evidence_class = item.get("evidence_class", "reference")
                        for pattern, override in item.get("evidence_overrides", {}).items():
                            if fnmatch.fnmatch(relative, pattern):
                                evidence_class = override
                        evidence_class = brain._checkpoint_evidence(path, evidence_class)
                        source_role = item.get("role", "source")
                        authority_rank = item.get("authority_rank", 50)
                        digest = hashlib.sha256(text.encode()).hexdigest()
                        
                        parts = split_source(path, text)
                        for line, part in parts:
                            temp_lexical.index_document(
                                project=project,
                                source=source,
                                text=part,
                                evidence_class=evidence_class,
                                source_role=source_role,
                                authority_rank=authority_rank,
                                file_hash=digest,
                                git_commit=git_commit or "",
                                line=line,
                                doc_type=path.suffix.lower().lstrip("."),
                                status="active",
                                source_path=str(path),
                            )
            
            # 2. Index checkpoints
            if c_dir.exists():
                for c_file in c_dir.glob("chk-*.json"):
                    try:
                        data = json.loads(c_file.read_text(encoding="utf-8"))
                        temp_lexical.index_checkpoint(project, data)
                    except Exception as exc:
                        LOG.warning(f"Failed to index checkpoint {c_file}: {exc}")
            
            # 3. Validate temp index has data
            temp_conn = sqlite3.connect(temp_db_path)
            cursor = temp_conn.execute(
                "SELECT COUNT(*) FROM lexical_index WHERE project = ?", (project,)
            )
            chunk_count = cursor.fetchone()[0]
            temp_conn.close()
            
            if chunk_count == 0:
                LOG.warning(f"Rebuild produced empty index for project {project}, keeping existing")
                temp_db_path.unlink(missing_ok=True)
                return
            
            # 4. Replace this project's rows, keeping every other project
            with contextlib.closing(sqlite3.connect(self.db_path)) as conn:
                conn.execute("ATTACH DATABASE ? AS rebuilt", (str(temp_db_path),))
                with conn:
                    conn.execute("DELETE FROM main.lexical_index WHERE project = ?", (project,))
                    conn.execute("INSERT INTO main.lexical_index SELECT * FROM rebuilt.lexical_index WHERE project = ?", (project,))
            temp_db_path.unlink(missing_ok=True)

            LOG.info(f"Rebuilt lexical index for {project}: {chunk_count} chunks")
            
        except Exception as exc:
            LOG.error(f"Failed to rebuild lexical index for {project}: {exc}")
            temp_db_path.unlink(missing_ok=True)
            raise
    
    @staticmethod
    def _query_terms(query: str) -> List[str]:
        """Split free text into distinct words that are safe to quote for FTS5."""
        clean = query.encode("utf-8", "replace").decode("utf-8").replace("\0", " ").replace('"', " ")
        terms = dict.fromkeys(word.strip(".,;:!?()[]{}<>'`") for word in clean.split())
        return [term for term in terms if any(char.isalnum() for char in term)][:32]

    def search(self, project: str, query: str, limit: int = 5, current_only: bool = False) -> List[dict]:
        """BM25 search using SQLite FTS5.

        Rows with every term come first; if they do not fill the limit, rows with
        any meaningful term follow, so questions in natural language still match.
        """
        terms = self._query_terms(query)
        if not terms or limit < 1:
            return []
        topical = [term for term in terms if term.lower() not in LEXICAL_STOPWORDS]
        # Match content and path only, never metadata such as project or class names.
        expressions = ["{source text} : (" + " AND ".join(f'"{term}"*' for term in terms) + ")"]
        if topical and len(terms) > 1:
            expressions.append("{source text} : (" + " OR ".join(f'"{term}"*' for term in topical) + ")")
        class_filter = "AND evidence_class IN ('current', 'validated')" if current_only else ""
        sql = f"""
            SELECT
                rowid, project, source, text, evidence_class, source_role, authority_rank,
                file_hash, git_commit, line, type, status, checkpoint_id, claim_id, source_path,
                bm25(lexical_index) as rank
            FROM lexical_index
            WHERE lexical_index MATCH ? AND project = ? {class_filter}
            ORDER BY rank
            LIMIT ?
        """
        historical = any(term.lower() in HISTORICAL_TERMS for term in terms)
        results, seen_rows, seen_chunks = [], set(), {}
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            for expression in expressions:
                rows = []
                for row in conn.execute(sql, (expression, project, max(limit * 6, 60))):
                    result = dict(row)
                    if result.pop("rowid") in seen_rows:
                        continue
                    seen_rows.add(row["rowid"])
                    # bm25() is negative and lower is better; expose higher-is-better.
                    result["score"] = result["semantic_score"] = -result["rank"]
                    weight = 1.0 if historical else LEXICAL_EVIDENCE_WEIGHT.get(result["evidence_class"], 1.0)
                    result["rank_score"] = result["score"] * weight
                    result["citation"] = f"{project}:{result['source']}#L{result['line']}"
                    result["superseded_by"] = None
                    rows.append(result)
                for result in self._order_by_authority(rows):
                    key = (result["file_hash"], result["line"], result["text"])
                    if not result["claim_id"] and key in seen_chunks:
                        seen_chunks[key].setdefault("alternate_sources", []).append(
                            {name: result[name] for name in ("source", "source_role", "authority_rank", "citation")}
                        )
                        continue
                    seen_chunks.setdefault(key, result)
                    results.append(result)
                if len(results) >= limit:
                    break
        return results[:limit]

    @staticmethod
    def _order_by_authority(rows: List[dict]) -> List[dict]:
        """Order by weighted score; copies of one file swap places by authority."""
        rows = sorted(rows, key=lambda row: (row["rank_score"], row["authority_rank"]), reverse=True)
        slots: Dict[str, List[int]] = {}
        for position, row in enumerate(rows):
            slots.setdefault(row["source"].split("/", 1)[-1], []).append(position)
        ordered = list(rows)
        for positions in slots.values():
            group = sorted((rows[i] for i in positions), key=lambda row: (row["authority_rank"], row["rank_score"]), reverse=True)
            for position, row in zip(positions, group):
                ordered[position] = row
        return ordered

    def get_status(self, project: str) -> dict:
        """Get lexical index status for a project."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.execute(
            "SELECT COUNT(*) as chunks FROM lexical_index WHERE project = ?",
            (project,)
        )
        row = cursor.fetchone()
        conn.close()
        return {"project": project, "chunks": row[0] if row else 0, "device": "lexical-sqlite"}


class Brain:
    def __init__(self, config: dict, models, store: Path):
        self.config, self.models = config, models
        store.parent.mkdir(parents=True, exist_ok=True)
        # Lazy-initialize Qdrant client only when needed (vector search mode)
        # For lexical-only mode (models=None), skip Qdrant initialization
        self._client = None
        self._store_path = store
        self.collection = "projectbrain"
        # Lexical index for lightweight search (always available)
        self.lexical = LexicalIndex(store)

    @property
    def client(self):
        """Lazy-initialize Qdrant client only when needed."""
        if self._client is None and self.models is not None:
            from qdrant_client import QdrantClient
            self._client = QdrantClient(path=str(self._store_path))
        return self._client

    def _ensure_collection(self):
        if self.models is None:
            raise RuntimeError("Vector operations require models to be loaded")
        from qdrant_client.models import Distance, VectorParams
        if not self.client.collection_exists(self.collection):
            dim = len(self.models.encode(["dimension probe"])[0])
            self.client.create_collection(self.collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))

    @staticmethod
    def _filter(project, source=None):
        from qdrant_client.models import FieldCondition, Filter, MatchValue
        must = [FieldCondition(key="project", match=MatchValue(value=project))]
        if source:
            must.append(FieldCondition(key="source", match=MatchValue(value=source)))
        return Filter(must=must)

    def _points(self, project, source=None):
        if self.client is None:
            return []
        if not self.client.collection_exists(self.collection):
            return []
        out, cursor = [], None
        while True:
            points, cursor = self.client.scroll(self.collection, scroll_filter=self._filter(project, source), limit=256, offset=cursor, with_payload=True, with_vectors=False)
            out.extend(points)
            if cursor is None:
                return out

    def _checkpoint_evidence(self, path: Path, evidence_class: str) -> str:
        """Let a checkpoint's own record lower, never raise, its configured class.

        projects.yaml may map the whole checkpoint folder to "validated", but the
        folder also holds unverified agent reports and superseded checkpoints.
        """
        if evidence_class not in {"current", "validated"} or path.suffix != ".md" or not path.name.startswith("chk-"):
            return evidence_class
        if checkpoints_base(self._store_path).resolve() not in path.resolve().parents:
            return evidence_class
        try:
            record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return evidence_class
        declared = "superseded" if record.get("superseded_by") else record.get("evidence_class")
        return declared if declared in {"unverified", "superseded"} else evidence_class

    def _reconcile_checkpoints(self, project):
        """Index checkpoints missing from the lexical index and refresh superseded ones."""
        for record in sorted((checkpoints_base(self._store_path) / project).glob("chk-*.json")):
            try:
                self.lexical.index_checkpoint(project, json.loads(record.read_text(encoding="utf-8")))
            except (OSError, ValueError, AttributeError) as exc:
                LOG.warning("Checkpoint skipped in lexical indexing: %s: %s", record.name, exc)

    def _ingest_lexical(self, project):
        """Ingest source documents into the lexical index."""
        if project not in self.config["projects"]:
            raise ValueError("Unknown project")
        
        root = self.config["projects"][project]["root"]
        git_commit = commit(root)
        configured = self.config["projects"][project].get("sources")
        source_sets = configured or [{"name": "", "path": root, "include": ["*"], "evidence_class": "reference"}]
        
        stats = {"new": 0, "updated": 0, "unchanged": 0, "deleted": 0, "chunks": 0}
        
        # Get existing lexical docs to check for changes
        conn = sqlite3.connect(self.lexical.db_path)
        conn.row_factory = sqlite3.Row
        existing_docs = {}
        cursor = conn.execute(
            "SELECT source, source_path, file_hash, evidence_class, source_role, authority_rank FROM lexical_index WHERE project = ? AND source_role NOT IN ('checkpoint_document', 'checkpoint_claim')",
            (project,)
        )
        for row in cursor:
            existing_docs[row["source"]] = {
                "source_path": row["source_path"],
                "file_hash": row["file_hash"],
                "evidence_class": row["evidence_class"],
                "source_role": row["source_role"],
                "authority_rank": row["authority_rank"],
            }
        conn.close()
        
        stale_split = self.lexical.get_meta(f"code_chunks:{project}") != str(CODE_CHUNK_VERSION)
        seen = set()
        
        for item in source_sets:
            base = item["path"]
            for path, text in candidates(base, item.get("include"), self.config["projects"][project].get("respect_gitignore", False)):
                relative = path.relative_to(base).as_posix() if base.is_dir() else path.name
                source = f"{item['name']}/{relative}" if item["name"] else relative
                evidence_class = item.get("evidence_class", "reference")
                for pattern, override in item.get("evidence_overrides", {}).items():
                    if fnmatch.fnmatch(relative, pattern):
                        evidence_class = override
                evidence_class = self._checkpoint_evidence(path, evidence_class)
                source_role = item.get("role", "source")
                authority_rank = item.get("authority_rank", 50)
                seen.add(source)
                digest = hashlib.sha256(text.encode()).hexdigest()
                
                existing = existing_docs.get(source)
                resplit = stale_split and path.suffix.lower() in _CODE_LANGUAGES
                if existing and not resplit and existing["source_path"] == str(path) and existing["file_hash"] == digest and existing["evidence_class"] == evidence_class and existing["source_role"] == source_role and existing["authority_rank"] == authority_rank:
                    stats["unchanged"] += 1
                    continue
                
                parts = split_source(path, text)
                if not parts:
                    if source in existing_docs:
                        self.lexical.replace_source(project, source, [])
                        stats["updated"] += 1
                    continue
                self.lexical.replace_source(project, source, [
                    (project, source, part, evidence_class, source_role, authority_rank, digest, git_commit or "",
                     line, path.suffix.lower().lstrip("."), "active", "", "", str(path))
                    for line, part in parts
                ])

                stats["updated" if source in existing_docs else "new"] += 1
                stats["chunks"] += len(parts)
        
        # Delete sources that no longer exist
        for source in existing_docs.keys() - seen:
            conn = sqlite3.connect(self.lexical.db_path)
            conn.execute(
                "DELETE FROM lexical_index WHERE project = ? AND source = ? AND source_role NOT IN ('checkpoint_document', 'checkpoint_claim')",
                (project, source)
            )
            conn.commit()
            conn.close()
            stats["deleted"] += 1
        
        self.lexical.set_meta(f"code_chunks:{project}", str(CODE_CHUNK_VERSION))
        return stats

    def _ingest_vector(self, project):
        """Ingest source documents into the vector index (Qdrant)."""
        if self.models is None:
            return
        
        from qdrant_client.models import PointStruct
        self._ensure_collection()
        
        root = self.config["projects"][project]["root"]
        existing = {}
        for p in self._points(project):
            existing.setdefault(p.payload["source"], []).append(p)
        seen, stats = set(), {"new": 0, "updated": 0, "unchanged": 0, "deleted": 0, "chunks": 0}
        git_commit = commit(root)
        configured = self.config["projects"][project].get("sources")
        source_sets = configured or [{"name": "", "path": root, "include": ["*"], "evidence_class": "reference"}]
        for item in source_sets:
            base = item["path"]
            for path, text in candidates(base, item.get("include"), self.config["projects"][project].get("respect_gitignore", False)):
                relative = path.relative_to(base).as_posix() if base.is_dir() else path.name
                source = f"{item['name']}/{relative}" if item["name"] else relative
                evidence_class = item.get("evidence_class", "reference")
                for pattern, override in item.get("evidence_overrides", {}).items():
                    if fnmatch.fnmatch(relative, pattern):
                        evidence_class = override
                evidence_class = self._checkpoint_evidence(path, evidence_class)
                source_role = item.get("role", "source")
                authority_rank = item.get("authority_rank", 50)
                seen.add(source)
                digest = hashlib.sha256(text.encode()).hexdigest()
                old = existing.get(source, [])
                if old and all(p.payload.get("file_hash") == digest and p.payload.get("source_path", str(path)) == str(path) and p.payload.get("evidence_class", "reference") == evidence_class and p.payload.get("source_role") == source_role and p.payload.get("authority_rank") == authority_rank and p.payload.get("index_schema_version") == INDEX_SCHEMA_VERSION and (path.suffix.lower() not in _CODE_LANGUAGES or p.payload.get("code_chunks") == CODE_CHUNK_VERSION) for p in old):
                    stats["unchanged"] += 1
                    continue
                parts = split_source(path, text)
                if not parts:
                    if old:
                        self.client.delete(self.collection, points_selector=[p.id for p in old], wait=True)
                        stats["updated"] += 1
                    continue
                vectors = self.models.encode([part for _, part in parts])
                stamp = datetime.now(timezone.utc).isoformat()
                points = []
                for i, ((line, part), vector) in enumerate(zip(parts, vectors)):
                    uid = hashlib.sha256(f"{project}\0{source}\0{i}".encode()).hexdigest()[:32]
                    import uuid
                    pid = str(uuid.UUID(uid))
                    points.append(PointStruct(id=pid, vector=vector, payload={"project": project, "source": source, "source_path": str(path), "evidence_class": evidence_class, "source_role": source_role, "authority_rank": authority_rank, "file_hash": digest, "source_mtime": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(), "indexed_at": stamp, "git_commit": git_commit, "type": path.suffix.lower().lstrip("."), "status": "active", "line": line, "text": part, "index_schema_version": INDEX_SCHEMA_VERSION, "code_chunks": CODE_CHUNK_VERSION}))
                self.client.upsert(self.collection, points=points, wait=True)
                stale = {p.id for p in old} - {p.id for p in points}
                if stale:
                    self.client.delete(self.collection, points_selector=list(stale), wait=True)
                stats["updated" if old else "new"] += 1
                stats["chunks"] += len(points)
        for source in existing.keys() - seen:
            self.client.delete(self.collection, points_selector=[p.id for p in existing[source]], wait=True)
            stats["deleted"] += 1
        return stats

    def ingest(self, project):
        if project not in self.config["projects"]:
            raise ValueError("Unknown project")
        
        # Ingest into lexical index (always)
        stats = self._ingest_lexical(project)
        self._reconcile_checkpoints(project)
        
        # Also ingest into vector index if models are available
        if self.models is not None:
            self._ingest_vector(project)
        
        return stats

    def search(self, project, query, limit=5, candidates_count=20, use_lexical=False, current_only=False):
        if project not in self.config["projects"]:
            raise ValueError("Unknown project")
        
        # Lexical search (default, no models needed)
        if use_lexical or self.models is None:
            return self.lexical.search(project, query, limit=limit, current_only=current_only)
        
        # Vector search (requires models and Qdrant)
        if self.client is None or not self.client.collection_exists(self.collection):
            return []
        vector = self.models.encode([query])[0]
        found = self.client.query_points(self.collection, query=vector, query_filter=self._filter(project), limit=max(limit, candidates_count), with_payload=True).points
        if not found:
            return []
        # Add sparse lexical candidates so exact symbols, dates and code identifiers
        # remain reachable even when dense retrieval favors narrative plans.
        def terms(value):
            value = re.sub(r"([a-z])([A-Z])", r"\1 \2", value)
            value = unicodedata.normalize("NFKD", value)
            value = "".join(c for c in value if not unicodedata.combining(c)).lower()
            return set(re.findall(r"[a-z0-9]+", value)) - {"qual", "quais", "como", "quando", "onde", "para", "que", "foi", "foram", "the", "what", "which", "with", "from", "and", "dos", "das", "uma", "um", "em", "de", "da", "do", "no", "na", "a", "o"}

        qterms = terms(query)
        if "versao" in qterms:
            qterms.add("version")
        if "decisao" in qterms:
            qterms.add("decision")
        if "relatorio" in qterms:
            qterms.add("report")
        if "recente" in qterms:
            qterms.add("latest")
        points = self._points(project)
        version_query = bool(qterms & {"versao", "version"})
        version_symbol = 'SCHEMA_VERSION' if 'schema' in qterms else '(?:__version__|VERSION|version)'
        version_definition = re.compile(rf"(?m)^{version_symbol}\s*=\s*['\"]?\d+(?:\.\d+){{0,3}}")
        lexical = []
        if qterms:
            token_sets = [(p, terms(p.payload["source"] + " " + p.payload["text"])) for p in points]
            frequency = {term: sum(term in tokens for _, tokens in token_sets) for term in qterms}
            for p, tokens in token_sets:
                overlap = qterms & tokens
                if overlap:
                    lexical.append((sum(math.log((len(points) + 1) / (frequency[t] + 1)) + 1 for t in overlap), p))
            lexical.sort(key=lambda pair: pair[0], reverse=True)
        by_id = {p.id: (p, float(p.score)) for p in found}
        # Reserve a candidate for a literal version declaration. Dense search
        # often favors CLI usage sites, even when the declaration holds the answer.
        if version_query:
            for p in points:
                if version_definition.search(p.payload["text"]):
                    by_id.setdefault(p.id, (p, None))
        source_counts = {}
        for _, p in lexical:
            source = p.payload["source"]
            if p.id not in by_id and source_counts.get(source, 0) < 3:
                by_id[p.id] = (p, None)
                source_counts[source] = source_counts.get(source, 0) + 1
            if len(by_id) >= max(limit, candidates_count) + 16:
                break
        candidates = list(by_id.values())
        scores = self.models.rerank(query, [f"Source: {p.payload['source']}. Evidence: {p.payload.get('evidence_class', 'reference')}. {p.payload['text']}" for p, _ in candidates])
        current = bool(terms(query) & {"atual", "current", "latest", "recente", "hoje"})
        historical = bool(terms(query) & {"historico", "historica", "old", "antigo", "anterior"})
        code_query = bool(terms(query) & {"codigo", "code", "implementa", "implementation", "funcao", "function"})
        latest_by_family = {}
        if current and not historical:
            for p in points:
                family = re.sub(r"-20\d{6}-\d{6}", "", p.payload["source"])
                candidate = (p.payload.get("source_mtime", ""), p.payload["source"])
                latest_by_family[family] = max(latest_by_family.get(family, ("", "")), candidate)
        ranked = []
        for (p, semantic_score), score in zip(candidates, scores):
            raw_score = float(score)
            if raw_score < getattr(self.models, "min_score", -math.inf):
                continue
            bias = 0.0
            evidence = p.payload.get("evidence_class", "reference")
            auth_rank = p.payload.get("authority_rank", 50)
            if not historical:
                bias += {
                    "current": 1.5,
                    "validated": 1.5,
                    "reference": 0.0,
                    "unverified": -1.0,
                    "planned": -1.5,
                    "historical": -1.5,
                    "superseded": -2.0,
                }.get(evidence, 0.0)
                family = re.sub(r"-20\d{6}-\d{6}", "", p.payload["source"])
                if evidence == "generated" and p.payload["source"] == latest_by_family.get(family, ("", ""))[1]:
                    bias += 1.0
            if code_query and p.payload.get("type") in {"py", "js", "ts", "go", "rs"}:
                bias += 2.0
            if version_query and version_definition.search(p.payload["text"]):
                bias += 2.5
            adjusted_score = raw_score + bias
            ranked.append((adjusted_score, auth_rank, raw_score, p, semantic_score))

        # Sort primarily by semantic/adjusted score to group top candidates
        ranked.sort(key=lambda row: row[0], reverse=True)

        # Stage 2: Factual Authority Resolution
        # Group candidates that represent the same factual file/topic (by relative file path or canonical subject key)
        # to ensure that higher authority wins among competing/contradictory versions of the same current fact,
        # while distinct highly relevant items retain their semantic relevance order.
        def canonical_topic(payload):
            rel = payload.get("source", "").split("/", 1)[-1] if "/" in payload.get("source", "") else payload.get("source", "")
            return rel

        final_ranked = []
        topic_groups = {}
        for row in ranked:
            p = row[3]
            topic = canonical_topic(p.payload)
            topic_groups.setdefault(topic, []).append(row)

        for topic, group in topic_groups.items():
            # Within the same factual topic, sort by authority_rank (higher wins), then raw_score
            group.sort(key=lambda r: (r[1], r[0], r[2]), reverse=True)
            final_ranked.append(group)

        # Sort top representative of each group by its best adjusted score
        final_ranked.sort(key=lambda grp: grp[0][0], reverse=True)

        # Flatten while keeping grouped authority order
        flattened = []
        for grp in final_ranked:
            flattened.extend(grp)

        output = []
        seen_chunks = {}  # (file_hash, line, text) -> index in output
        for adjusted, auth_rank, raw, p, semantic in flattened:
            family = re.sub(r"-20\d{6}-\d{6}", "", p.payload["source"])
            latest = latest_by_family.get(family, ("", ""))[1]
            superseded_by = latest if latest and latest != p.payload["source"] and p.payload.get("evidence_class") == "generated" else None
            
            chunk_key = (p.payload.get("file_hash"), p.payload.get("line", 1), p.payload["text"].strip())
            if chunk_key in seen_chunks:
                existing_idx = seen_chunks[chunk_key]
                existing = output[existing_idx]
                if "alternate_sources" not in existing:
                    existing["alternate_sources"] = []
                existing["alternate_sources"].append({
                    "source": p.payload["source"],
                    "source_role": p.payload.get("source_role"),
                    "authority_rank": auth_rank,
                    "citation": f"{project}:{p.payload['source']}#L{p.payload['line']}"
                })
                continue

            item = {"score": raw, "rank_score": adjusted, "semantic_score": semantic, "superseded_by": superseded_by, "citation": f"{project}:{p.payload['source']}#L{p.payload['line']}", **p.payload}
            output.append(item)
            seen_chunks[chunk_key] = len(output) - 1
            if len(output) >= limit:
                break
        return output

    def hybrid_search(self, project, query, limit=5, pool=20):
        """Fuse keyword and semantic rankings (Reciprocal Rank Fusion), without a reranker."""
        rankings = [self.search(project, query, limit=max(limit, pool), use_lexical=True)]
        if self.models is not None and self.client.collection_exists(self.collection):
            points = self.client.query_points(
                self.collection, query=self.models.encode([query])[0], query_filter=self._filter(project),
                limit=max(limit, pool), with_payload=True,
            ).points
            rankings.append([
                {**point.payload, "semantic_score": float(point.score), "superseded_by": None,
                 "citation": f"{project}:{point.payload['source']}#L{point.payload['line']}"}
                for point in points
            ])
        fused, kept = {}, {}
        for ranking in rankings:
            for position, hit in enumerate(ranking):
                key = (hit["source"], int(hit["line"] or 0), " ".join(hit["text"].split())[:80])
                fused[key] = fused.get(key, 0.0) + 1 / (60 + position)
                kept.setdefault(key, hit)
        order = sorted(fused, key=fused.get, reverse=True)[:limit]
        return [{**kept[key], "score": fused[key], "rank_score": fused[key]} for key in order]

    def context(self, project, task, token_budget=1500, use_lexical=False, hybrid=False):
        if token_budget < 1:
            raise ValueError("token_budget must be positive")
        results = self.hybrid_search(project, task, limit=10) if hybrid else self.search(project, task, limit=10, use_lexical=use_lexical)
        output, used = [], 0
        tokenizer = getattr(getattr(self.models, "embedder", None), "tokenizer", None)
        for r in results:
            allowance = token_budget - used
            if allowance <= 0:
                break
            heading = f"[{r['citation']}]\n"
            if tokenizer:
                head_tokens = tokenizer.encode(heading, add_special_tokens=False)
                body_tokens = tokenizer.encode(r["text"], add_special_tokens=False)
                take = min(len(body_tokens), allowance - len(head_tokens))
                if take <= 0:
                    break
                output.append(heading + tokenizer.decode(body_tokens[:take], skip_special_tokens=True))
                used += len(head_tokens) + take
            else:
                words = r["text"].split()
                take = min(len(words), max(0, allowance - len(heading.split())))
                if take <= 0:
                    break
                output.append(heading + " ".join(words[:take]))
                used += len(heading.split()) + take
        return "\n\n".join(output)

    def status(self, project):
        if project not in self.config["projects"]:
            raise ValueError("Unknown project")
        
        # Get Qdrant stats if available
        qdrant_files = 0
        qdrant_chunks = 0
        if self.models is not None and self.client is not None and self.client.collection_exists(self.collection):
            from qdrant_client.models import FieldCondition, Filter, MatchValue
            filter_obj = Filter(must=[FieldCondition(key="project", match=MatchValue(value=project))])
            # Count unique sources (files)
            points, cursor = self.client.scroll(self.collection, scroll_filter=filter_obj, limit=256, with_payload=True, with_vectors=False)
            sources = set()
            while True:
                qdrant_chunks += len(points)
                for p in points:
                    if "source" in p.payload:
                        sources.add(p.payload["source"])
                if cursor is None:
                    break
                points, cursor = self.client.scroll(self.collection, scroll_filter=filter_obj, limit=256, offset=cursor, with_payload=True, with_vectors=False)
            qdrant_files = len(sources)
        
        # Lexical status doesn't require models or Qdrant
        lexical_status = self.lexical.get_status(project)
        return {
            "project": project, 
            "files": qdrant_files,
            "chunks": qdrant_chunks,
            "device": "lexical-sqlite" if self.models is None else ("cuda" if hasattr(self.models, 'device') and self.models.device == "cuda" else "cpu"),
            "lexical_chunks": lexical_status["chunks"]
        }
