"""`projectbrain init`: configure and index a repository in one step."""
import json
import os
import re
import shlex
import sys
import tempfile
from pathlib import Path

import yaml

from .core import Brain, git_visible_files, load_config

USER_CONFIG = Path("~/.config/projectbrain/projects.yaml")
USER_STORE = Path("~/.local/share/projectbrain/qdrant")


def find_root(path: Path) -> Path:
    """The repository that holds path, or path itself outside Git."""
    path = path.expanduser().resolve(strict=True)
    if not path.is_dir():
        raise ValueError(f"Not a folder: {path}")
    root = next((parent for parent in (path, *path.parents) if (parent / ".git").exists()), path)
    if root in (Path.home().resolve(), Path(root.anchor)):
        raise ValueError(f"Refusing to index {root}; choose a project folder")
    return root


def project_name(root: Path, wanted: str | None) -> str:
    if wanted is not None:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", wanted):
            raise ValueError("--name accepts only letters, digits, _ and -")
        return wanted
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", root.name).strip("-") or "project"


def add_project(config: Path, root: Path, wanted: str | None) -> tuple[str, bool]:
    """Add root to the configuration and return its name and whether it is new.

    The entry is appended as text so comments and formatting survive. The result
    must parse to the old content plus the new project, or nothing is written.
    """
    text = config.read_text(encoding="utf-8") if config.exists() else ""
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict) or not isinstance(data.get("projects") or {}, dict):
        raise ValueError(f"{config} does not have a 'projects' map")
    projects = data.get("projects") or {}
    for known, entry in projects.items():
        if isinstance(entry, dict) and entry.get("root") and Path(str(entry["root"])).expanduser().resolve() == root:
            if wanted not in (None, known):
                raise ValueError(f"{root} is already configured as '{known}'")
            return str(known), False
    name = project_name(root, wanted)
    if name in projects:
        raise ValueError(f"'{name}' already names another folder; choose one with --name")
    entry = {"root": str(root), "respect_gitignore": True}
    indent = next((m[1] for m in [re.search(r"^projects:[^\n]*\n(?:[ \t]*(?:#[^\n]*)?\n)*( +)\S", text, re.M)] if m), "  ")
    block = f"{indent}{json.dumps(name)}:\n{indent * 2}root: {json.dumps(str(root), ensure_ascii=False)}\n{indent * 2}respect_gitignore: true\n"
    if not text.strip():
        updated = "projects:\n" + block
    else:
        updated = text.rstrip("\n") + "\n" + ("" if "projects" in data else "projects:\n") + block
    try:
        valid = yaml.safe_load(updated) == {**data, "projects": {**projects, name: entry}}
    except yaml.YAMLError:
        valid = False
    if not valid:
        raise ValueError(f"Could not extend {config} safely. Add this under 'projects' yourself:\n{block}")
    config.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=config.parent, prefix=".projects-")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(updated)
        if config.exists():
            os.chmod(temporary, config.stat().st_mode & 0o777)
        os.replace(temporary, config)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return name, True


def claude_command(config: Path, store: Path) -> str:
    server = Path(sys.executable).with_name("projectbrain-mcp")
    run = [str(server)] if server.exists() else [sys.executable, "-m", "projectbrain.mcp_server"]
    return shlex.join([
        "claude", "mcp", "add", "--scope", "user", "projectbrain",
        "-e", "PROJECTBRAIN_ENABLED=1", "-e", "PROJECTBRAIN_ALLOWED_PROJECTS=*",
        "-e", f"PROJECTBRAIN_CONFIG={config}", "-e", f"PROJECTBRAIN_STORE={store}",
        "--", *run, "--mode", "stdio",
    ])


def initialize(path: Path, name: str | None, config: Path, store: Path) -> str:
    root = find_root(path)
    git_visible_files(root)  # fail before writing anything if Git cannot read the repository
    config, store = config.expanduser().absolute(), store.expanduser().absolute()
    name, added = add_project(config, root, name)
    stats = Brain(load_config(config, only=name), None, store).ingest(name)
    files = stats["new"] + stats["updated"] + stats["unchanged"]
    lines = [
        f"{'Added' if added else 'Updated'} '{name}' ({root}): {files} files indexed.",
        f"Configuration: {config}",
        f"Index: {store.parent}",
    ]
    if not files:
        lines.append("No supported files were found, so searches will be empty.")
    lines += [
        "", "Connect Claude Code (once for all your projects):", "", claude_command(config, store), "",
        "If it is already connected, just open a new Claude Code session.",
    ]
    return "\n".join(lines)
