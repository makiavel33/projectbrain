"""`projectbrain init` and .gitignore support, on throwaway repositories."""
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from projectbrain.core import candidates, load_config
from projectbrain.setup_project import add_project, find_root

SRC = str(Path(__file__).parents[1] / "src")


def git(repo, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "my app"
    (root / "src").mkdir(parents=True)
    git(root, "init", "-q")
    (root / ".gitignore").write_text("generated/\n*.local.md\n")
    (root / "generated").mkdir()
    (root / "generated" / "out.md").write_text("ignored folder\n")
    (root / "notes.local.md").write_text("ignored file\n")
    (root / "README.md").write_text("storage timeout notes\n")
    (root / "src" / "a.py").write_text("def storage_timeout():\n    return 5\n")
    (root / "src" / ".gitignore").write_text("b.py\n")
    (root / "src" / "b.py").write_text("x = 1\n")
    return root


def run(home, cwd, *args, module="projectbrain.cli", stdin=None, **extra):
    env = {key: value for key, value in os.environ.items() if not key.startswith("PROJECTBRAIN_")}
    env.update(HOME=str(home), PYTHONPATH=SRC, **extra)
    return subprocess.run([sys.executable, "-m", module, *args], cwd=cwd, env=env, input=stdin, capture_output=True, text=True, timeout=60)


def names(root, gitignore):
    return sorted(path.relative_to(root).as_posix() for path, _ in candidates(root, None, gitignore))


def test_gitignore_is_optional_and_reads_nested_files(repo):
    assert names(repo, True) == ["README.md", "src/a.py"]
    assert len(names(repo, False)) == 5
    assert names(repo / "src", True) == ["a.py"]


def test_gitignore_fails_closed_when_git_cannot_read_the_repo(repo, monkeypatch):
    monkeypatch.setenv("PATH", "")
    with pytest.raises(OSError, match="Git could not list"):
        names(repo, True)


def test_folder_outside_git_is_indexed_in_full(tmp_path):
    (tmp_path / "a.md").write_text("x\n")
    if any((parent / ".git").exists() for parent in tmp_path.parents):
        pytest.skip("temporary folder is inside a repository")
    assert names(tmp_path, True) == ["a.md"]


def test_init_indexes_connects_and_can_be_repeated(tmp_path, repo):
    home = tmp_path / "home"
    home.mkdir()
    first = run(home, repo / "src", "init")
    assert first.returncode == 0, first.stderr
    assert "Added 'my-app'" in first.stdout and "2 files indexed" in first.stdout
    assert not (repo / ".data").exists() and not (repo / "src" / ".data").exists()

    again = run(home, repo, "init")
    assert "Updated 'my-app'" in again.stdout
    found = run(home, tmp_path, "search", "my-app", "storage timeout")
    assert {hit["source"] for hit in json.loads(found.stdout)} == {"README.md", "src/a.py"}

    # The printed command must start a server that can really answer.
    line = next(line for line in first.stdout.splitlines() if line.startswith("claude "))
    command = shlex.split(line)
    variables = dict(command[i + 1].split("=", 1) for i, word in enumerate(command) if word == "-e")
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": "projectbrain_search", "arguments": {"project": "my-app", "query": "storage timeout"}}}
    reply = run(home, tmp_path, "--mode", "stdio", module="projectbrain.mcp_server", stdin=json.dumps(request) + "\n", **variables)
    result = json.loads(json.loads(reply.stdout.splitlines()[0])["result"]["content"][0]["text"])
    assert result["available"] is True and result["result_count"] == 2


def test_init_ignores_a_projects_file_inside_the_repo(tmp_path, repo):
    home = tmp_path / "home"
    home.mkdir()
    (repo / "projects.yaml").write_text("projects: not ours\n")
    assert run(home, repo, "init").returncode == 0
    assert (repo / "projects.yaml").read_text() == "projects: not ours\n"


def test_config_keeps_comments_and_rejects_conflicts(tmp_path, repo):
    config = tmp_path / "projects.yaml"
    other = tmp_path / "other"
    other.mkdir()
    config.write_text(f"# mine\nprojects:\n    # first\n    one:\n        root: {other}  # keep\n")
    assert add_project(config, repo, None) == ("my-app", True)
    text = config.read_text()
    assert "# mine" in text and "# first" in text and "# keep" in text
    assert set(load_config(config)["projects"]) == {"one", "my-app"}
    assert add_project(config, repo, None) == ("my-app", False)
    with pytest.raises(ValueError, match="already names"):
        add_project(config, tmp_path, "one")


def test_config_is_untouched_when_it_cannot_be_extended(tmp_path, repo):
    config = tmp_path / "projects.yaml"
    before = f"projects: {{one: {{root: {tmp_path}}}}}\n"
    config.write_text(before)
    with pytest.raises(ValueError, match="yourself"):
        add_project(config, repo, None)
    assert config.read_text() == before


def test_awkward_names_stay_strings(tmp_path):
    config = tmp_path / "projects.yaml"
    for folder in ("123", "true"):
        (tmp_path / folder).mkdir()
        add_project(config, tmp_path / folder, None)
    assert list(yaml.safe_load(config.read_text())["projects"]) == ["123", "true"]
    load_config(config)


def test_home_folder_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(ValueError, match="Refusing"):
        find_root(tmp_path)


def test_cli_does_not_force_offline_mode(tmp_path):
    code = "import os, projectbrain.cli; print(os.environ.get('HF_HUB_OFFLINE'))"
    env = {key: value for key, value in os.environ.items() if key not in {"HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"}}
    env["PYTHONPATH"] = SRC
    assert subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True).stdout.strip() == "None"
    env["HF_HUB_OFFLINE"] = "1"
    assert subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True).stdout.strip() == "1"
