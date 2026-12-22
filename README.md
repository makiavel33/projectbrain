# ProjectBrain

Local-first RAG for software repositories. It indexes documentation and code and hands AI assistants cited context over MCP.

## Features

- Semantic search (Qdrant + Qwen3 Embedding 0.6B) with the Qwen3 Reranker 0.6B
- Keyword search (SQLite FTS5 / BM25), which needs no GPU or models at query time; the MCP server uses it
- Incremental indexing by SHA-256 hash
- Citations in the `project:path#Lline` format
- Evidence classes, authority ranking and checkpoints of past work
- Secret filter for files and snippets (not infallible: review folders before indexing)
- Project allowlist and kill switch for the agent gateway and MCP server (the plain `projectbrain` CLI does not enforce them)

The optional DashScope model class in `core.py` sends text to a cloud service; the default models run locally.

## Install

Linux, Python 3.10 to 3.13. The models (about 1.2 GB each) are downloaded on the first indexing run.

```bash
git clone https://github.com/makiavel33/projectbrain.git && cd projectbrain
python3 -m venv .venv
.venv/bin/pip install -e '.[test]'
cp projects.example.yaml projects.yaml
```

Point `projects.yaml` at your project folders. Each project name must be in the allowlist:

```bash
export PROJECTBRAIN_ENABLED=1
export PROJECTBRAIN_ALLOWED_PROJECTS=demo_app
.venv/bin/projectbrain ingest demo_app
.venv/bin/projectbrain search demo_app "how does the configuration work?"
```

## Use with Claude Code

Run inside the repository folder:

```bash
claude mcp add --scope user projectbrain -e PROJECTBRAIN_ENABLED=1 -e PROJECTBRAIN_ALLOWED_PROJECTS=demo_app -e PROJECTBRAIN_CONFIG="$PWD/projects.yaml" -e PROJECTBRAIN_STORE="$PWD/.data/qdrant" -- "$PWD/.venv/bin/projectbrain-mcp" --mode stdio
```

## Tests

```bash
.venv/bin/pytest -q
```

The suite uses fake models by default. Set `PROJECTBRAIN_REAL_MODELS=1` to use the real ones.

## Known limitations

- The secret filter skips whole files, so some safe files may be left out of the index.
- A "verified" claim only means the linked command exited with code 0.
- A missing project folder can make status and preflight fail for other projects.
