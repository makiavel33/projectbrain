from pathlib import Path

import pytest

from projectbrain.core import Brain, candidates, chunks, load_config
from projectbrain.hermes import build_packet
from projectbrain.shadow import preflight


class FakeModels:
    device = "cpu-test"

    def __init__(self):
        self.encoded = 0
        self.reranked = 0

    def encode(self, texts):
        self.encoded += len(texts)
        return [[sum(w in t.lower() for w in ("raid", "parser", "combat")) + 0.01, sum(w in t.lower() for w in ("security", "token", "secret")) + 0.01, sum(w in t.lower() for w in ("alpha", "beta")) + 0.01] for t in texts]

    def rerank(self, query, texts):
        self.reranked += 1
        return [len(set(query.lower().split()) & set(t.lower().split())) for t in texts]


def test_exclusions(tmp_path):
    (tmp_path / "safe.md").write_text("ordinary notes")
    (tmp_path / ".env").write_text("HELLO=secret")
    (tmp_path / "credentials.txt").write_text("credentials")
    (tmp_path / "leak.md").write_text("api_key = abcdefghijklmnopqrstuvwxyz")
    (tmp_path / "trace.pcap").write_bytes(b"abc")
    (tmp_path / ".npmrc").write_text("token=abcdef")
    (tmp_path / "aws.md").write_text("AWS_ACCESS_KEY_ID=AKIAABCDEFGHIJKLMNOP")
    (tmp_path / "bearer.md").write_text("Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "module.md").write_text("no")
    assert [p.name for p, _ in candidates(tmp_path)] == ["safe.md"]


def test_chunks():
    result = chunks("# First\n" + "hello " * 300 + "\n# Second\nanswer\n", max_chars=300)
    assert len(result) > 2
    assert any("Second" in part for _, part in result)


def test_long_python_function_keeps_symbol_in_retrieved_sections():
    source = "def audit_supplier(url):\n" + "    inspect_business_record()\n" * 80 + "    return audit_result\n"
    parts = chunks(source, max_chars=260, code=True)
    assert len(parts) > 3
    assert min(line for line, _ in parts) >= 1
    assert all("def audit_supplier(url):" in part for _, part in parts)
    assert any("return audit_result" in part for _, part in parts)


def test_version_definition_is_reserved_as_candidate(tmp_path):
    root = tmp_path / 'repo'; root.mkdir()
    (root / 'cli.py').write_text('VERSION = "0.2.0"\n' + '\n'.join(f'def command_{i}():\n    print("version command")' for i in range(20)))
    models = FakeModels()
    brain = Brain({'projects': {'a': {'root': root}}}, models, tmp_path / 'db')
    brain.ingest('a')
    models.rerank = lambda query, texts: [5.0] * len(texts)
    # Portuguese queries are supported on purpose.
    hits = brain.search('a', 'Qual versão atual do código CLI?', limit=5, candidates_count=1)
    assert any('VERSION = "0.2.0"' in hit['text'] for hit in hits)


def test_schema_version_definition_is_reserved_as_candidate(tmp_path):
    root = tmp_path / 'repo'; root.mkdir()
    (root / 'storage.py').write_text('SCHEMA_VERSION = 14\n' + '\n'.join(f'def migration_{i}():\n    print("schema version")' for i in range(20)))
    models = FakeModels()
    brain = Brain({'projects': {'a': {'root': root}}}, models, tmp_path / 'db')
    brain.ingest('a')
    models.rerank = lambda query, texts: [5.0] * len(texts)
    hits = brain.search('a', 'Qual schema version atual do código?', limit=5, candidates_count=1)
    assert any('SCHEMA_VERSION = 14' in hit['text'] for hit in hits)


def test_shadow_opt_in_allowlist_and_fail_open(tmp_path):
    config = tmp_path / 'projects.yaml'
    store = tmp_path / 'db'
    def broken(*args):
        raise RuntimeError('unavailable')
    disabled = preflight('demo_app', 'task', False, config, store, broken)
    assert not disabled['available'] and not disabled['context_used_by_hermes']
    forbidden = preflight('other', 'task', True, config, store, broken)
    assert not forbidden['available'] and 'opt-in list' in forbidden['reason']
    unavailable = preflight('demo_app', 'task', True, config, store, broken)
    assert not unavailable['available'] and not unavailable['context_used_by_hermes']
    empty = preflight('demo_app', 'task', True, config, store,
                      lambda *args: ({'sections': {}}, tmp_path))
    assert not empty['available'] and 'no verified evidence' in empty['reason']


def test_incremental_deletion_and_isolation(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    (a / "note.md").write_text("alpha raid parser combat")
    (b / "note.md").write_text("beta security policy")
    models = FakeModels()
    brain = Brain({"projects": {"a": {"root": a}, "b": {"root": b}}}, models, tmp_path / "db")
    assert brain.ingest("a")["new"] == 1
    encoded = models.encoded
    assert brain.ingest("a")["unchanged"] == 1
    assert models.encoded == encoded, "an unchanged file must not be re-embedded"
    assert brain.ingest("b")["new"] == 1
    assert all(r["project"] == "a" for r in brain.search("a", "beta security"))
    assert "beta security policy" not in brain.context("a", "beta security")
    assert models.reranked > 0
    (a / "note.md").write_text("alpha combat updated")
    encoded = models.encoded
    assert brain.ingest("a")["updated"] == 1
    assert models.encoded > encoded
    assert all("updated" in p.payload["text"] for p in brain._points("a"))
    (a / "note.md").unlink()
    assert brain.ingest("a")["deleted"] == 1
    assert brain.status("a")["chunks"] == 0
    assert brain.status("b")["chunks"] == 1


def test_transient_read_error_preserves_index(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    file = root / "note.md"
    file.write_text("alpha raid")
    brain = Brain({"projects": {"a": {"root": root}}}, FakeModels(), tmp_path / "db")
    brain.ingest("a")
    original = Path.read_bytes

    def broken(path):
        if path == file:
            raise OSError("simulated I/O failure")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", broken)
    with pytest.raises(OSError, match="index kept"):
        brain.ingest("a")
    assert brain.status("a")["files"] == 1


def test_reranker_controls_order(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "one.md").write_text("alpha raid")
    (root / "two.md").write_text("alpha combat")
    models = FakeModels()
    brain = Brain({"projects": {"a": {"root": root}}}, models, tmp_path / "db")
    brain.ingest("a")
    models.rerank = lambda query, texts: [0.0 if "raid" in text else 10.0 for text in texts]
    hits = brain.search("a", "alpha raid", limit=2)
    assert hits[0]["source"] == "two.md"
    assert hits[0]["score"] == 10.0


def test_new_secret_removes_previously_indexed_file(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    file = root / "note.md"
    file.write_text("public architecture")
    brain = Brain({"projects": {"a": {"root": root}}}, FakeModels(), tmp_path / "db")
    assert brain.ingest("a")["new"] == 1
    file.write_text("api_key = abcdefghijklmnopqrstuvwxyz")
    assert brain.ingest("a")["deleted"] == 1
    assert brain.status("a")["chunks"] == 0


def test_hermes_packet_verifies_current_file(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    file = root / "notes.md"
    file.write_text("architecture decision checkpoint alpha")
    brain = Brain({"projects": {"a": {"root": root}}}, FakeModels(), tmp_path / "db")
    brain.ingest("a")
    packet = build_packet(brain, "a", "alpha", enforce_gate=False)
    assert packet["retrieved_evidence_is_authoritative"] is False
    assert packet["sections"]["task_context"][0]["source"] == "notes.md"
    file.write_text("changed without reindex")
    stale_packet = build_packet(brain, "a", "alpha", enforce_gate=False)
    assert all(not hits for hits in stale_packet["sections"].values())


def test_task_context_fallback_prefers_current_code(tmp_path):
    root = tmp_path / 'repo'; root.mkdir()
    (root / 'current.py').write_text('SCHEMA_VERSION = 14\n')
    (root / 'old.md').write_text('schema 13')
    cfg = {'projects': {'a': {'root': root, 'integration_queries': {'architecture': 'current schema architecture'},
                            'sources': [{'name': 'current', 'path': root / 'current.py', 'evidence_class': 'current'},
                                        {'name': 'old', 'path': root / 'old.md', 'evidence_class': 'historical'}]}}}
    brain = Brain(cfg, FakeModels(), tmp_path / 'db'); brain.ingest('a')
    hits = {}
    for point in brain._points('a'):
        data = point.payload
        hits[data['evidence_class']] = {'citation': f"a:{data['source']}#L{data['line']}",
                                        'score': 5.0, 'semantic_score': None, **data}
    brain.search = lambda project, query, limit=2, use_lexical=False, candidates_count=20, current_only=False: ([hits['current']] if 'current schema architecture' in query and query.startswith('task') else
                                                         [hits['historical']] if query == 'task' else [])
    packet = build_packet(brain, 'a', 'task', enforce_gate=False)
    assert packet['sections']['task_context'][0]['evidence_class'] == 'current'
    assert 'task_context_fallback' in packet['queries']


def test_curated_multiple_roots_and_isolation(tmp_path):
    repo, reports, other = (tmp_path / name for name in ("repo", "reports", "other"))
    for path in (repo, reports, other):
        path.mkdir()
    (repo / "current.md").write_text("current architecture alpha")
    (repo / "backup.md").write_text("obsolete alpha")
    (reports / "report.md").write_text("historical decision alpha")
    (other / "private.md").write_text("beta private")
    config_path = tmp_path / "projects.yaml"
    config_path.write_text(f"""projects:
  alpha:
    root: {repo}
    sources:
      - name: repo
        path: {repo}
        include: [current.md]
        evidence_class: current
      - name: reports
        path: {reports}
        include: [report.md]
        evidence_class: historical
  beta:
    root: {other}
""")
    brain = Brain(load_config(config_path), FakeModels(), tmp_path / "db")
    assert brain.ingest("alpha")["new"] == 2
    assert brain.ingest("beta")["new"] == 1
    hits = brain.search("alpha", "beta private")
    assert hits and all(h["project"] == "alpha" for h in hits)
    assert {p.payload["source"] for p in brain._points("alpha")} == {"repo/current.md", "reports/report.md"}
    assert all(p.payload["source_path"] for p in brain._points("alpha"))


def test_current_evidence_priority_and_abstention(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "current.md").write_text("current decision alpha")
    (root / "old.md").write_text("old decision alpha")
    cfg = {"projects": {"a": {"root": root, "sources": [
        {"name": "current", "path": root / "current.md", "evidence_class": "current"},
        {"name": "old", "path": root / "old.md", "evidence_class": "historical"},
    ]}}}
    models = FakeModels()
    brain = Brain(cfg, models, tmp_path / "db")
    brain.ingest("a")
    models.rerank = lambda query, texts: [5.0] * len(texts)
    assert brain.search("a", "decisão atual alpha")[0]["source"] == "current/current.md"
    models.min_score = 6.0
    assert brain.search("a", "protocolo inexistente alpha") == []


def test_evidence_override_reindexes_unchanged_file(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "README.md").write_text("old instructions")
    item = {"name": "repo", "path": root, "include": ["README.md"], "evidence_class": "current"}
    cfg = {"projects": {"a": {"root": root, "sources": [item]}}}
    models = FakeModels()
    brain = Brain(cfg, models, tmp_path / "db")
    assert brain.ingest("a")["new"] == 1
    item["evidence_overrides"] = {"README.md": "historical"}
    assert brain.ingest("a")["updated"] == 1
    assert {p.payload["evidence_class"] for p in brain._points("a")} == {"historical"}


def test_old_report_retained_and_marked_superseded(tmp_path):
    root = tmp_path / "reports"
    for suffix, text in [("20260914-120000", "old decision"), ("20260915-120000", "current decision")]:
        folder = root / f"item-{suffix}"
        folder.mkdir(parents=True)
        (folder / "report.md").write_text(text)
    from os import utime
    utime(root / "item-20260914-120000" / "report.md", (1000000000, 1000000000))
    cfg = {"projects": {"a": {"root": root, "sources": [{"name": "reports", "path": root, "evidence_class": "generated"}]}}}
    models = FakeModels()
    brain = Brain(cfg, models, tmp_path / "db")
    brain.ingest("a")
    models.rerank = lambda query, texts: [5.0] * len(texts)
    hits = brain.search("a", "decisão mais recente item", limit=2)
    assert hits[0]["source"].startswith("reports/item-20260915")
    assert hits[1]["superseded_by"] == hits[0]["source"]
