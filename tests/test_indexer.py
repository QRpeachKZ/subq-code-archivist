import json
import os
from pathlib import Path

from subq_archivist.indexer import (
    blob_path,
    build_or_sync_index,
    index_path,
    load_index,
    read_blob,
)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_initial_index_and_blob_cache(tmp_path: Path):
    write(tmp_path / "main.py", "# comment\ndef f():\n    return 1\n")
    diff = build_or_sync_index(tmp_path)
    state = load_index(tmp_path)
    assert state is not None
    assert diff.added == ["main.py"]
    assert not diff.modified
    assert "main.py" in state.files
    record = state.files["main.py"]
    assert record.language == "python"
    assert record.stripped_tokens < record.raw_tokens
    assert any(symbol.name == "f" for symbol in record.symbols)
    blob = read_blob(tmp_path, record.code_sha256)
    assert blob is not None
    assert "comment" not in blob
    assert blob_path(tmp_path, record.code_sha256).exists()
    assert index_path(tmp_path).exists()


def test_unchanged_fast_path(tmp_path: Path):
    write(tmp_path / "main.py", "def f():\n    return 1\n")
    build_or_sync_index(tmp_path)
    first = load_index(tmp_path)
    assert first is not None
    diff = build_or_sync_index(tmp_path)
    second = load_index(tmp_path)
    assert second is not None
    assert diff.unchanged == ["main.py"]
    assert not diff.added and not diff.modified and not diff.deleted
    assert second.files["main.py"].code_sha256 == first.files["main.py"].code_sha256


def test_edit_add_delete_diffing(tmp_path: Path):
    write(tmp_path / "a.py", "def a():\n    return 1\n")
    write(tmp_path / "b.py", "def b():\n    return 2\n")
    build_or_sync_index(tmp_path)
    first = load_index(tmp_path)
    assert first is not None
    old_hash = first.files["a.py"].code_sha256

    write(tmp_path / "a.py", "def a():\n    return 42\n")
    write(tmp_path / "c.py", "def c():\n    return 3\n")
    (tmp_path / "b.py").unlink()
    diff = build_or_sync_index(tmp_path)
    state = load_index(tmp_path)
    assert state is not None

    assert diff.added == ["c.py"]
    assert diff.modified == ["a.py"]
    assert diff.deleted == ["b.py"]
    assert state.files["a.py"].code_sha256 != old_hash
    assert "b.py" not in state.files
    assert "b.py" not in state.ordered_paths
    assert "c.py" in state.ordered_paths
    # The old blob remains available for cache-prefix reconstruction even after edit.
    assert read_blob(tmp_path, old_hash) is not None


def test_atomic_save_load_roundtrip(tmp_path: Path):
    write(tmp_path / "main.py", "def f():\n    return 1\n")
    build_or_sync_index(tmp_path)
    state = load_index(tmp_path)
    assert state is not None
    loaded = load_index(tmp_path)
    assert loaded is not None
    assert loaded.model_dump(mode="json") == state.model_dump(mode="json")
    # Index JSON is complete and parseable after every atomic replace.
    raw = json.loads(index_path(tmp_path).read_text(encoding="utf-8"))
    assert raw["version"] == 1
    assert "files" in raw


def test_gitignore_and_noncode_files_not_indexed(tmp_path: Path):
    write(tmp_path / ".gitignore", "ignored.py\n")
    write(tmp_path / "ignored.py", "print('no')\n")
    write(tmp_path / "README.md", "# docs\n")
    write(tmp_path / "uv.lock", "locked\n")
    write(tmp_path / "ok.py", "print('yes')\n")
    diff = build_or_sync_index(tmp_path)
    state = load_index(tmp_path)
    assert state is not None
    assert list(state.files) == ["ok.py"]
    assert diff.added == ["ok.py"]


def test_mtime_size_same_but_hash_verification_fastpath(tmp_path: Path):
    target = tmp_path / "main.py"
    write(target, "def f():\n    return 1\n")
    build_or_sync_index(tmp_path)
    first = load_index(tmp_path)
    assert first is not None
    stat = target.stat()
    # Same size and forced-identical mtime, but different bytes: sha256
    # verification must not let the fast path miss this edit.
    target.write_text("def f():\n    return 2\n", encoding="utf-8")
    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    diff = build_or_sync_index(tmp_path)
    second = load_index(tmp_path)
    assert second is not None
    assert diff.modified == ["main.py"]
    assert second.files["main.py"].raw_sha256 != first.files["main.py"].raw_sha256

    # A pure metadata refresh with identical bytes remains unchanged.
    target.write_text("def f():\n    return 2\n", encoding="utf-8")
    diff = build_or_sync_index(tmp_path)
    third = load_index(tmp_path)
    assert third is not None
    assert diff.unchanged == ["main.py"]
    assert third.files["main.py"].raw_sha256 == second.files["main.py"].raw_sha256


def test_context_payload_strict_prefix_truncation_and_omitted_paths():
    from subq_archivist.cache_optimizer import build_context_payload, count_tokens, render_file_block, slot_from_content

    head = slot_from_content("head.py", "h = 1\n", language="python")
    big = slot_from_content("big.py", "alpha beta gamma\n" * 30, language="python")
    small = slot_from_content("small.py", "x = 1\n", language="python")
    slots = {"head.py": head, "big.py": big, "small.py": small}
    head_cost = count_tokens(render_file_block(head))
    big_cost = count_tokens(render_file_block(big))
    small_cost = count_tokens(render_file_block(small))
    # Small would fit after the retained head if the implementation incorrectly
    # skipped over big, but strict prefix truncation must omit big and every later file.
    budget = head_cost + big_cost - 1
    assert budget - head_cost > small_cost
    payload = build_context_payload(slots, ["head.py", "big.py", "small.py"], max_tokens=budget)
    assert "h = 1" in payload
    assert "alpha beta gamma" not in payload
    assert "x = 1" not in payload
    assert "big.py" in payload
    assert "small.py" in payload
    assert "CONTEXT OMITTED" in payload
