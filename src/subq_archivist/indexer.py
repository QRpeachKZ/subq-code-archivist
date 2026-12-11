"""Persistent repository index with blob caching and atomic state writes."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .ast_parser import discover_source_files, language_for_path, parse_source
from .cache_optimizer import ideal_static_order, layout_hash, slot_from_record
from .git_churn import collect_git_churn, compute_volatility, fallback_mtime_ts, update_local_edit_ema
from .models import FileRecord, IndexState, SyncDiff

ARCHIVIST_DIR = ".archivist"
INDEX_FILE = "index.json"
BLOBS_DIR = "blobs"
METRICS_FILE = "metrics.jsonl"


def archivist_dir(repo_path: str | Path) -> Path:
    return Path(repo_path).resolve() / ARCHIVIST_DIR


def index_path(repo_path: str | Path) -> Path:
    return archivist_dir(repo_path) / INDEX_FILE


def blobs_dir(repo_path: str | Path) -> Path:
    return archivist_dir(repo_path) / BLOBS_DIR


def metrics_path(repo_path: str | Path) -> Path:
    return archivist_dir(repo_path) / METRICS_FILE


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fsync_parent_directory(path: Path) -> None:
    """Best-effort directory fsync after atomic replacement.

    Some platforms/filesystems do not support opening or fsyncing directories;
    durability of the replaced file is still guaranteed locally, so those errors
    are intentionally non-fatal.
    """

    try:
        fd = os.open(path.parent, os.O_RDONLY)
    except (AttributeError, OSError):
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_json(path: str | Path, data: dict[str, Any]) -> None:
    """Atomically write formatted JSON using a same-directory temporary file."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        _fsync_parent_directory(target)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def atomic_write_text(path: str | Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        _fsync_parent_directory(target)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def load_index(repo_path: str | Path) -> IndexState | None:
    """Load the persistent index, returning ``None`` when absent or invalid."""

    path = index_path(repo_path)
    if not path.exists():
        return None
    try:
        return IndexState.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_index(index: IndexState, repo_path: str | Path | None = None) -> None:
    """Atomically persist an index state."""

    root = Path(repo_path or index.repo_path).resolve()
    index.updated_at = datetime.now(timezone.utc).isoformat()
    atomic_write_json(index_path(root), index.model_dump(mode="json"))


def blob_path(repo_path: str | Path, code_sha256: str) -> Path:
    return blobs_dir(repo_path) / f"{code_sha256}.txt"


def write_blob(repo_path: str | Path, code_sha256: str, stripped_code: str) -> None:
    path = blob_path(repo_path, code_sha256)
    if not path.exists():
        atomic_write_text(path, stripped_code)


def read_blob(repo_path: str | Path, code_sha256: str) -> str | None:
    try:
        return blob_path(repo_path, code_sha256).read_text(encoding="utf-8")
    except OSError:
        return None


def _new_state(root: Path) -> IndexState:
    return IndexState(repo_path=str(root))


def _record_for_file(
    root: Path,
    path: Path,
    rel: str,
    language: str,
    raw: bytes,
    raw_sha256: str,
    strip_docstrings: bool,
    churn_count: int,
    churn_ts: float | None,
    previous: FileRecord | None,
    edited: bool,
    max_commit_count: int,
) -> FileRecord:
    parsed = parse_source(raw, language, strip_docstrings=strip_docstrings)
    code_sha = sha256_text(parsed.stripped_code)
    write_blob(root, code_sha, parsed.stripped_code)
    stat = path.stat()
    last_ts = churn_ts if churn_ts is not None else fallback_mtime_ts(path)
    ema = update_local_edit_ema(previous.local_edit_ema if previous else 0.0, edited)
    volatility = compute_volatility(
        churn_count,
        last_ts,
        ema,
        max_commit_count=max_commit_count,
    )
    return FileRecord(
        path=rel,
        language=language,
        raw_sha256=raw_sha256,
        code_sha256=code_sha,
        raw_tokens=parsed.raw_tokens,
        stripped_tokens=parsed.stripped_tokens,
        mtime_ns=stat.st_mtime_ns,
        size=stat.st_size,
        symbols=parsed.symbols,
        commit_count=churn_count,
        last_commit_ts=last_ts,
        local_edit_ema=ema,
        volatility_score=volatility,
    )


def build_or_sync_index_with_state(
    repo_path: str | Path = ".",
    strip_docstrings: bool = False,
    max_tokens: int = 3_850_000,
) -> tuple[IndexState, SyncDiff]:
    """Build or incrementally synchronize the persistent repository index.

    Every candidate is sha256-verified, while unchanged files use the
    ``(mtime_ns, size)`` fast path to avoid AST parsing. If the raw digest is
    unchanged only stat metadata is updated; otherwise just that file is parsed
    and its stripped blob cached.
    """

    root = Path(repo_path).resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"repository path does not exist or is not a directory: {root}")
    archivist_dir(root).mkdir(parents=True, exist_ok=True)
    blobs_dir(root).mkdir(parents=True, exist_ok=True)

    state = load_index(root) or _new_state(root)
    state.repo_path = str(root)
    previous_files = dict(state.files)
    source_paths = discover_source_files(root)
    relative_paths = [path.relative_to(root).as_posix() for path in source_paths]
    current_set = set(relative_paths)
    previous_set = set(previous_files)

    added: list[str] = []
    modified: list[str] = []
    unchanged: list[str] = []
    deleted = sorted(previous_set - current_set)

    processing_config_changed = state.strip_docstrings != strip_docstrings
    churn = collect_git_churn(root)
    max_commit_count = max((entry.commit_count for entry in churn.values()), default=0)
    records: dict[str, FileRecord] = {}

    for path, rel in zip(source_paths, relative_paths):
        language = language_for_path(path)
        if language is None:
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        previous = previous_files.get(rel)
        churn_entry = churn.get(rel)
        commit_count = churn_entry.commit_count if churn_entry else 0
        commit_ts = churn_entry.last_commit_ts if churn_entry else None
        last_ts = commit_ts if commit_ts is not None else stat.st_mtime

        try:
            raw = path.read_bytes()
        except OSError:
            continue
        raw_sha = sha256_bytes(raw)
        if (
            previous is not None
            and previous.mtime_ns == stat.st_mtime_ns
            and previous.size == stat.st_size
            and previous.raw_sha256 == raw_sha
            and not processing_config_changed
        ):
            # Fast path: hash-verified unchanged files reuse AST symbols/blobs.
            ema = update_local_edit_ema(previous.local_edit_ema, False)
            record = previous.model_copy(
                update={
                    "commit_count": commit_count,
                    "last_commit_ts": last_ts,
                    "local_edit_ema": ema,
                    "volatility_score": compute_volatility(
                        commit_count, last_ts, ema, max_commit_count=max_commit_count
                    ),
                }
            )
            records[rel] = record
            unchanged.append(rel)
            continue

        if previous is not None and previous.raw_sha256 == raw_sha and not processing_config_changed:
            # mtime/size changed but bytes did not; still no AST work required.
            ema = update_local_edit_ema(previous.local_edit_ema, False)
            record = previous.model_copy(
                update={
                    "mtime_ns": stat.st_mtime_ns,
                    "size": stat.st_size,
                    "commit_count": commit_count,
                    "last_commit_ts": last_ts,
                    "local_edit_ema": ema,
                    "volatility_score": compute_volatility(
                        commit_count, last_ts, ema, max_commit_count=max_commit_count
                    ),
                }
            )
            records[rel] = record
            unchanged.append(rel)
            continue

        edited = previous is not None
        record = _record_for_file(
            root,
            path,
            rel,
            language,
            raw,
            raw_sha,
            strip_docstrings,
            commit_count,
            commit_ts,
            previous,
            edited,
            max_commit_count,
        )
        records[rel] = record
        if previous is None:
            added.append(rel)
        else:
            modified.append(rel)

    # Initial indexes use the ideal cold-to-hot static ordering. Subsequent syncs
    # preserve positions for cache locality and append genuinely new files at tail;
    # the optimizer can later decide whether a paid reorder is worthwhile.
    if state.ordered_paths:
        ordered = [path for path in state.ordered_paths if path in records]
        ordered.extend(
            sorted(
                (path for path in records if path not in set(ordered)),
                key=lambda path: (records[path].volatility_score, path),
            )
        )
    else:
        slots = {path: slot_from_record(record) for path, record in records.items()}
        ordered = ideal_static_order(slots)

    state.strip_docstrings = strip_docstrings
    state.files = dict(sorted(records.items()))
    state.ordered_paths = ordered
    state.base_layout_hash = layout_hash(ordered, {path: slot_from_record(record) for path, record in records.items()})

    diff = SyncDiff(
        added=sorted(added),
        modified=sorted(modified),
        deleted=deleted,
        unchanged=sorted(unchanged),
    )
    save_index(state, root)

    # ``max_tokens`` is intentionally not enforced during indexing: the index is
    # complete local metadata, while context rendering performs hot-tail omission.
    return state, diff


def build_or_sync_index(
    repo_path: str | Path = ".",
    strip_docstrings: bool = False,
    max_tokens: int = 3_850_000,
) -> SyncDiff:
    """Build/synchronize the persistent index and return the file-level diff."""

    _state, diff = build_or_sync_index_with_state(
        repo_path, strip_docstrings=strip_docstrings, max_tokens=max_tokens
    )
    return diff


def sync_index(
    repo_path: str | Path = ".",
    strip_docstrings: bool = False,
    max_tokens: int = 3_850_000,
) -> SyncDiff:
    """Alias matching the terminology in the specification."""

    return build_or_sync_index(repo_path, strip_docstrings=strip_docstrings, max_tokens=max_tokens)


def materialize_file_slots(state: IndexState, repo_path: str | Path | None = None):
    """Return ordered ``FileSlot`` objects with stripped blob contents populated."""

    from .cache_optimizer import FileSlot

    root = Path(repo_path or state.repo_path).resolve()
    slots: dict[str, FileSlot] = {}
    from .cache_optimizer import slot_from_record

    for path, record in state.files.items():
        content = read_blob(root, record.code_sha256) or ""
        slots[path] = slot_from_record(record, content)
    return slots


def index_summary(state: IndexState) -> dict[str, Any]:
    """Small JSON-safe summary used by CLI status commands."""

    return {
        "repo_path": state.repo_path,
        "files": len(state.files),
        "ordered_paths": len(state.ordered_paths),
        "tokens": sum(record.stripped_tokens for record in state.files.values()),
        "raw_tokens": sum(record.raw_tokens for record in state.files.values()),
        "symbols": sum(len(record.symbols) for record in state.files.values()),
        "delta_entries": len(state.delta_queue),
        "base_layout_hash": state.base_layout_hash,
        "updated_at": state.updated_at,
        "languages": sorted({record.language for record in state.files.values()}),
    }
