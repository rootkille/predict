"""Durable JSON state I/O — the one way this project reads and writes state.

Every mutable file here (scorecard, paper positions, controller state,
settings) is touched by more than one process: the FastAPI app, the
score_pass / daily_digest / morning_brief subprocesses it spawns, and the
backfill scripts. Three rules make that safe. They live in this module so no
caller has to remember them:

WRITE ATOMICALLY
    Write to a temp file in the SAME directory, flush + fsync, then
    os.replace() over the target. A concurrent reader sees either the old
    file or the new one, never a half-written one. ``write_text`` alone does
    not: it truncates first, so a crash mid-write leaves a 0-byte file.

WRITE UNDER A LOCK
    A sibling ``.lock`` claimed with O_CREAT|O_EXCL. Two processes can then
    never interleave a read-modify-write, so neither silently discards the
    other's update. A lock left behind by a killed process is broken after
    LOCK_STALE_S rather than blocking forever.

NEVER CONFUSE CORRUPT WITH EMPTY
    ``read_json`` raises CorruptState when the file exists but will not
    parse. Every loader here used to swallow that and return an empty
    default — so one truncated write looked exactly like "no history", and
    the NEXT save then overwrote the real history with the empty default.
    That is how a single race could erase the whole calibration evidence
    base, with nothing logged. ``read_json_or_default`` now quarantines the
    unreadable file aside first, so the data survives and the corruption is
    visible in ``corruption_report()`` instead of silent.
"""
from __future__ import annotations

import copy
import json
import os
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

# A lock older than this belongs to a process that died holding it.
LOCK_STALE_S = 60.0
LOCK_ACQUIRE_S = 10.0
LOCK_POLL_S = 0.05


class CorruptState(Exception):
    """A state file exists but cannot be parsed."""

    def __init__(self, path: Path, cause: BaseException):
        self.path = path
        self.cause = cause
        super().__init__(f"{path.name} is present but unreadable: {cause}")


class LockTimeout(Exception):
    """Another process held the lock for longer than LOCK_ACQUIRE_S."""


# Corruption is recorded, never swallowed. The app surfaces this on /api/health
# so a broken state file is visible instead of looking like an empty one.
_CORRUPTIONS: list[dict] = []


def corruption_report() -> list[dict]:
    """Every quarantine event seen by this process, oldest first."""
    return list(_CORRUPTIONS)


def _lock_path(path: Path) -> Path:
    return path.with_name(path.name + ".lock")


@contextmanager
def lock(path: Path, timeout: float = LOCK_ACQUIRE_S) -> Iterator[None]:
    """Exclusive cross-process lock for `path`.

    O_CREAT|O_EXCL is atomic on every filesystem this project runs on,
    including the Docker bind mount — unlike fcntl.flock, which is unreliable
    over network and virtiofs mounts. A lock whose mtime is older than
    LOCK_STALE_S is treated as orphaned and taken over.
    """
    lp = _lock_path(path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(str(lp), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                # st_mtime is wall-clock; the deadline is monotonic. Comparing
                # the two directly makes the age always hugely negative, so an
                # orphaned lock would never be broken and every writer would
                # stall into LockTimeout instead.
                if time.time() - lp.stat().st_mtime > LOCK_STALE_S:
                    lp.unlink()          # orphaned by a dead process
                    continue
            except OSError:
                pass                      # vanished between stat and unlink
            if time.monotonic() > deadline:
                raise LockTimeout(f"could not lock {path.name} in {timeout:g}s")
            time.sleep(LOCK_POLL_S)
            continue
        try:
            os.write(fd, f"{os.getpid()} {datetime.now().isoformat()}".encode())
        finally:
            os.close(fd)
        break
    try:
        yield
    finally:
        try:
            lp.unlink()
        except OSError:
            pass


def _write_json_locked(path: Path, obj: Any, *, indent: int = 2) -> None:
    """write_json's body, for callers already holding the lock.

    The lock is NOT re-entrant — it is an O_EXCL sidecar, so re-acquiring it
    from the same process would spin until LOCK_STALE_S and then raise
    LockTimeout against its own held lock. Everything that writes under a lock
    must come through here.
    """
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=indent)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def write_json(path: Path, obj: Any, *, indent: int = 2) -> None:
    """Atomically write `obj` as JSON to `path`, under `path`'s lock.

    The temp file is created in the same directory so os.replace() is a
    same-filesystem rename (atomic); fsync before the rename so the bytes are
    on disk before any reader can see the new name.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock(path):
        _write_json_locked(path, obj, indent=indent)


def read_json(path: Path, default: Any = None) -> Any:
    """Read JSON from `path`.

    Returns `default` when the file does not exist. Raises CorruptState when
    it exists but will not parse — callers that must not crash should use
    read_json_or_default, which quarantines the bad file instead.
    """
    path = Path(path)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return default
    except OSError as e:
        raise CorruptState(path, e) from e
    if not raw.strip():
        # A 0-byte file is the signature of a pre-atomicity truncated write,
        # not of a genuinely empty state. Do not paper over it.
        raise CorruptState(path, ValueError("file is empty"))
    try:
        return json.loads(raw)
    except (ValueError, TypeError) as e:
        raise CorruptState(path, e) from e


class _Absent:
    """Sentinel: the file does not exist, so there is nothing to return."""

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<absent>"


_ABSENT = _Absent()


def read_json_or_default(path: Path, default: Any) -> Any:
    """read_json, but never raises.

    On corruption the unreadable file is moved aside to
    ``<name>.corrupt-<timestamp>`` BEFORE the default is returned, so the
    data survives for recovery and the following save cannot overwrite it.
    The event is appended to corruption_report().

    The default is returned as a COPY. Callers routinely pass a module-level
    constant (an empty ledger, an empty list) and then mutate what they get
    back; handing back the constant itself would let one caller's append
    become the next caller's starting state — the next update would then find
    a position that is not on disk, skip its duplicate check, and never write
    anything. Only the default is copied; a parsed file is returned as-is.
    """
    path = Path(path)
    try:
        got = read_json(path, _ABSENT)
    except CorruptState as e:
        _CORRUPTIONS.append({
            "ts": datetime.now().isoformat(timespec="seconds"),
            "path": str(path), "error": str(e.cause),
        })
        try:
            aside = path.with_name(
                f"{path.name}.corrupt-{datetime.now():%Y%m%d_%H%M%S}")
            os.replace(path, aside)
            _CORRUPTIONS[-1]["quarantined_to"] = str(aside)
        except OSError as move_err:
            _CORRUPTIONS[-1]["quarantine_error"] = str(move_err)
        return copy.deepcopy(default)
    return copy.deepcopy(default) if got is _ABSENT else got


def quarantine(path: Path, reason: str) -> Path | None:
    """Move an unreadable-in-SPIRIT file aside and record why.

    Used when a file parses but holds the wrong shape — a JSON object where a
    list was expected, a ledger with no positions key. Returning the default
    would let the next save overwrite real history with the empty default,
    which is exactly the silent-data-loss this module exists to prevent.
    Returns the new path, or None when the file could not be moved.
    """
    path = Path(path)
    entry: dict = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "path": str(path), "error": f"bad shape: {reason}",
    }
    _CORRUPTIONS.append(entry)
    try:
        aside = path.with_name(
            f"{path.name}.corrupt-{datetime.now():%Y%m%d_%H%M%S}")
        os.replace(path, aside)
        entry["quarantined_to"] = str(aside)
        return aside
    except OSError as e:
        entry["quarantine_error"] = str(e)
        return None


def update_json(path: Path, fn: Callable[[Any], Any], default: Any) -> Any:
    """Locked read-modify-write: the only safe way to mutate a shared file.

    Reads `path` (or `default` when absent/unreadable), hands the value to
    `fn`, and writes fn's return value back atomically — all inside one lock,
    so a concurrent process cannot interleave and lose an update. `fn` may
    mutate and return the same object, or return a new one.
    """
    path = Path(path)
    with lock(path):
        cur = read_json_or_default(path, default)
        new = fn(cur)
        _write_json_locked(path, new)
        return new