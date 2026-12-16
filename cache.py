"""Local store of downloaded scenes (Design 6.3 SceneCache, 7.2, 8 scenes table).

Only the part of a scene inside the area is downloaded, so each cache entry is
one scene clipped to one grid. The entry key is the scene ID plus the grid and
map detail, and it goes in the scene_id column. Each entry is a compressed
NumPy file; the SQLite table records where it is, its size, a SHA-256 checksum
and when it was last used. The least recently used entries are deleted first
when the cache is over its size limit.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import time
from pathlib import Path

import numpy as np

from area import Grid
from catalogue import SceneRecord
from stack import SceneStack

_BYTES_PER_GB = 1024 ** 3

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS scenes (
    scene_id   TEXT PRIMARY KEY,
    sensor     TEXT,
    tile       TEXT,
    acq_date   TEXT,
    cloud_pct  REAL,
    path       TEXT,
    size_bytes INTEGER,
    checksum   TEXT,
    last_used  REAL
)
"""


def file_checksum(path: str | os.PathLike) -> str:
    """SHA-256 of a file, read in blocks so large files do not fill memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class SceneCache:
    """Downloaded scene windows on disk, indexed in SQLite."""

    def __init__(self, cache_dir: str | os.PathLike, cap_gb: float,
                 db_path: str | os.PathLike | None = None) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cap_gb = float(cap_gb)
        self.db_path = Path(db_path) if db_path else self.cache_dir / "cache.db"
        # The worker thread uses the cache, so the connection may cross threads.
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(_CREATE_TABLE)
        self.conn.commit()

    @staticmethod
    def make_key(scene_id: str, grid: Grid, order: str) -> str:
        """Cache key for one scene clipped to one grid."""
        return f"{scene_id}__{order}__{grid.key()}"

    def lookup(self, key: str) -> SceneStack | None:
        """The cached stack, or None. Updates last_used. Damaged entries are removed."""
        row = self.conn.execute("SELECT * FROM scenes WHERE scene_id = ?", (key,)).fetchone()
        if row is None:
            return None
        path = row["path"]
        if not path or not os.path.isfile(path) or file_checksum(path) != row["checksum"]:
            self._remove(key, path)
            return None
        self.conn.execute("UPDATE scenes SET last_used = ? WHERE scene_id = ?",
                          (time.time(), key))
        self.conn.commit()
        return self._load(path)

    def add(self, key: str, record: SceneRecord, stack: SceneStack) -> str:
        """Save a stack and insert its cache row. Returns the file path."""
        final = self.cache_dir / f"{_safe_name(key)}.npz"
        temp = self.cache_dir / f"{_safe_name(key)}.tmp.npz"
        np.savez_compressed(
            temp,
            bands=stack.bands,
            valid_mask=stack.valid_mask,
            band_names=np.array(stack.band_names),
            grid=np.array(stack.transform.to_list(), dtype=np.float64),
            order=np.array(stack.order),
        )
        # Rename only once the file is complete, so a crash never leaves half a file.
        os.replace(temp, final)
        self.conn.execute(
            "INSERT OR REPLACE INTO scenes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (key, record.sensor, record.tile, record.acq_date, record.cloud_pct,
             str(final), final.stat().st_size, file_checksum(final), time.time()),
        )
        self.conn.commit()
        return str(final)

    def total_bytes(self) -> int:
        """Size of every cached file, in bytes."""
        total = self.conn.execute("SELECT SUM(size_bytes) FROM scenes").fetchone()[0]
        return int(total or 0)

    def evict_lru(self, keep: set[str] | None = None) -> list[str]:
        """Delete least recently used entries until under the cap. Never deletes keep."""
        keep = keep or set()
        cap_bytes = self.cap_gb * _BYTES_PER_GB
        total = self.total_bytes()
        evicted: list[str] = []
        rows = self.conn.execute(
            "SELECT scene_id, path, size_bytes FROM scenes ORDER BY last_used ASC"
        ).fetchall()
        for row in rows:
            if total <= cap_bytes:
                break
            if row["scene_id"] in keep:
                continue
            self._remove(row["scene_id"], row["path"])
            total -= row["size_bytes"] or 0
            evicted.append(row["scene_id"])
        return evicted

    def close(self) -> None:
        self.conn.close()

    def _remove(self, key: str, path: str | None) -> None:
        if path and os.path.isfile(path):
            os.remove(path)
        self.conn.execute("DELETE FROM scenes WHERE scene_id = ?", (key,))
        self.conn.commit()

    @staticmethod
    def _load(path: str) -> SceneStack:
        with np.load(path) as data:
            grid = Grid.from_list(data["grid"])
            return SceneStack(
                bands=data["bands"],
                band_names=tuple(str(name) for name in data["band_names"]),
                valid_mask=data["valid_mask"],
                transform=grid,
                resolution=grid.resolution,
                order=str(data["order"]),
            )


def _safe_name(key: str) -> str:
    """A file name made only of safe characters."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in key)
