"""SQLite access for the api service.

Stdlib ``sqlite3`` and hand-written SQL rather than an ORM. The schema is ten
tables of flat columns (``schema.sql``); an ORM would add a dependency, a
migration tool and a query language to learn, in exchange for nothing this
service needs.

**Every connection sets ``foreign_keys = ON``.** SQLite defaults it off, per
connection, silently -- so ``ON DELETE CASCADE`` on ``health_metric`` does
nothing unless each connection asks. A rig that accumulates orphaned metric
rows would look fine until someone counted them.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA = Path(__file__).with_name("schema.sql")

#: Where the database lives. Overridden by ``API_DB`` so the container can put
#: it on a mounted volume without the code knowing.
DEFAULT_DB = Path(os.environ.get("API_DB", "data/ionograms.sqlite3"))

#: Root the ``sounding.path`` column is relative to. Stored relative because
#: the same database is read from the host and from inside a container, which
#: mount the archive at different paths.
ARCHIVE_ROOT = Path(os.environ.get("ARCHIVE_ROOT", "."))


def build_id() -> str:
    """Which build of this code is running, for a row to carry.

    Read at call time rather than bound at import, because a test needs to be
    able to set it and because nothing here is hot enough to care.

    The value comes from the same build-args `Dockerfile.api` has always
    stamped and `Dockerfile.train` now does too. Outside a container both are
    unset and this says ``source``, which is the honest answer for a checkout
    run by hand -- not ``unknown``, which is what an image built without
    ``--build-arg`` reports and is a different situation.

    This exists because the services do **not** update together. `api` and
    `watch` carry the watchtower label and update themselves; `trainer`,
    `registrar` and `infer` do not, by design -- restarting a trainer mid-fit
    would abort the job. So the api can offer a feature the worker cannot
    execute, and the worker's refusal describes its own code accurately while
    saying nothing about the skew. A build id on the row is the missing half
    of that sentence.
    """
    sha = os.environ.get("API_BUILD_SHA", "")
    if not sha:
        return "source"
    return sha[:12]


def time_bound(value: str | None, *, end: bool = False) -> str | None:
    """Normalize a ``from``/``to`` bound to the spelling ``datetime`` is stored in.

    ``sounding.datetime`` holds ``2026-08-09 00:00:00.009633`` -- a **space**
    separator -- and SQLite compares these as text, character by character.
    Two consequences, and both answer the wrong question in silence rather
    than raising:

    * **An ISO bound excludes the day it names.** Space is 0x20 and ``T`` is
      0x54, so ``'2026-08-09 00:00:00' >= '2026-08-09T00:00:00'`` is false.
      ``from=2026-08-09T00:00:00`` returned nothing at all.
    * **A bare date truncates as an upper bound.** ``'2026-08-09'`` is a prefix
      of every timestamp on that day, and a prefix sorts first, so
      ``to=2026-08-09`` dropped all of the 9th. As a *lower* bound the same
      property is what makes it work, which is why this went unnoticed.

    The same trap one level down: **a whole-second upper bound excludes its own
    second**, because ``'…23:59:59.999999'`` is longer than ``'…23:59:59'`` with
    the same prefix and so compares greater. Timestamps here carry
    microseconds, so ``to=2026-08-09T23:59:59`` dropped the last second of the
    day -- and every sounding in it.

    So ``T`` becomes a space; a date with no time becomes the first or last
    instant of that day; and a whole-second upper bound is extended to cover
    the microseconds inside it. A partial time (``2026-08-09 10``) is passed
    through as written -- padding it would mean guessing which field was
    meant, and the guess is wrong often enough to be worse than the literal
    reading.
    """
    if not value:
        return None
    text = value.strip().replace("T", " ")
    if len(text) == 10:                       # YYYY-MM-DD, no time
        # Microseconds are the finest thing stored, so this is the last
        # instant of the day that any row can carry.
        return f"{text} 23:59:59.999999" if end else f"{text} 00:00:00"
    if end and len(text) == 19 and "." not in text:
        return f"{text}.999999"               # YYYY-MM-DD HH:MM:SS
    return text


#: The spelling of ``received_at`` and friends. Named so that anything
#: comparing against those columns -- a retention cutoff, say -- formats its
#: own timestamp the identical way; these are compared as text.
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def utcnow() -> str:
    """ISO-8601 UTC, second resolution, with the ``Z``.

    One spelling of "now" for the whole service. Mixing naive local timestamps
    into a table that also holds station-reported UTC is the kind of thing that
    reads correctly for months and then produces a negative age.
    """
    return datetime.now(timezone.utc).strftime(TIME_FORMAT)


#: WAL size, in bytes, past which `/healthz` says ``ok: false``. SQLite's own
#: checkpoint restarts the WAL every thousand pages, so a healthy one stays
#: near the size of its largest transaction; one past a gigabyte is held by a
#: reader nothing is releasing, which on 2026-11-24 grew to 215 GB unseen.
WAL_ALARM_BYTES = int(os.environ.get("WAL_ALARM_BYTES", str(1 << 30)))


def wal_bytes(path: str | Path | None = None) -> int:
    """Size of the database's WAL file, or 0 when there is none."""
    wal = Path(f"{Path(path or DEFAULT_DB)}-wal")
    return wal.stat().st_size if wal.exists() else 0


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    path = Path(path or DEFAULT_DB)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


#: Columns added to tables that already exist somewhere. ``schema.sql`` uses
#: ``CREATE TABLE IF NOT EXISTS``, which does exactly nothing to a table that
#: is already there -- so a new column reaches a fresh database and never
#: reaches the one on the station, which is the only database that matters.
#:
#: Kept as a list rather than a migration framework, per this module's opening
#: paragraph: adding a nullable column is one statement, and the guard is one
#: ``PRAGMA``. When this list grows past a dozen the trade has changed and it
#: is worth revisiting; it has two entries.
ADDED_COLUMNS = (
    ("train_job", "worker", "TEXT"),
    ("infer_job", "worker", "TEXT"),
    ("sounding", "chirp_rate", "REAL"),
    ("forecast", "input_measured", "REAL"),
    ("config_epoch", "config_hash", "TEXT"),
    ("score", "r2", "REAL"),
)


def _add_missing_columns(conn: sqlite3.Connection) -> list[str]:
    """Apply :data:`ADDED_COLUMNS` to tables that lack them. Idempotent."""
    applied = []
    for table, column, kind in ADDED_COLUMNS:
        try:
            present = {r["name"] for r in
                       conn.execute(f"PRAGMA table_info({table})")}
        except sqlite3.Error:                  # pragma: no cover - defensive
            continue
        if not present or column in present:
            # No table at all means `schema.sql` just created it with the
            # column already in place, or this database predates the feature
            # entirely. Neither wants an ALTER.
            continue
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
        applied.append(f"{table}.{column}")
    return applied


def _forget_invented_distances(conn: sqlite3.Connection) -> int:
    """Clear the 20015 km every unregistered circuit was stored with.

    `geometry.great_circle_km` turned NaN coordinates into half the Earth's
    circumference until 2026-09-29, and ingest stored it. The coordinates
    themselves went in as NULL, so the rows that carry the invented number are
    exactly those with a NULL end and a distance. Idempotent: once cleared,
    nothing matches, and a row ingested since never had one.
    """
    try:
        cur = conn.execute(
            "UPDATE sounding SET path_km = NULL WHERE path_km IS NOT NULL"
            " AND (tx_lat IS NULL OR tx_lon IS NULL"
            "      OR rx_lat IS NULL OR rx_lon IS NULL)")
    except sqlite3.Error:                      # pragma: no cover - defensive
        return 0
    return cur.rowcount


def init(conn: sqlite3.Connection) -> sqlite3.Connection:
    """Create anything missing. Safe to call on every start."""
    conn.executescript(SCHEMA.read_text(encoding="utf-8"))
    _add_missing_columns(conn)
    _forget_invented_distances(conn)
    conn.commit()
    return conn


@contextmanager
def session(path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = init(connect(path))
    try:
        yield conn
    finally:
        conn.close()


def rows(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> list[dict]:
    return [dict(r) for r in conn.execute(sql, params).fetchall()]


def one(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> dict | None:
    row = conn.execute(sql, params).fetchone()
    return dict(row) if row else None


# --------------------------------------------------------------------------
# Health
# --------------------------------------------------------------------------

def store_health(conn: sqlite3.Connection, station: str, document: dict) -> int:
    """Record one pushed health document and its metrics.

    The raw document is kept verbatim alongside the exploded metrics. The
    columns are for querying; the blob is so a document written by a newer
    agent than this server is never silently truncated to the fields this
    version happens to know about.
    """
    with conn:
        cur = conn.execute(
            "INSERT INTO health_report"
            " (station, received_at, reported_at, healthy, agent_version, document)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (station, utcnow(), document.get("timestamp"),
             _tri(document.get("healthy")), document.get("agent_version"),
             json.dumps(document, sort_keys=True)),
        )
        report_id = int(cur.lastrowid)

        for metric in document.get("metrics", []) or []:
            conn.execute(
                "INSERT OR REPLACE INTO health_metric"
                " (report_id, name, value, ok, detail) VALUES (?, ?, ?, ?, ?)",
                (report_id, str(metric.get("name")),
                 None if metric.get("value") is None else str(metric.get("value")),
                 _tri(metric.get("ok")), metric.get("detail") or ""),
            )
    return report_id


def _tri(value: Any) -> int | None:
    """Bool to integer, preserving None.

    ``int(None)`` raises and ``bool(None)`` is False; the second is the
    dangerous one, because it turns "could not measure" into "failing".
    """
    return None if value is None else int(bool(value))


def latest_health(conn: sqlite3.Connection, station: str) -> dict | None:
    return one(conn,
               "SELECT * FROM health_report WHERE station = ?"
               " ORDER BY received_at DESC, id DESC LIMIT 1", (station,))


def metrics_for(conn: sqlite3.Connection, report_id: int) -> list[dict]:
    return rows(conn, "SELECT name, value, ok, detail FROM health_metric"
                      " WHERE report_id = ? ORDER BY name", (report_id,))


def stations(conn: sqlite3.Connection) -> list[str]:
    """Every station that has ever reported, plus any that has a command."""
    seen = {r["station"] for r
            in rows(conn, "SELECT DISTINCT station FROM health_report")}
    seen |= {r["station"] for r in rows(conn, "SELECT DISTINCT station FROM command")}
    return sorted(seen)


def forget_station(conn: sqlite3.Connection, station: str) -> dict:
    """Drop a station's health reports, commands and previews. Returns what went.

    The two tables :func:`stations` reads, plus the pictures that hang off the
    panel they build, because the point is to
    remove the console panel of a receiver that has been renamed or retired --
    one that will never push again, and whose permanently STALE panel trains
    the reader to ignore a colour that means something on the others.

    **Not the identifications, not the configuration epochs.** A transmitter
    row is a human judgement with its evidence attached, and a config epoch is
    what ``sounding.config_epoch_id`` points at -- deleting either to tidy a
    panel would destroy the provenance of products already on disk. They
    survive under the old station name and can be moved to the new one; the
    counts are returned so a caller can say what stayed behind.
    """
    kept = {
        "transmitters": len(transmitters(conn, station)),
        "config_epochs": (one(conn, "SELECT COUNT(*) AS n FROM config_epoch"
                                    " WHERE station = ?", (station,))
                          or {"n": 0})["n"],
    }
    # `health_metric` cascades from `health_report`, but only while
    # `PRAGMA foreign_keys` is on -- it is per connection, and a maintenance
    # script that forgot it would leave the metrics orphaned and invisible.
    with conn:
        conn.execute("DELETE FROM health_metric WHERE report_id IN"
                     " (SELECT id FROM health_report WHERE station = ?)", (station,))
        reports = conn.execute("DELETE FROM health_report WHERE station = ?",
                               (station,)).rowcount
        commands = conn.execute("DELETE FROM command WHERE station = ?",
                                (station,)).rowcount
        previews = conn.execute("DELETE FROM station_preview WHERE station = ?",
                                (station,)).rowcount
        conn.execute("DELETE FROM sounder_block WHERE station = ?", (station,))
    return {"health_reports": reports, "commands": commands,
            "previews": previews, "kept": kept}


#: Every table keyed by a station's agent name, with the columns its rows are
#: unique on. A row the new name already holds under the same key is the newer
#: copy -- the agent that reports under the new name sent it -- so it stays and
#: the old one goes. `transmitter` is the exception: an identification is a
#: human judgement, and two of them for one code are a conflict to resolve, not
#: a duplicate to drop.
STATION_KEYS = {
    "config_epoch": (),
    "health_report": (),
    "command": (),
    "transmitter": (),
    "sounder_block": ("station",),
    "sounder_literals": ("station", "config_hash"),
    "station_preview": ("station", "tx"),
    "live_summary": ("station", "tx", "t0"),
}

STATION_TABLES = tuple(STATION_KEYS)


def receivers(conn: sqlite3.Connection, station: str) -> tuple[str, ...]:
    """The `rx` names in product files that are this station's own.

    Those `rename_station` recorded, or the station's own name alone.
    """
    found = conn.execute("SELECT rx FROM station_receiver WHERE station = ?"
                         " ORDER BY rx", (station,)).fetchall()
    return tuple(row[0] for row in found) or (station,)


def receiver_clause(conn: sqlite3.Connection, station: str,
                    column: str = "rx") -> tuple[str, tuple[str, ...]]:
    """``column IN (...)`` over the station's receivers, with its parameters."""
    names = receivers(conn, station)
    return "%s IN (%s)" % (column, ",".join("?" * len(names))), names


def station_rows(conn: sqlite3.Connection, station: str) -> dict[str, int]:
    """How many rows each station-keyed table holds under this name."""
    return {table: conn.execute(f"SELECT COUNT(*) FROM {table} WHERE station = ?",
                                (station,)).fetchone()[0]
            for table in STATION_TABLES}


def rename_station(conn: sqlite3.Connection, old: str, new: str) -> dict[str, int]:
    """Move everything kept under an agent's name to a new one. Returns the counts.

    The product files keep the `rx` they were written with, so the receivers
    `old` owned become `new`'s, beside `new`'s own name. Refuses a name that
    holds nothing, which is a typo, and a transmitter both names identified.
    One transaction: it lands whole or not at all.
    """
    if old == new:
        raise ValueError(f"cannot rename station {old!r} to itself")
    moved = station_rows(conn, old)
    owned = receivers(conn, old)
    if not any(moved.values()) and owned == (old,):
        raise ValueError(f"nothing is kept under station {old!r}")
    clash = conn.execute(
        "SELECT a.code FROM transmitter a JOIN transmitter b ON b.station = ?"
        " AND (b.code = a.code OR b.sounder_id = a.sounder_id)"
        " WHERE a.station = ?", (new, old)).fetchall()
    if clash:
        raise ValueError("station %r already identified %s, as %r did; resolve "
                         "that on the Sources page first"
                         % (new, ", ".join(sorted({r[0] for r in clash})), old))
    with conn:
        for table, key in STATION_KEYS.items():
            verb = "UPDATE OR IGNORE" if key else "UPDATE"
            conn.execute(f"{verb} {table} SET station = ? WHERE station = ?",
                         (new, old))
            conn.execute(f"DELETE FROM {table} WHERE station = ?", (old,))
        conn.executemany("INSERT OR IGNORE INTO station_receiver (station, rx)"
                         " VALUES (?, ?)",
                         [(new, rx) for rx in {*owned, *receivers(conn, new)}])
        conn.execute("DELETE FROM station_receiver WHERE station = ?", (old,))
    return moved


def backup(path: Path) -> Path:
    """A consistent copy beside the database, via SQLite's own backup API.

    Not `cp`: the database runs in WAL mode, so a file copy taken while the api
    is writing can land mid-transaction and is not guaranteed to open.
    """
    target = path.with_name("%s.bak-%s" % (
        path.name, datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
    source = sqlite3.connect(str(path))
    try:
        with sqlite3.connect(str(target)) as dest:
            source.backup(dest)
    finally:
        source.close()
    return target


# --------------------------------------------------------------------------
# Previews (services/agent/preview.py)
# --------------------------------------------------------------------------

#: How long a circuit's thumbnail outlives its last push. Long enough that a
#: transmitter sounded once a day is not swept between soundings; short enough
#: that a renamed or retired one does not leave a picture up forever, which is
#: the same failure `forget_station` exists to fix one level up.
PREVIEW_RETENTION_DAYS = 7


SUMMARY_FIELDS = ("tx", "t0", "source", "f_lo_mhz", "f_step_mhz", "columns",
                  "range_lo_km", "range_step_km", "rows", "km_per_ms", "snr", "pdp")


def keep_summary(conn: sqlite3.Connection, station: str, summary: dict) -> None:
    """Store one sounding's summary; a live one replaces an archived one, never back."""
    with conn:
        conn.execute(
            "INSERT INTO live_summary (station, %s) VALUES (?, %s)"
            " ON CONFLICT(station, tx, t0) DO UPDATE SET %s"
            " WHERE excluded.source = 'live' OR live_summary.source = 'archive'"
            % (", ".join(SUMMARY_FIELDS), ", ".join("?" * len(SUMMARY_FIELDS)),
               ", ".join("%s = excluded.%s" % (k, k) for k in SUMMARY_FIELDS[2:])),
            (station, *[round(summary[k]) if k == "t0" else summary[k]
                        for k in SUMMARY_FIELDS]))


def summaries(conn: sqlite3.Connection, station: str, tx: str, since: float,
              until: float, limit: int) -> list[dict]:
    """One transmitter's summaries from ``since`` to ``until``, oldest first."""
    return rows(conn, "SELECT %s FROM live_summary WHERE station = ? AND tx = ?"
                " AND t0 BETWEEN ? AND ? ORDER BY t0 LIMIT ?"
                % ", ".join(SUMMARY_FIELDS), (station, tx, since, until, limit))


def earliest_summary(conn: sqlite3.Connection, station: str, tx: str) -> int | None:
    found = one(conn, "SELECT MIN(t0) AS t0 FROM live_summary"
                " WHERE station = ? AND tx = ?", (station, tx))
    return found["t0"] if found else None


def summary_days(conn: sqlite3.Connection, station: str) -> dict:
    """How many summaries each transmitter has on each UTC day."""
    out: dict = {}
    for row in rows(conn, "SELECT tx, date(t0, 'unixepoch') AS day, COUNT(*) AS n"
                    " FROM live_summary WHERE station = ? GROUP BY tx, day",
                    (station,)):
        out.setdefault(row["tx"], {})[row["day"]] = row["n"]
    return out


def save_preview(conn: sqlite3.Connection, station: str, tx: str,
                 image: bytes, **meta: Any) -> None:
    """Store, or replace, one station's newest picture of one transmitter.

    An upsert on ``(station, tx)``: this table is a live view and the newest
    picture is the only one worth keeping. The retention sweep runs here rather
    than on a timer because a push is the only moment this table is written at
    all -- a separate scheduler for a handful of rows would be more machinery
    than the problem.
    """
    with conn:
        conn.execute(
            "INSERT INTO station_preview"
            " (station, tx, t0, received_at, width, height, freq_lo_hz,"
            "  freq_hi_hz, range_lo_m, range_hi_m, cropped, image)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(station, tx) DO UPDATE SET"
            "   t0 = excluded.t0, received_at = excluded.received_at,"
            "   width = excluded.width, height = excluded.height,"
            "   freq_lo_hz = excluded.freq_lo_hz, freq_hi_hz = excluded.freq_hi_hz,"
            "   range_lo_m = excluded.range_lo_m, range_hi_m = excluded.range_hi_m,"
            "   cropped = excluded.cropped, image = excluded.image",
            (station, tx, meta.get("t0"), utcnow(),
             meta.get("width"), meta.get("height"),
             meta.get("freq_lo_hz"), meta.get("freq_hi_hz"),
             meta.get("range_lo_m"), meta.get("range_hi_m"),
             _tri(meta.get("cropped")), sqlite3.Binary(image)),
        )
        conn.execute(
            "DELETE FROM station_preview WHERE received_at < ?",
            ((datetime.now(timezone.utc)
              - timedelta(days=PREVIEW_RETENTION_DAYS)).strftime(TIME_FORMAT),))


def previews(conn: sqlite3.Connection, station: str) -> list[dict]:
    """Every circuit's preview metadata for one station -- **without the image**.

    The console renders one panel per station on every 15 s refresh; carrying
    the PNGs through that query would put a few hundred kilobytes of image into
    the HTML render path to decide where to put an ``<img>`` tag.
    """
    return rows(conn,
                "SELECT station, tx, t0, received_at, width, height,"
                " freq_lo_hz, freq_hi_hz, range_lo_m, range_hi_m, cropped"
                " FROM station_preview WHERE station = ?"
                " ORDER BY t0 DESC, tx", (station,))


def preview_image(conn: sqlite3.Connection, station: str,
                  tx: str) -> bytes | None:
    row = one(conn, "SELECT image FROM station_preview"
                    " WHERE station = ? AND tx = ?", (station, tx))
    return None if row is None else bytes(row["image"])


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def enqueue(conn: sqlite3.Connection, station: str, name: str,
            params: dict | None = None, issued_by: str = "web") -> str:
    import uuid

    command_id = uuid.uuid4().hex
    with conn:
        conn.execute(
            "INSERT INTO command (id, station, name, params, issued_at, issued_by)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (command_id, station, name, json.dumps(params or {}), utcnow(), issued_by),
        )
    return command_id


def take_pending(conn: sqlite3.Connection, station: str,
                 limit: int = 10) -> list[dict]:
    """Undelivered commands for one station, marked delivered as they go out.

    Marking on delivery rather than on acknowledgement is what stops a command
    that fails from being handed out forever. The agent acknowledges failures
    explicitly, so a command that vanishes without an ack stays visible in the
    UI as delivered-but-unacked, which is the state a human should look at.
    """
    pending = rows(conn,
                   "SELECT * FROM command WHERE station = ? AND delivered_at IS NULL"
                   " ORDER BY issued_at LIMIT ?", (station, limit))
    if pending:
        with conn:
            conn.executemany("UPDATE command SET delivered_at = ? WHERE id = ?",
                             [(utcnow(), c["id"]) for c in pending])
    return pending


def count_pending(conn: sqlite3.Connection, station: str) -> int:
    """How many commands wait for one station, handing none of them out.

    The live feed's reply carries this so the agent can pull within seconds
    instead of on the health loop's minute. Counting rather than taking is the
    point: :func:`take_pending` marks what it returns delivered, and the reply
    to a post of columns is no place to deliver a stop.
    """
    return one(conn, "SELECT COUNT(*) AS n FROM command"
                     " WHERE station = ? AND delivered_at IS NULL", (station,))["n"]


def acknowledge(conn: sqlite3.Connection, command_id: str, results: list) -> bool:
    ok = all(bool(r.get("ok")) for r in results) if results else False
    with conn:
        cur = conn.execute(
            "UPDATE command SET acked_at = ?, ok = ?, results = ? WHERE id = ?",
            (utcnow(), int(ok), json.dumps(results), command_id))
    known = cur.rowcount > 0
    if known:
        _journal_epoch(conn, command_id, results)
    return known


def _journal_epoch(conn: sqlite3.Connection, command_id: str,
                   results: list) -> int | None:
    """Open a `config_epoch` if this acknowledgement says the ini was rewritten.

    Architecture sec. 2.5: "Control endpoints touching acquisition parameters
    write a `config_epoch` row so every sounding can be attributed to the
    configuration that produced it." The agent hands back a ``journal`` on the
    one result that did the write, and that result is the trigger -- not the
    command's overall ``ok``.

    The distinction is load-bearing. ``apply_and_restart`` is stop, write,
    start; if the *start* fails the command is not ok, but the file on the
    station has already changed and anything it records from now on was
    recorded under the new configuration. Keying the epoch off the overall
    result would leave those soundings attributed to a configuration that no
    longer exists.
    """
    for result in results or []:
        if not isinstance(result, dict) or not result.get("ok"):
            continue
        journal = result.get("journal")
        if not isinstance(journal, dict) or not journal.get("changes"):
            continue
        row = one(conn, "SELECT station, issued_by FROM command WHERE id = ?",
                  (command_id,))
        if row is None:                                       # pragma: no cover
            return None
        return record_epoch(
            conn, row["station"], journal["changes"],
            changed_by=row["issued_by"],
            note=f"command {command_id}: {result.get('detail', '')}".strip(),
            config_hash=journal.get("config_hash"))
    return None


def recent_commands(conn: sqlite3.Connection, station: str,
                    limit: int = 20) -> list[dict]:
    return rows(conn, "SELECT * FROM command WHERE station = ?"
                      " ORDER BY issued_at DESC LIMIT ?", (station, limit))


# --------------------------------------------------------------------------
# Verified transmitters
# --------------------------------------------------------------------------

def next_sounder_id(conn: sqlite3.Connection, station: str) -> int:
    """The next free chirpsounder2 ``id`` for this receiver, counting from 1.

    Reuses nothing. An id freed by deleting a transmitter stays free, because
    products already on disk carry it in their file names and handing it to a
    different transmitter would make two sites share one number in one
    archive.
    """
    row = one(conn, "SELECT MAX(sounder_id) AS top FROM transmitter"
                    " WHERE station = ?", (station,))
    return int((row or {}).get("top") or 0) + 1


def save_transmitter(conn: sqlite3.Connection, station: str, code: str,
                     timings: list, *, name: str | None = None,
                     sounder_id: int | None = None,
                     evidence: Any = None, verified_by: str = "web",
                     note: str | None = None) -> dict:
    """Record, or re-record, one identified transmitter for one receiver.

    An upsert on ``(station, code)``. Re-identifying is the normal case, not an
    error: the operator watches a census for a few days and narrows the slots,
    and the second save is the better one. What is *not* overwritten silently
    is the provenance -- ``verified_at`` and ``verified_by`` move with the
    timings, so the record always says when the current numbers were chosen.

    The entries are normalised on the way in, so what is stored is exactly what
    the ini will receive: ``transmit_name`` is the code and ``id`` is this
    transmitter's ``sounder_id``, whatever the caller sent. Those two fields
    are read by ``calc_ionograms.py`` with a bare subscript, and letting a
    caller set them independently is how they come to disagree with the record
    they are supposed to name.
    """
    existing = transmitter(conn, station, code)
    if sounder_id is None:
        sounder_id = (existing["sounder_id"] if existing
                      else next_sounder_id(conn, station))
    entries = [dict(entry, id=int(sounder_id), transmit_name=code)
               for entry in timings]

    with conn:
        conn.execute(
            "INSERT INTO transmitter"
            " (station, code, name, sounder_id, timings, evidence, verified_at,"
            "  verified_by, note)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(station, code) DO UPDATE SET"
            "   name = excluded.name, timings = excluded.timings,"
            "   evidence = excluded.evidence, verified_at = excluded.verified_at,"
            "   verified_by = excluded.verified_by, note = excluded.note",
            (station, code, name, int(sounder_id), json.dumps(entries),
             None if evidence is None else json.dumps(evidence),
             utcnow(), verified_by, note),
        )
    found = transmitter(conn, station, code)
    if found is None:                                         # pragma: no cover
        raise RuntimeError(f"{station}/{code} vanished between write and read")
    return found


def _transmitter(row: dict) -> dict:
    row = dict(row)
    row["timings"] = json.loads(row["timings"] or "[]")
    row["evidence"] = json.loads(row["evidence"]) if row.get("evidence") else None
    return row


def transmitters(conn: sqlite3.Connection, station: str) -> list[dict]:
    return [_transmitter(r) for r in
            rows(conn, "SELECT * FROM transmitter WHERE station = ?"
                       " ORDER BY code", (station,))]


def transmitter(conn: sqlite3.Connection, station: str,
                code: str) -> dict | None:
    row = one(conn, "SELECT * FROM transmitter WHERE station = ? AND code = ?",
              (station, code))
    return _transmitter(row) if row else None


def delete_transmitter(conn: sqlite3.Connection, station: str,
                       code: str) -> bool:
    with conn:
        cur = conn.execute("DELETE FROM transmitter WHERE station = ? AND code = ?",
                           (station, code))
    return cur.rowcount > 0


# --------------------------------------------------------------------------
# Configuration epochs
# --------------------------------------------------------------------------

def open_epoch(conn: sqlite3.Connection, station: str) -> dict | None:
    """The configuration currently in force, or None if none was ever recorded.

    Open-ended by definition: an epoch ends when the next one starts, so
    ``valid_to IS NULL`` is "what the station is running now" rather than a
    row waiting to be completed.
    """
    row = one(conn, "SELECT * FROM config_epoch WHERE station = ?"
                    " AND valid_to IS NULL ORDER BY valid_from DESC, id DESC"
                    " LIMIT 1", (station,))
    if row is None:
        return None
    row = dict(row)
    row["changes"] = json.loads(row["changes"] or "{}")
    return row


def record_epoch(conn: sqlite3.Connection, station: str, changes: dict,
                 changed_by: str | None = None,
                 note: str | None = None,
                 config_hash: str | None = None) -> int:
    """Close the open epoch and start a new one.

    Called when a parameter change is *acknowledged*, not when it is queued.
    A command sitting in the queue has changed nothing, and an epoch opened at
    enqueue time would attribute every sounding recorded while the station was
    unreachable to a configuration it was not running.

    Closing first is what keeps the table readable as intervals. Two open
    epochs for one station is not a worse row, it is a station with two
    current configurations, and every attribution after it is a guess.

    ``config_hash`` is the fingerprint of what the sounder reads under the new
    epoch, where the station reports one. It is how a change made on the
    station is told apart from one an acknowledgement has already recorded.
    """
    now = utcnow()
    with conn:
        conn.execute("UPDATE config_epoch SET valid_to = ?"
                     " WHERE station = ? AND valid_to IS NULL", (now, station))
        cur = conn.execute(
            "INSERT INTO config_epoch (station, valid_from, valid_to, changes,"
            " changed_by, note, config_hash) VALUES (?, ?, NULL, ?, ?, ?, ?)",
            (station, now, json.dumps(changes, sort_keys=True), changed_by, note,
             config_hash))
    return int(cur.lastrowid)


def keep_block(conn: sqlite3.Connection, station: str, block: dict) -> None:
    """Store, or replace, a station's last whole ``sounder_config``."""
    with conn:
        conn.execute("INSERT INTO sounder_block (station, received_at, block)"
                     " VALUES (?, ?, ?) ON CONFLICT(station) DO UPDATE SET"
                     " received_at = excluded.received_at, block = excluded.block",
                     (station, utcnow(), json.dumps(block)))


def block(conn: sqlite3.Connection, station: str) -> dict | None:
    """A station's last whole ``sounder_config``, or None if it never sent one."""
    row = one(conn, "SELECT block FROM sounder_block WHERE station = ?",
              (station,))
    return None if row is None else json.loads(row["block"])


def keep_literals(conn: sqlite3.Connection, station: str, config_hash: str,
                  literals: dict) -> None:
    """File what an ionozond sounder reads under its hash, once."""
    with conn:
        conn.execute("INSERT OR IGNORE INTO sounder_literals (station, config_hash,"
                     " literals, first_seen) VALUES (?, ?, ?, ?)",
                     (station, config_hash, json.dumps(literals, sort_keys=True),
                      utcnow()))


def literals(conn: sqlite3.Connection, station: str,
             config_hash: str) -> dict | None:
    """What the sounder read under ``config_hash``, or None if it was never filed."""
    row = one(conn, "SELECT literals FROM sounder_literals WHERE station = ?"
                    " AND config_hash = ?", (station, config_hash))
    return None if row is None else json.loads(row["literals"])


# --------------------------------------------------------------------------
# Archives -- the folders that are meant to be indexed
# --------------------------------------------------------------------------

def archives(conn: sqlite3.Connection, *, enabled_only: bool = False) -> list[dict]:
    """Every registered archive, with how many soundings came from it.

    The count is derived from `sounding.path` rather than stored, because a
    stored count is a second source of truth that goes wrong quietly: ingest
    writes `sounding` and would have to remember to touch a counter here too,
    and the day it forgets, the page reports a number no query can reproduce.
    """
    where = " WHERE enabled = 1" if enabled_only else ""
    rows_ = rows(conn, f"SELECT * FROM archive{where} ORDER BY name")
    for row in rows_:
        # `path` is stored relative to ARCHIVE_ROOT, so an archive's soundings
        # are the ones whose path sits under its relpath. LIKE with a trailing
        # separator, not a bare prefix: `2026.02.04` must not also match
        # `2026.02.045`.
        prefix = row["relpath"].rstrip("/") + "/"
        row["soundings"] = (one(
            conn, "SELECT COUNT(*) AS n FROM sounding WHERE path LIKE ?",
            (prefix + "%",)) or {"n": 0})["n"]
    return rows_


def archive(conn: sqlite3.Connection, archive_id: int) -> dict | None:
    return one(conn, "SELECT * FROM archive WHERE id = ?", (archive_id,))


def add_archive(conn: sqlite3.Connection, *, name: str, relpath: str,
                methods: str, format: str | None = None) -> int:
    with conn:
        cur = conn.execute(
            "INSERT INTO archive (name, relpath, format, methods, enabled,"
            " added_at) VALUES (?, ?, ?, ?, 1, ?)",
            (name, relpath, format, methods, utcnow()))
    return int(cur.lastrowid)


def set_archive_enabled(conn: sqlite3.Connection, archive_id: int,
                        enabled: bool) -> bool:
    with conn:
        cur = conn.execute("UPDATE archive SET enabled = ? WHERE id = ?",
                           (1 if enabled else 0, archive_id))
    return cur.rowcount > 0


def set_archive_methods(conn: sqlite3.Connection, archive_id: int,
                        methods: str) -> bool:
    with conn:
        cur = conn.execute("UPDATE archive SET methods = ? WHERE id = ?",
                           (methods, archive_id))
    return cur.rowcount > 0


def set_archive_format(conn: sqlite3.Connection, archive_id: int,
                       format: str | None) -> bool:
    """Narrow (or widen) what this folder is allowed to contribute.

    ``None`` means every format the loader recognises. Unlike `methods`, this
    is not just scope for future work: `archives.scan_once` passes it to
    `watch.find_new`, so narrowing it also stops the excluded files being
    re-ingested -- which is what lets soundings removed under
    `archive_orphans` stay removed.
    """
    with conn:
        cur = conn.execute("UPDATE archive SET format = ? WHERE id = ?",
                           (format, archive_id))
    return cur.rowcount > 0


def archive_orphans(conn: sqlite3.Connection, archive_id: int) -> dict:
    """Soundings this archive holds that its own format no longer allows.

    ``{"total": n, "by_format": {...}}``. Empty when the archive admits every
    format, which is the default and the common case.

    Same `path LIKE 'relpath/%'` rule `archives()` counts with -- trailing
    separator so `2026.02.04` does not also match `2026.02.045`.
    """
    row = archive(conn, archive_id)
    if row is None or not row["format"]:
        return {"total": 0, "by_format": {}}
    prefix = row["relpath"].rstrip("/") + "/"
    allowed = (("lfs", "echo_window") if row["format"] == "lfs"
               else (row["format"],))
    marks = ",".join("?" for _ in allowed)
    counts = {r["format"]: r["n"] for r in rows(
        conn, "SELECT format, COUNT(*) AS n FROM sounding"
              f" WHERE path LIKE ? AND (format IS NULL OR format NOT IN ({marks}))"
              " GROUP BY format", (prefix + "%", *allowed))}
    return {"total": sum(counts.values()), "by_format": counts}


def delete_archive_orphans(conn: sqlite3.Connection, archive_id: int) -> int:
    """Delete exactly what `archive_orphans` counted. Returns the row count.

    `extraction` and `reference` are `ON DELETE CASCADE`, so the derived
    values go with the soundings -- but only if foreign keys are enforced on
    this connection, hence the PRAGMA rather than trusting the caller's.
    Leaving an `extraction` row behind whose sounding is gone would put a
    measurement in the database that nothing can locate or re-derive.
    """
    row = archive(conn, archive_id)
    if row is None or not row["format"]:
        return 0
    conn.execute("PRAGMA foreign_keys = ON")
    prefix = row["relpath"].rstrip("/") + "/"
    allowed = (("lfs", "echo_window") if row["format"] == "lfs"
               else (row["format"],))
    marks = ",".join("?" for _ in allowed)
    with conn:
        cur = conn.execute(
            "DELETE FROM sounding"
            f" WHERE path LIKE ? AND (format IS NULL OR format NOT IN ({marks}))",
            (prefix + "%", *allowed))
    return cur.rowcount


# --------------------------------------------------------------------------
# Accounts
# --------------------------------------------------------------------------

#: How stale `last_seen_at` may get before a request refreshes it. Not per
#: request: the console is read-heavy and a write on every authenticated call
#: would put SQLite in the way of every button. Five minutes answers "is anyone
#: still using this account" and nothing finer is wanted.
SEEN_REFRESH_S = 300

#: Prefix on every issued token, so one found in a log, a paste buffer or a
#: config file is recognisable as belonging to this service and can be grepped
#: for. It is not a secret and carries no entropy of its own.
TOKEN_PREFIX = "iono_"


def token_digest(token: str) -> str:
    """The form a token is stored and looked up in.

    sha256, hex. See the `principal` table comment for why a fast hash is
    correct for a high-entropy secret and a slow one would not be.
    """
    import hashlib
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def new_token() -> str:
    """A fresh token. 32 bytes from `secrets`, url-safe, prefixed."""
    import secrets
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


def create_principal(conn: sqlite3.Connection, name: str, role: str, *,
                     note: str | None = None,
                     by: str | None = None) -> tuple[dict, str]:
    """A new account. Returns ``(row, token)`` -- the token, once.

    The plaintext is returned to the caller and never stored, so this is the
    only moment it exists anywhere outside the holder's hands. `rotate` is the
    remedy for having lost it; there is no recovery, by construction.
    """
    name = (name or "").strip()
    if not name:
        raise ValueError("an account needs a name")
    token = new_token()
    with conn:
        conn.execute(
            "INSERT INTO principal (name, role, token_sha256, note, created_at,"
            " created_by) VALUES (?,?,?,?,?,?)",
            (name, role, token_digest(token), note, utcnow(), by))
    return one(conn, "SELECT * FROM principal WHERE name = ?", (name,)), token


def principal_by_token(conn: sqlite3.Connection, token: str) -> dict | None:
    """The active account holding this token, or None.

    Looked up by an indexed exact match on the *hash*, so the comparison the
    database performs is between digests and never between secrets -- there is
    no prefix to time and nothing to learn from a miss.
    """
    if not token:
        return None
    return one(conn, "SELECT * FROM principal WHERE token_sha256 = ?"
                     " AND disabled_at IS NULL", (token_digest(token),))


def principals(conn: sqlite3.Connection) -> list[dict]:
    """Every account, active first. Never carries a token or its digest."""
    return rows(conn, "SELECT id, name, role, note, created_at, created_by,"
                       " disabled_at, last_seen_at FROM principal"
                       " ORDER BY disabled_at IS NOT NULL, name")


def disable_principal(conn: sqlite3.Connection, principal_id: int) -> dict | None:
    """Stop accepting this account's token, keeping its row and its history."""
    row = one(conn, "SELECT * FROM principal WHERE id = ?", (principal_id,))
    if row is None:
        return None
    if row["disabled_at"] is None:
        with conn:
            conn.execute("UPDATE principal SET disabled_at = ? WHERE id = ?",
                         (utcnow(), principal_id))
    return one(conn, "SELECT id, name, role, disabled_at FROM principal"
                     " WHERE id = ?", (principal_id,))


def enable_principal(conn: sqlite3.Connection, principal_id: int) -> dict | None:
    """Undo `disable_principal`. The old token works again.

    Deliberately *not* a re-issue: disabling is often precautionary, and
    forcing a new token on every reinstatement would make the cautious act
    expensive enough that nobody performs it.
    """
    row = one(conn, "SELECT * FROM principal WHERE id = ?", (principal_id,))
    if row is None:
        return None
    with conn:
        conn.execute("UPDATE principal SET disabled_at = NULL WHERE id = ?",
                     (principal_id,))
    return one(conn, "SELECT id, name, role, disabled_at FROM principal"
                     " WHERE id = ?", (principal_id,))


def rotate_principal(conn: sqlite3.Connection,
                     principal_id: int) -> tuple[dict, str] | None:
    """Issue a new token and invalidate the old one, in one statement.

    One statement matters: there is never a window in which both tokens work,
    which is what "rotate" has to mean if it is the answer to a leak.
    """
    row = one(conn, "SELECT * FROM principal WHERE id = ?", (principal_id,))
    if row is None:
        return None
    token = new_token()
    with conn:
        conn.execute("UPDATE principal SET token_sha256 = ? WHERE id = ?",
                     (token_digest(token), principal_id))
    return one(conn, "SELECT id, name, role FROM principal WHERE id = ?",
               (principal_id,)), token


def touch_principal(conn: sqlite3.Connection, row: dict) -> None:
    """Record that this account was used, at most every `SEEN_REFRESH_S`.

    Compared as strings against a cutoff rather than parsed into datetimes:
    `TIME_FORMAT` is fixed-width UTC with the `Z`, so lexical order is
    chronological order, and the same trick is already how `PREVIEW_RETENTION`
    is applied.
    """
    stale = (datetime.now(timezone.utc)
             - timedelta(seconds=SEEN_REFRESH_S)).strftime(TIME_FORMAT)
    last = row.get("last_seen_at")
    if last and last > stale:
        return
    try:
        with conn:
            conn.execute("UPDATE principal SET last_seen_at = ? WHERE id = ?",
                         (utcnow(), row["id"]))
    except sqlite3.Error:
        # A bookkeeping write must never turn a working request into a 500.
        pass


# --------------------------------------------------------------------------
# Circuits the operator has ruled out
# --------------------------------------------------------------------------

def _fold(value: str | None) -> str | None:
    """The form a circuit name is stored and matched in.

    The two formats disagree about case -- v2 writes ``DOB``, ``.lfs`` writes
    ``yoshkar-ola`` -- and `muf.stations.Registry` already folds case for
    exactly that reason. A mute rule that missed ``Unkown`` because the file
    said ``unkown`` would be a rule that silently does nothing, which is the
    worst behaviour available to a filter.
    """
    if value is None:
        return None
    folded = value.strip().lower()
    return folded or None


def muted_circuits(conn: sqlite3.Connection) -> list[dict]:
    """Every mute rule, newest first."""
    return rows(conn, "SELECT * FROM muted_circuit ORDER BY muted_at DESC, id DESC")


def is_muted(conn: sqlite3.Connection, tx: str | None, rx: str | None) -> bool:
    """Does any rule cover this circuit?

    A rule with ``rx IS NULL`` covers the transmitter against every receiver,
    which is the shape wanted for a marker like ``unkown`` -- it is not one
    emitter, so pinning it to one receiver would leave the others arriving.
    """
    tx, rx = _fold(tx), _fold(rx)
    if tx is None:
        return False
    row = one(conn,
              "SELECT 1 AS hit FROM muted_circuit"
              " WHERE tx = ? AND (rx IS NULL OR rx = ?) LIMIT 1",
              (tx, rx))
    return row is not None


def muted_matcher(conn: sqlite3.Connection):
    """The mute rules as one callable, read once.

    `is_muted` is a query, and a scan calls it per sounding -- tens of
    thousands of round trips to answer a question whose answer is a handful of
    rows that did not change during the pass. This reads them once and hands
    back `matcher(tx, rx) -> bool`.

    Read once also means a rule added mid-scan does not take effect until the
    next one, which is the behaviour worth having: a filter that changes under
    a running pass ingests half an archive under each ruleset.
    """
    exact: set[tuple[str, str | None]] = set()
    wild: set[str] = set()
    for rule in rows(conn, "SELECT tx, rx FROM muted_circuit"):
        if rule["rx"] is None:
            wild.add(rule["tx"])
        else:
            exact.add((rule["tx"], rule["rx"]))

    def matcher(tx: str | None, rx: str | None) -> bool:
        folded = _fold(tx)
        if folded is None:
            return False
        return folded in wild or (folded, _fold(rx)) in exact

    return matcher


def mute_circuit(conn: sqlite3.Connection, tx: str, rx: str | None = None, *,
                 note: str | None = None, by: str | None = None) -> dict:
    """Add a rule, or return the one already there.

    Idempotent on purpose: muting a circuit twice is what happens when two
    operators look at the same bad data, and it should not be an error.
    """
    folded_tx, folded_rx = _fold(tx), _fold(rx)
    if not folded_tx:
        raise ValueError("a mute rule needs a transmitter")
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO muted_circuit (tx, rx, note, muted_at, muted_by)"
            " VALUES (?,?,?,?,?)",
            (folded_tx, folded_rx, note, utcnow(), by))
    return one(conn, "SELECT * FROM muted_circuit WHERE tx = ?"
                     " AND COALESCE(rx, '') = COALESCE(?, '')",
               (folded_tx, folded_rx))


def unmute_circuit(conn: sqlite3.Connection, rule_id: int) -> dict | None:
    """Drop a rule. The soundings it kept out are read again on the next scan.

    That re-ingest is the honest undo, and the reason this is a rule table
    rather than a one-way delete: nothing about muting destroys a file.
    """
    row = one(conn, "SELECT * FROM muted_circuit WHERE id = ?", (rule_id,))
    if row is None:
        return None
    with conn:
        conn.execute("DELETE FROM muted_circuit WHERE id = ?", (rule_id,))
    return row


def circuits(conn: sqlite3.Connection) -> list[dict]:
    """Every (tx, rx) in the database, with what hangs off it.

    What the console lists to decide from. `muted` is folded in here rather
    than joined in SQL because the rule's `rx IS NULL` wildcard is not an
    equality and expressing it as one is how a wildcard quietly stops matching.
    """
    found = rows(
        conn,
        "SELECT s.tx AS tx, s.rx AS rx, COUNT(*) AS soundings,"
        "       MIN(s.datetime) AS first_at, MAX(s.datetime) AS last_at,"
        "       COUNT(DISTINCT s.format) AS formats,"
        "       (SELECT COUNT(*) FROM extraction e"
        "         WHERE e.sounding_id IN"
        "               (SELECT id FROM sounding t"
        "                 WHERE t.tx IS s.tx AND t.rx IS s.rx)) AS extractions"
        "  FROM sounding s GROUP BY s.tx, s.rx ORDER BY soundings DESC")
    for row in found:
        row["muted"] = is_muted(conn, row["tx"], row["rx"])
        where, args = _circuit_where(row["tx"], row["rx"])
        row["models"] = one(
            conn, f"SELECT COUNT(*) AS n FROM model_registry WHERE {where}",
            args)["n"]
    return found


def _circuit_where(tx: str | None, rx: str | None) -> tuple[str, tuple]:
    """The predicate a circuit is selected by, and its arguments.

    Two rules, and the second one is the reason this is a function rather than
    an f-string at each call site:

    * **Case is folded.** v2 writes `DOB`, `.lfs` writes `yoshkar-ola`, and
      `cyprus1 -> yoshkar-ola` and `cyprus1 -> Yoshkar-Ola` are the same path
      -- only the two formats disagree about how to spell it.
    * **`rx is None` means every receiver**, not `rx IS NULL`. It is the same
      wildcard a mute rule stores as a NULL `rx`, and having the two disagree
      is exactly the bug this replaced: the rule muted `unkown` against every
      receiver while the delete matched only rows whose `rx` was itself NULL,
      so a mute that read as applied deleted nothing. One spelling, one
      meaning, in both places.
    """
    if rx is None:
        return "lower(tx) IS ?", (_fold(tx),)
    return "lower(tx) IS ? AND lower(rx) IS ?", (_fold(tx), _fold(rx))


def circuit_holdings(conn: sqlite3.Connection, tx: str | None,
                     rx: str | None) -> dict:
    """What deleting one circuit would take with it, counted first."""
    where, args = _circuit_where(tx, rx)
    ids = f"SELECT id FROM sounding WHERE {where}"
    return {
        "tx": tx, "rx": rx,
        "soundings": one(conn, f"SELECT COUNT(*) AS n FROM sounding"
                               f" WHERE {where}", args)["n"],
        "extractions": one(conn, f"SELECT COUNT(*) AS n FROM extraction"
                                 f" WHERE sounding_id IN ({ids})", args)["n"],
        "references": one(conn, f"SELECT COUNT(*) AS n FROM reference"
                                f" WHERE sounding_id IN ({ids})", args)["n"],
        "models": one(conn, f"SELECT COUNT(*) AS n FROM model_registry"
                            f" WHERE {where}", args)["n"],
    }


def delete_circuit(conn: sqlite3.Connection, tx: str | None,
                   rx: str | None) -> int:
    """Delete exactly what `circuit_holdings` counted. Returns the row count.

    `extraction` and `reference` cascade off `sounding`, but only when foreign
    keys are enforced on this connection -- hence the PRAGMA rather than
    trusting the caller's, the same care `delete_archive_orphans` takes.

    **The files are not touched.** The mount is read-only and this is a
    database operation; unmuting and re-scanning reads them again.
    """
    where, args = _circuit_where(tx, rx)
    conn.execute("PRAGMA foreign_keys = ON")
    with conn:
        cur = conn.execute(f"DELETE FROM sounding WHERE {where}", args)
    return cur.rowcount


def record_scan(conn: sqlite3.Connection, archive_id: int, *,
                result: str, ok: bool) -> None:
    with conn:
        conn.execute(
            "UPDATE archive SET last_scan_at = ?, last_scan_result = ?,"
            " last_scan_ok = ? WHERE id = ?",
            (utcnow(), result, 1 if ok else 0, archive_id))


def remove_archive(conn: sqlite3.Connection, archive_id: int) -> bool:
    """Unregister a folder. **Never touches its soundings.**

    Removing a row here says "stop indexing this", not "forget what was
    measured". The soundings and their extractions are the record; the archive
    row is only the instruction to keep looking. Re-registering the same path
    picks the existing soundings straight back up, because `watch.already_done`
    keys on the file name and finds them still there.
    """
    with conn:
        cur = conn.execute("DELETE FROM archive WHERE id = ?", (archive_id,))
    return cur.rowcount > 0


def archived(conn: sqlite3.Connection, station: str, tx: str, *,
             before: float | None = None, after: float | None = None):
    """The archived product nearest a time on one side of it, or None.

    The live view's own products only, ``lfm_ionogram-*``, received at this
    station. ``datetime`` is stored as text with a space and maybe
    microseconds, so the bounds are whole seconds in that spelling: before
    ``t`` is anything sorting under ``t``'s second, after it anything from the
    next second on.
    """
    spell = lambda t: time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(t))  # noqa: E731
    if before is not None:
        cmp, bound, order = "<", spell(math.floor(before)), "DESC"
    else:
        cmp, bound, order = ">=", spell(math.floor(after) + 1), "ASC"
    owned, names = receiver_clause(conn, station)
    return one(conn, f"SELECT * FROM sounding WHERE tx = ? AND {owned}"
                     " AND file LIKE 'lfm_ionogram-%'"
                     f" AND datetime {cmp} ? ORDER BY datetime {order} LIMIT 1",
               (tx, *names, bound))
