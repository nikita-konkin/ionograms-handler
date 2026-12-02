"""The api's shared connection must survive a write that loses a lock race.

The api serves every request through one connection, ``app.state.db``, on a
WAL database that other processes write too -- the forecaster, the registrar,
the trainer, the archive converter. When one of them holds the write lock past
the api's busy timeout, the api's write fails with ``database is locked``.
That one failure is expected. What must not follow is the hub's state from
2026-11-24: the failed write left Python's implicit ``BEGIN`` open, the next
read on the same connection took a snapshot inside it, and from then on every
write failed against that stale snapshot, no checkpoint could pass it, and the
WAL grew to 215 GB.

The other process here is a real one, so the locks are the operating system's
and not two handles inside one interpreter.
"""

from __future__ import annotations

import random
import sqlite3
import string
import subprocess
import sys

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from services.api import db

#: A second process that takes the write lock, says so, waits for a line on
#: stdin, then commits -- the forecaster in the middle of a long write.
WRITER = (
    "import sqlite3, sys\n"
    "c = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
    "c.execute('BEGIN IMMEDIATE')\n"
    "c.execute(\"INSERT INTO health_report (station, received_at, document)"
    " VALUES (?, '2026-11-24T07:10:00Z', '{}')\", (sys.argv[2],))\n"
    "print('held', flush=True)\n"
    "sys.stdin.readline()\n"
    "c.execute('COMMIT')\n"
)

CTL = {"Authorization": "Bearer ctl"}


def name() -> str:
    return "".join(random.choices(string.ascii_uppercase, k=random.randint(3, 9)))


def report(station: str) -> dict:
    return {"station": station, "timestamp": random.uniform(1.7e9, 1.8e9),
            "agent_version": "0.1.0", "healthy": True,
            "metrics": [{"name": "disk_free_fraction",
                         "value": random.random(), "ok": True, "detail": ""}]}


def contended(client, request) -> TestClient:
    """Run ``request`` while another process holds the write lock, then let
    that process commit. Returns a client that answers a 500 instead of
    raising, so a test can look at the status the station would get."""
    client.app.state.db.execute("PRAGMA busy_timeout = 300")
    loose = TestClient(client.app, raise_server_exceptions=False)
    other = subprocess.Popen(
        [sys.executable, "-c", WRITER, str(db.DEFAULT_DB), name()],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    other.stdout.readline()
    request(loose)
    loose.get("/stations")
    other.communicate("\n", timeout=30)
    return loose


def test_a_health_push_lands_after_a_push_that_lost_a_lock_race(client):
    station = name()
    loose = contended(client, lambda c: c.post("/stations/health",
                                               json=report(station), headers=CTL))
    got = loose.post("/stations/health", json=report(station), headers=CTL)
    assert got.status_code == 200, \
        f"health push answered {got.status_code} after a push lost a lock race"


def test_a_health_push_lands_after_an_account_was_seen_during_a_lock_race(client):
    _, token = db.create_principal(client.app.state.db, name().lower(), "teacher")
    loose = contended(client, lambda c: c.get(
        "/whoami", headers={"Authorization": f"Bearer {token}"}))
    got = loose.post("/stations/health", json=report(name()), headers=CTL)
    assert got.status_code == 200, \
        f"health push answered {got.status_code} after a silent write lost a lock race"


def test_the_wal_checkpoints_after_a_push_that_lost_a_lock_race(client):
    contended(client, lambda c: c.post("/stations/health", json=report(name()),
                                       headers=CTL))
    other = sqlite3.connect(str(db.DEFAULT_DB), timeout=0.5)
    busy = other.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
    other.close()
    assert busy == 0, "the api still pins the WAL after a push lost a lock race"
