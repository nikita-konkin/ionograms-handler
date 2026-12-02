"""The api service: ``uvicorn services.api.main:app``.

One network-facing surface (``architecture.md`` sec. 4.3) with two auth
scopes. Read is soundings, series, health views and rendered ionograms;
control is the station agent's own endpoints plus queueing a command.

**Binds to 127.0.0.1 unless told otherwise.** This process can stop
acquisition on a radio. Reaching it from the sounding laptop means binding to
a LAN address, which is a decision an operator makes on purpose -- so it is an
environment variable with a loud banner, not a default.
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import (
    agent_routes,
    archive_routes,
    archives,
    auth,
    build,
    control_routes,
    conversion_routes,
    db,
    direct,
    i18n,
    live,
    live_routes,
    net,
    read_routes,
    sim,
    sim_live,
    sim_routes,
    sounder_routes,
    sources,
    web_routes,
)

#: Which build this is lives in `build`, shared with the page header.
VERSION = build.VERSION

#: Read the archive once at startup instead of making the first visitor do it.
#: Set to 0 where the archive is huge or absent and the census is not wanted.
WARM_CENSUS = os.environ.get("CENSUS_WARM", "1") not in ("0", "", "false")


def _warm(app: FastAPI, roots: list) -> None:
    """The cold census, off the request path. Runs in a daemon thread.

    ``roots`` is resolved by the caller, on the thread that owns the database.
    This thread must never touch ``app.state.db``: it is the request path's
    connection, and ``lifespan`` closes it at shutdown whether or not this
    thread is still mid-query. Reading it from here segfaulted CI on
    2026-09-26 -- a test client starts and stops the app in milliseconds, so
    the close landed inside a query nearly every run.
    """
    started = time.perf_counter()
    # Announced before it starts, not only when it finishes. The census holds
    # a lock, so while it runs every request for the sources page waits on it;
    # a log that only speaks on success makes "still reading" and "died in the
    # thread" the same silence, which is what happened on DOB.
    print(f"  census warm: reading up to {sources.DEFAULT_MAX_FILES} "
          f"detection file(s) under {', '.join(str(r) for r in roots)}",
          flush=True)
    got = sources.warm(roots)
    if got is None:
        print(f"  census warm: failed after "
              f"{time.perf_counter() - started:.1f}s (see warning above)",
              flush=True)
        return
    cost = got.get("cost", {})
    capped = (f" (newest of {cost['found']})"
              if cost.get("capped") else "")
    print(f"  census warm: {cost.get('files', 0)} file(s){capped}, "
          f"{got.get('count', 0)} emitter(s) in "
          f"{time.perf_counter() - started:.1f}s", flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.db = db.init(db.connect())
    # The live view, in memory but for its summaries: see `live`. Closed at
    # shutdown so that every open event stream ends and the server is not left
    # waiting on browsers.
    app.state.live = live.Hub(
        keep=lambda station, summary: db.keep_summary(app.state.db, station, summary))
    app.state.archive_root = Path(os.environ.get("ARCHIVE_ROOT", "."))
    app.state.sim_cache = sim.folder()
    stamp = build.info()
    print(f"api {VERSION}{' ' + stamp['sha'] if stamp['sha'] else ''}"
          f"{'  committed ' + stamp['committed_at'] if stamp['committed_at'] else ''}"
          f"  db={db.DEFAULT_DB}  archive={app.state.archive_root}")
    print(f"  {auth.describe()}")
    print(f"  ui language: {i18n.default_lang()}"
          f" (of {', '.join(i18n.LOCALES)}; per-browser via the header toggle)")
    if not auth.READ_TOKEN:
        print("  READ_TOKEN is unset: reads are open. Correct for a rig on "
              "127.0.0.1, wrong anywhere a station can reach.")
    # Whether this host can still refresh the solar indices IRI runs on. Off
    # the request path for the same reason the census is, but on a loop rather
    # than once: a census of write-once files cannot go stale and a route to a
    # third party can.
    app.state.net_check = net.start()

    # Keeps the registered archives current. Off the request path for the
    # same reason the census is, and on a loop rather than once because an
    # archive, unlike a census of write-once files, gains files while the
    # server runs. ARCHIVE_SCAN_INTERVAL_S=0 turns it off.
    app.state.archive_scan = archives.start_periodic(app)

    # The simulator's forecasts, issued and scored as the scans store
    # soundings. LIVE_INTERVAL_S=0 turns it off.
    stop_live = sim_live.start(app)
    stop_direct = direct.start(app)

    # No candidate survey here, deliberately. It is a recursive walk of the
    # archive, and doing it at boot means every restart walks the whole mount
    # unprompted -- on a share with per-file latency that competes with the
    # indexer for the one mount, and on a cloud-backed folder it triggers mass
    # materialisation. Measured: warming a Nextcloud-backed archive from a
    # container drove the file provider to 130-150% CPU and wedged the daemon.
    #
    # `archives.candidates_cached` starts one on first view instead, on a
    # background thread, and the page says "looking" until it lands. The cost
    # is a pick-list that arrives a moment after the first page load; the
    # saving is that nothing walks the mount unless somebody asked to see it.

    app.state.census_warm = None
    if WARM_CENSUS:
        # Daemon, so a slow archive cannot hold up a shutdown: this thread
        # owns nothing but a cache, and losing it costs the next reader one
        # cold read rather than leaving anything half-written. Kept on
        # `app.state` so it can be waited on -- a fire-and-forget thread is
        # one a test can only observe by sleeping and hoping.
        roots = sources.census_roots(app.state.db, app.state.archive_root)
        app.state.census_warm = threading.Thread(
            target=_warm, args=(app, roots), daemon=True, name="census-warm")
        app.state.census_warm.start()
    yield
    stop_direct()
    app.state.live.close()
    stop_live()
    app.state.db.close()


app = FastAPI(title="ionograms-handler api", version=VERSION,
              lifespan=lifespan)

# Everything this service sends is text over a link that is often the station's
# slow one, and text of a peculiarly compressible kind: tables of numbers and a
# plotting library. Measured on the real archive, gzip takes the vendored
# plotly bundle from 1008 to 348 KB, a 500-sounding JSON listing from 237 to
# 7.4 KB, and the all-circuits series page from 122 to 22 KB. `minimum_size`
# keeps it off the small health responses, where a compressed frame would be
# larger than the answer.
app.add_middleware(GZipMiddleware, minimum_size=1000)

# Decides which language the pages render in, before routing, and writes the
# cookie when `?lang=` asked for one. Outside the gzip layer because it only
# ever adds a header. Plain ASGI rather than `@app.middleware("http")`: that
# decorator wraps `BaseHTTPMiddleware`, which buffers a response through an
# anyio stream, and this server streams rendered ionograms and a 1 MB plotting
# bundle through the same stack.
app.add_middleware(i18n.LocaleMiddleware)

app.include_router(agent_routes.router)
app.include_router(archive_routes.router)
app.include_router(conversion_routes.router)
app.include_router(control_routes.router)
app.include_router(live_routes.router)
app.include_router(read_routes.router)
app.include_router(sim_routes.router)
app.include_router(direct.router)
app.include_router(sounder_routes.router)
app.include_router(web_routes.router)

# The one vendored asset: plotly.min.js, served from the image. Not a CDN,
# because the station this serves is on a link that has already been down for
# a week at a time, and a plot that needs the internet to draw a file already
# on disk is a plot that stops working exactly when someone needs it. It is
# also mounted *outside* `require_read`, like any other static asset -- there
# is nothing about this archive in a plotting library.
app.mount("/static",
          StaticFiles(directory=str(Path(__file__).parent / "static")),
          name="static")


@app.get("/healthz", include_in_schema=False)
def healthz() -> dict:
    """Liveness for the container runtime.

    Unauthenticated on purpose, and it deliberately reports nothing about any
    station -- it answers "is this process up", which is the only question a
    restart policy should be asking.

    It does answer one more: *which build* is up. That is not station data and
    it is already visible to anyone who can reach the port, but without it the
    only way to tell a deployed fix from an undeployed one is to look for its
    effects.

    And one about the database: the WAL's size, with ``ok`` false once it
    passes `db.WAL_ALARM_BYTES`. Still a 200, because a restart does not
    shrink a WAL and the image's healthcheck reads only the status.
    """
    stamp = build.info()
    wal = db.wal_bytes()
    return {"ok": wal <= db.WAL_ALARM_BYTES, "version": VERSION,
            "build": stamp["sha"] or "source",
            "committed_at": stamp["committed_at"],
            "built_at": stamp["built_at"],
            "started_at": stamp["started_at"],
            "wal_bytes": wal}


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/ui")
