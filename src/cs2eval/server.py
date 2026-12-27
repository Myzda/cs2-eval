"""The website: upload a demo, get a 2D replay with an eval bar.

Demos are analyzed one at a time in a separate process and deleted right after. Only the
small replay is kept, under an address nobody can guess, until it expires."""

from __future__ import annotations

import asyncio
import bz2
import gzip
import http.client
import json
import os
import re
import secrets
import shutil
import socket
import tempfile
import threading
import time
import urllib.request
import webbrowser
import zlib
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager
from multiprocessing import get_context
from pathlib import Path

import zstandard
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route

from .replay import WEB, pack, standalone
from .valvemaps import fetch, improve

SAMPLE = Path(__file__).parent / "assets" / "sample_replay.json.gz"
MAX_BYTES = 1500 * 1024**2     # of one demo, also after unpacking
MAX_WAITING = 5                # uploads and matches in the queue
SPARE_DISK = 2 * 1024**3
DEMO_MAGIC = b"PBDEMS2\0"
PACKED = {b"\x1f\x8b": lambda: zlib.decompressobj(31), b"BZ": bz2.BZ2Decompressor,
          b"\x28\xb5\x2f\xfd": lambda: zstandard.ZstdDecompressor().decompressobj()}
_model = None


class BadUpload(ValueError):
    pass


def unpack(src: Path, limit: int = MAX_BYTES) -> None:
    """Replace a .gz, .bz2 or .zst file with its content, and check that it is a CS2 demo."""
    with src.open("rb") as fh:
        head = fh.read(8)
        make = next((m for magic, m in PACKED.items() if head.startswith(magic)), None)
        if make:
            out, size, d = src.with_suffix(".tmp"), 0, make()
            fh.seek(0)
            try:
                with out.open("wb") as to:
                    while (chunk := fh.read(1 << 18)):
                        while chunk:
                            if d.eof:  # some tools write several compressed parts in a row
                                d = make()
                            data = d.decompress(chunk)
                            chunk = d.unused_data if d.eof else b""
                            size += len(data)
                            if size > limit:
                                raise BadUpload("The demo is too large.")
                            to.write(data)
                if not d.eof:
                    raise EOFError
            except BadUpload:
                out.unlink()
                raise
            except Exception as e:
                out.unlink()
                raise BadUpload("The compressed file is damaged.") from e
            out.replace(src)
    with src.open("rb") as fh:
        head = fh.read(8)
    if head.startswith(b"HL2DEMO"):
        raise BadUpload("This is a CS:GO demo. Only CS2 demos work.")
    if head != DEMO_MAGIC:
        raise BadUpload("This is not a CS2 demo file.")


def work(demo: Path, out: Path, name: str) -> None:
    """Runs in the worker process."""
    global _model
    from .model import WinProbModel
    from .replay import from_demo, pack
    unpack(demo)
    _model = _model or WinProbModel.load()
    tmp = out.with_suffix(".part")
    tmp.write_bytes(pack(from_demo(demo, _model, name)))
    tmp.replace(out)


class Jobs:
    def __init__(self, folder: Path, keep_hours: float):
        self.folder, self.keep = folder, keep_hours * 3600
        self.state: dict[str, dict] = {}
        self.uploading = 0
        self.pool = None
        self.lock = asyncio.Lock()
        self.tasks: set = set()

    def path(self, id: str) -> Path:
        return self.folder / f"{id}.replay"

    def waiting(self) -> int:
        return sum(j["status"] == "waiting" for j in self.state.values())

    async def run(self, id: str, demo: Path, name: str) -> None:
        job = self.state[id]
        try:
            async with self.lock:
                job["busy"] = True
                if self.pool is None:
                    # spawn, not fork: Polars and LightGBM threads can deadlock in forked workers.
                    self.pool = ProcessPoolExecutor(1, mp_context=get_context("spawn"))
                await asyncio.get_running_loop().run_in_executor(self.pool, work, demo, self.path(id), name)
            job["status"] = "ready"
        except BrokenProcessPool:
            self.pool = None  # a demo crashed the parser: start afresh for the next one
            job |= {"status": "failed", "error": "This demo could not be read. It may be damaged or too large."}
        except ValueError as e:
            job |= {"status": "failed", "error": f"This demo could not be used: {e}"}
        except Exception as e:
            print(f"{id}: {type(e).__name__}: {e}", flush=True)
            job |= {"status": "failed", "error": "This demo could not be read. It may be damaged or from an old game version."}
        finally:
            demo.unlink(missing_ok=True)

    def expire(self) -> None:
        old = time.time() - self.keep
        for id in [i for i, j in self.state.items() if j["at"] < old and j["status"] != "waiting"]:
            self.path(id).unlink(missing_ok=True)
            del self.state[id]


def create_app(keep_hours: float = 24, max_bytes: int = MAX_BYTES) -> Starlette:
    @asynccontextmanager
    async def life(app):
        with tempfile.TemporaryDirectory(prefix="cs2eval-") as tmp:
            app.state.jobs = jobs = Jobs(Path(tmp), keep_hours)

            async def sweep():
                while True:
                    await asyncio.sleep(300)
                    jobs.expire()
            sample = json.loads(gzip.decompress(SAMPLE.read_bytes()))
            sample["drawing"] = improve(sample["map"], sample["drawing"])
            jobs.path("sample").write_bytes(pack(sample))
            sweeper = asyncio.create_task(sweep())
            yield
            sweeper.cancel()
            if jobs.pool:
                jobs.pool.shutdown(wait=False, cancel_futures=True)

    fail = lambda text, code: JSONResponse({"error": text}, code)

    async def upload(req: Request) -> Response:
        jobs: Jobs = req.app.state.jobs
        # Other websites must not be able to send files here through a visitor's browser.
        if req.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
            return fail("Please upload from this site.", 403)
        if int(req.headers.get("content-length") or 0) > max_bytes:
            return fail(f"The demo is too large (the limit is {max_bytes // 1024**2} MB).", 413)
        if jobs.waiting() + jobs.uploading >= MAX_WAITING or shutil.disk_usage(jobs.folder).free < SPARE_DISK:
            return fail("The server is busy. Please try again in a few minutes.", 503)
        id = secrets.token_urlsafe(12)
        demo, size, done = jobs.folder / f"{id}.dem", 0, False
        jobs.uploading += 1
        try:
            with demo.open("wb") as fh:
                async for chunk in req.stream():
                    size += len(chunk)
                    if size > max_bytes:
                        return fail(f"The demo is too large (the limit is {max_bytes // 1024**2} MB).", 413)
                    await asyncio.to_thread(fh.write, chunk)
            done = True
        except ClientDisconnect:
            return Response(status_code=400)
        finally:
            jobs.uploading -= 1
            if not done:
                demo.unlink(missing_ok=True)
        name = re.sub(r"\.dem(\.\w+)?$", "", req.query_params.get("name", "match"))[:120]
        jobs.state[id] = {"status": "waiting", "at": time.time()}
        task = asyncio.create_task(jobs.run(id, demo, name))
        jobs.tasks.add(task)
        task.add_done_callback(jobs.tasks.discard)
        return JSONResponse({"id": id}, 202)

    async def status(req: Request) -> Response:
        jobs: Jobs = req.app.state.jobs
        job = jobs.state.get(req.path_params["id"])
        if not job:
            return JSONResponse({"status": "failed", "error": "This match is no longer here. Please upload it again."}, 404)
        ahead = 0 if job.get("busy") else sum(
            j["status"] == "waiting" and j["at"] < job["at"] for j in jobs.state.values())
        return JSONResponse({"status": job["status"], "error": job.get("error"), "ahead": ahead})

    def find(req: Request) -> Path | None:
        id = req.path_params["id"]
        if id == "sample":
            return req.app.state.jobs.path(id)
        job = req.app.state.jobs.state.get(id)
        return req.app.state.jobs.path(id) if job and job["status"] == "ready" else None

    async def viewer(req: Request) -> Response:
        return FileResponse(WEB / "viewer.html") if find(req) else RedirectResponse("/")

    async def data(req: Request) -> Response:
        p = find(req)
        return FileResponse(p, media_type="application/octet-stream") if p else fail("not found", 404)

    async def single(req: Request) -> Response:
        p = find(req)
        if not p:
            return fail("not found", 404)
        return HTMLResponse(await asyncio.to_thread(lambda: standalone(p.read_bytes())),
                            headers={"Content-Disposition": 'attachment; filename="cs2-replay.html"'})

    return Starlette(lifespan=life, routes=[
        Route("/", lambda r: FileResponse(WEB / "index.html")),
        Route("/api/demos", upload, methods=["POST"]), Route("/api/demos/{id}", status),
        Route("/r/{id}/", viewer), Route("/r/{id}/data", data), Route("/r/{id}/replay.html", single)])


def _free(host: str, port: int) -> bool:
    with socket.socket() as s:
        if os.name != "nt":  # there it would allow sharing a port that is in use
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def _is_ours(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            return b"Watch your match with an eval bar" in r.read(20_000)
    except (OSError, ValueError, http.client.HTTPException):
        return False


def run(host: str, port: int, keep_hours: float, browser: bool) -> None:
    import uvicorn
    site = lambda port: f"http://{'localhost' if host in ('0.0.0.0', '127.0.0.1') else host}:{port}/"
    if not _free(host, port):
        if _is_ours(site(port)):
            print(f"cs2-eval is already running at {site(port)}")
            if browser:
                webbrowser.open(site(port))
            return
        port = next((p for p in range(port + 1, port + 20) if _free(host, p)), port)
    print("Starting cs2-eval...")
    fetch()
    url = site(port)
    print(f"cs2-eval is running at {url}\nKeep this window open while you use it. Close it to stop.")
    if browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(create_app(keep_hours), host=host, port=port, log_level="warning")
