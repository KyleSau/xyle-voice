"""Xyle in the browser: talk to it through your phone's or PC's mic and hear it in your cloned voice.

    python web.py               serve here, plus a Cloudflare tunnel link for your phone
    python web.py --no-tunnel   this PC only: http://localhost:8770
    python web.py --guest       for someone else: Xyle tells them up front it's an AI

The page (web/index.html) streams 16 kHz mic audio up a WebSocket. From there it's the same as
xyle.py: Silero VAD and Whisper, the brain, and the voice, which streams back down as 24 kHz
PCM while it's still being generated. One conversation at a time: a newly opened page takes over.

Why a WebSocket and not WebRTC: a Cloudflare quick tunnel only carries HTTP and WebSockets, not
WebRTC's UDP media, and the network adds tens of milliseconds to a ~1 second turn either way.
"""
import argparse
import asyncio
import json
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import tomllib

import numpy as np
import uvicorn
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import FileResponse

from brain import Brain
from xyle import ROOT, Conversation, Transcript, gpu_memory, voice_chat

try:
    from hands import Hands  # optional add-on: see xyle.py
except ImportError:
    Hands = None

WEB = ROOT / "web"
NO_CACHE = {"Cache-Control": "no-store"}  # so edits to the page show up on the phone right away


class Relay:
    """The mouth's speaker: sends its audio to whichever page is connected."""
    session = None

    def put(self, audio: np.ndarray):
        if s := self.session:
            s.send((audio * 32767).astype("<i2").tobytes())

    def stop(self):
        if s := self.session:
            s.send({"type": "stop"})


class Xyle:
    """Everything loaded once and shared by the sessions."""
    cfg: dict
    key: str
    brain = ears = mouth = hands = None
    relay = Relay()
    session = None
    watchers: set = set()   # pages that only watch (a companion display, such as an on-screen character): they get what is said, not the audio


class Session:
    """One connected page: its socket, its conversation, and the thread that listens to it."""

    def __init__(self, sock: WebSocket):
        self.sock = sock
        self.loop = asyncio.get_running_loop()
        self.out: asyncio.Queue = asyncio.Queue()
        self.blocks: queue.Queue = queue.Queue()   # what Ears.listen reads
        self.pending = np.zeros(0, np.float32)     # mic audio short of a full VAD block
        # Jobs are handed to the harness only for a page opened on this PC. A page reached through the public
        # tunnel link only talks, unless [hands] allow_tunnel is switched on: whoever holds that link could
        # otherwise have work done on this computer.
        away = any(h in sock.headers for h in ("cf-connecting-ip", "x-forwarded-for", "cf-ray"))
        local = not away and (sock.client is None or sock.client.host in ("127.0.0.1", "::1", "localhost"))
        allowed = Xyle.hands is not None and (local or Xyle.cfg.get("hands", {}).get("allow_tunnel", False))
        self.conv = Conversation(Xyle.brain, Xyle.mouth, self.notify, Transcript.from_config(Xyle.cfg, "web"),
                                 hands=Xyle.hands if allowed else None)
        self.thread = threading.Thread(target=self._listen, daemon=True)

    def send(self, item: bytes | dict):
        """Queue a message for the page. Safe from any thread."""
        try:
            self.loop.call_soon_threadsafe(self.out.put_nowait, item)
        except RuntimeError:  # the server is shutting down
            pass

    def notify(self, kind: str, **data):
        self.send({"type": kind, **data})
        tell_watchers({"type": kind, **data})

    def hear(self, pcm: bytes):
        from ears import BLOCK
        audio = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
        self.pending = np.concatenate([self.pending, audio])
        t = time.perf_counter()
        while len(self.pending) >= BLOCK:
            self.blocks.put((self.pending[:BLOCK], t))
            self.pending = self.pending[BLOCK:]

    def stop_reply(self):
        from ears import Heard
        self.blocks.put(Heard("stop", time.perf_counter()))

    def _listen(self):
        try:
            voice_chat(self.conv, Xyle.ears, Xyle.cfg, self.blocks)
        except Exception as e:
            print(f"\n[session error: {e}]")
        finally:
            self.conv.interrupt()

    async def pump(self):
        try:
            while True:
                item = await self.out.get()
                if isinstance(item, bytes):
                    await self.sock.send_bytes(item)
                else:
                    await self.sock.send_text(json.dumps(item))
        except Exception:  # the page went away
            pass

    async def end(self):
        self.blocks.put(None)
        await asyncio.to_thread(self.thread.join)
        if Xyle.relay.session is self:
            Xyle.relay.session = None


app = FastAPI()
LOOP = None  # the server's event loop, for threads that have something to tell the watchers


def tell_watchers(item: dict):
    """Send an event to every watching page. Safe from any thread."""
    if LOOP is None or not Xyle.watchers:
        return
    text = json.dumps(item)

    async def send():
        for w in list(Xyle.watchers):
            try:
                await w.send_text(text)
            except Exception:  # that page went away
                Xyle.watchers.discard(w)
    try:
        asyncio.run_coroutine_threadsafe(send(), LOOP)
    except RuntimeError:  # the server is shutting down
        pass


@app.websocket("/watch")
async def watch(sock: WebSocket):
    """What is being said, for a page that shows it without taking the conversation over: the events the talking
    page gets ("you", "text", "done", "task", "task-done"), plus "talking" on/off when a page connects or leaves."""
    global LOOP
    if not secrets.compare_digest(sock.query_params.get("key", ""), Xyle.key):
        await sock.close(code=4401)
        return
    await sock.accept()
    LOOP = asyncio.get_running_loop()
    Xyle.watchers.add(sock)
    await sock.send_text(json.dumps({"type": "hello", "talking": Xyle.session is not None, "hands": Xyle.hands is not None and Xyle.hands.available()}))
    try:
        while True:
            msg = await sock.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if not msg.get("text") or not Xyle.session:
                continue
            said = json.loads(msg["text"])
            if said.get("type") == "stop":  # a watcher can press stop too
                Xyle.session.stop_reply()
            elif said.get("type") == "say" and str(said.get("text", "")).strip():
                # Typed in the chat window: answered out loud like anything said into the mic.
                session, text = Xyle.session, str(said["text"]).strip()[:2000]

                def typed():
                    if session.conv.active():
                        session.conv.interrupt()
                    print(f"\nYou (typed): {text}")
                    session.conv.respond(text, [("typed", time.perf_counter())])
                await asyncio.to_thread(typed)
    finally:
        Xyle.watchers.discard(sock)


@app.get("/")
def page():
    return FileResponse(WEB / "index.html", headers=NO_CACHE)


@app.get("/mic.js")
def mic_worklet():
    return FileResponse(WEB / "mic.js", media_type="text/javascript", headers=NO_CACHE)


@app.post("/log")
async def page_error(request: Request):
    print(f"\n[page error] {(await request.body())[:2000].decode(errors='replace')}")


@app.websocket("/ws")
async def talk(sock: WebSocket):
    if not secrets.compare_digest(sock.query_params.get("key", ""), Xyle.key):
        await sock.close(code=4401)
        return
    await sock.accept()
    global LOOP
    LOOP = asyncio.get_running_loop()
    session = Session(sock)
    if old := Xyle.session:  # one conversation at a time: this page takes over
        old.send({"type": "replaced"})
        await old.end()
    Xyle.session = Xyle.relay.session = session
    session.thread.start()
    pump = asyncio.create_task(session.pump())
    session.notify("ready")
    tell_watchers({"type": "talking", "on": True})
    print("\n[page connected]" + ("" if session.conv.hands is not None else " (talk only: no hand-offs for this page)"))
    try:
        while True:
            msg = await sock.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes"):
                session.hear(msg["bytes"])
            elif msg.get("text") and json.loads(msg["text"]).get("type") == "stop":
                session.stop_reply()
    finally:
        await session.end()
        pump.cancel()
        if Xyle.session is session:
            Xyle.session = None
            tell_watchers({"type": "talking", "on": False})
            print("\n[page disconnected]")


def find_cloudflared() -> str:
    exe = shutil.which("cloudflared") or os.path.expandvars(r"%ProgramFiles(x86)%\cloudflared\cloudflared.exe")
    if not os.path.exists(exe):
        raise SystemExit("cloudflared isn't installed. Get it with:  winget install Cloudflare.cloudflared\n"
                         "or run with --no-tunnel to use this PC only.")
    return exe


def open_tunnel(port: int, on_url):
    """Start a Cloudflare quick tunnel to the server and call on_url with its public address."""
    proc = subprocess.Popen([find_cloudflared(), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                            errors="replace", creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)

    def watch():
        found = False
        for line in proc.stderr:  # keep reading, or cloudflared stalls on a full pipe
            if not found and (m := re.search(r"https://[-a-z0-9]+\.trycloudflare\.com", line)):
                found = True
                on_url(m.group(0))
        if not found:
            print("\n[The Cloudflare tunnel didn't start. The page still works on this PC.]")
    threading.Thread(target=watch, daemon=True).start()
    return proc


def show_link(url: str):
    import segno
    link = f"{url}/?key={Xyle.key}"
    print(f"\nOn your phone: {link}\n(scan this; give it a few seconds to go live)")
    segno.make(link, error="l").terminal(compact=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-tunnel", action="store_true", help="don't open a Cloudflare tunnel")
    ap.add_argument("--guest", action="store_true", help="someone else is talking to it")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
    if args.guest:
        cfg["persona"]["audience"] = "guest"
    web = cfg["web"]
    Xyle.cfg, Xyle.key = cfg, web["key"] or secrets.token_urlsafe(9)

    # Same order as xyle.py: the brain goes on the GPU first
    print("Waking up the brain...")
    Xyle.brain = Brain(cfg, ROOT)
    Xyle.brain.start()
    print("Loading ears (Whisper)...")
    from ears import Ears
    Xyle.ears = Ears(cfg, ROOT)
    print("Loading voice...")
    from mouth import Mouth
    Xyle.mouth = Mouth(cfg, ROOT, player=Xyle.relay)
    print(f"Ready. GPU memory: {gpu_memory()}")
    # Jobs are handed off only for the owner, never for a guest (and only if the hands add-on is there)
    Xyle.hands = Hands(cfg, ROOT) if Hands is not None and cfg["persona"]["audience"] == "friend" else None
    if Xyle.hands is not None:
        print("Hands: the harness is open, so jobs can be handed off." if Xyle.hands.available()
              else "Hands: the harness isn't open (or hand-offs are off), so this run only talks until it is.")

    port = web["port"]
    print(f"\nOn this PC: http://localhost:{port}/?key={Xyle.key}")
    tunnel = None if args.no_tunnel or not web["tunnel"] else open_tunnel(port, show_link)
    try:
        # Only on this PC: the tunnel connects locally, and phones need its https for the mic anyway
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    finally:
        if tunnel:
            tunnel.terminate()
    print("\nBye.")


if __name__ == "__main__":
    main()
