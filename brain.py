"""Xyle's brain: the persona prompt plus Qwen3.5 4B, streamed from Ollama with thinking off."""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import httpx

AUDIENCE = {
    "friend": "You're hanging out and talking with a friend.",
    "guest": "You're talking with someone new. In your first reply, mention once that you're the AI version of "
             "yourself, then carry on as yourself, and never claim to be the real person.",
}


def read_facts(path: Path) -> str:
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines()]
    return "\n".join(l for l in lines if l and not l.startswith("#")) or "(No facts yet.)"


class Brain:
    def __init__(self, cfg: dict, root: Path):
        llm, persona = cfg["llm"], cfg["persona"]
        self.url = llm["url"].rstrip("/")
        self.model = llm["model"]
        self.options = {"num_ctx": llm["num_ctx"], "temperature": llm["temperature"]}
        self.max_history = llm["max_history"]
        self.prompt_file = root / persona["prompt"]
        self.facts_file = root / persona["facts"]
        self.audience = persona["audience"]
        self.client = httpx.Client(base_url=self.url, timeout=httpx.Timeout(120, connect=5))

    def system_prompt(self) -> str:
        """Read fresh each turn, so edits to the persona files apply without a restart."""
        return (self.prompt_file.read_text(encoding="utf-8")
                .replace("{audience}", AUDIENCE[self.audience])
                .replace("{facts}", read_facts(self.facts_file)))

    def start(self):
        """Make sure Ollama is up and the model is loaded on the GPU. Run this before loading
        anything else onto the GPU: Ollama quietly moves layers to the CPU if VRAM is short."""
        self._ensure_server()
        names = {m["name"] for m in self.client.get("/api/tags").json()["models"]}
        if self.model not in names and f"{self.model}:latest" not in names:
            raise SystemExit(f"Ollama has no model '{self.model}'. Build it with:  ollama create {self.model} -f Modelfile")
        t = time.perf_counter()
        for _ in self.reply([{"role": "user", "content": "hi"}], max_tokens=1):
            pass
        loaded = next(m for m in self.client.get("/api/ps").json()["models"] if m["name"] in (self.model, f"{self.model}:latest"))
        gpu = loaded["size_vram"] / loaded["size"]
        print(f"Brain ready in {time.perf_counter() - t:.1f} s ({loaded['size_vram'] / 2**30:.1f} GB on the GPU).")
        if gpu < 0.99:
            print(f"Warning: only {gpu:.0%} of the model fits on the GPU, so replies will be slow. "
                  "Close GPU-heavy apps (browsers, Discord, games) and restart.")

    def _ensure_server(self):
        try:
            self.client.get("/api/version")
            return
        except httpx.TransportError:
            pass
        exe = shutil.which("ollama") or os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe")
        print("Starting Ollama...")
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        subprocess.Popen([exe, "serve"], creationflags=flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            time.sleep(0.25)
            try:
                self.client.get("/api/version")
                return
            except httpx.TransportError:
                pass
        raise SystemExit("Couldn't start Ollama. Start it from the Start menu and try again.")

    def reply(self, history: list[dict], cancel=None, max_tokens: int | None = None, tools: list | None = None,
              rules: str = ""):
        """Stream the reply to `history` as text pieces. Stops early once `cancel` is set.
        tools: tool definitions the model may call (see hands.py); a call is yielded as a dict
        {"tool": name, "args": {...}} in place of text. rules: extra lines for the system prompt."""
        messages = [{"role": "system", "content": self.system_prompt() + rules}] + history[-self.max_history:]
        options = dict(self.options, **({"num_predict": max_tokens} if max_tokens else {}))
        body = {"model": self.model, "messages": messages, "stream": True, "think": False, "keep_alive": -1,
                "options": options, **({"tools": tools} if tools else {})}
        with self.client.stream("POST", "/api/chat", json=body) as r:
            if r.status_code != 200:
                raise RuntimeError(f"Ollama: {r.read().decode(errors='replace')}")
            for line in r.iter_lines():  # leaving early closes the connection, which stops Ollama generating
                if cancel is not None and cancel.is_set():
                    return
                if not line:
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise RuntimeError(f"Ollama: {data['error']}")
                if text := data.get("message", {}).get("content"):
                    yield text
                for call in data.get("message", {}).get("tool_calls") or []:
                    fn = call.get("function", {})
                    yield {"tool": fn.get("name", ""), "args": fn.get("arguments") or {}}
                if data.get("done"):
                    return
