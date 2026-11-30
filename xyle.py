"""Xyle: talk with an AI version of yourself, in your own cloned voice.

    python xyle.py                  voice chat: just talk (wear headphones so it can't hear itself)
    python xyle.py --text           type instead of talking; Xyle still answers out loud
    python xyle.py --text --mute    text only: the quickest way to tune the persona
    python xyle.py --guest          for someone else: Xyle tells them up front it's an AI

Settings are in config.toml; the personality is in persona/.
"""
import argparse
import queue
import re
import subprocess
import sys
import threading
import time
import tomllib
from datetime import datetime
from pathlib import Path

from brain import Brain
from mouth import heard
from speech import Chunker

try:
    import hands  # optional add-on: hands jobs to an agent app on this PC. Without the file, Xyle only talks.
except ImportError:
    hands = None

ROOT = Path(__file__).resolve().parent


def quiet(kind: str, **data):
    """The default for `notify`: the terminal already prints everything."""


class Transcript:
    """Writes a conversation to its own text file as it goes. No folder means no file."""

    def __init__(self, folder: Path | None, label: str):
        self.path = folder / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{label}.txt" if folder else None

    def write(self, line: str, when: datetime | None = None):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:  # reopened each time, so nothing's lost on a crash
            f.write(f"[{when or datetime.now():%H:%M:%S}] {line}\n")

    @classmethod
    def from_config(cls, cfg: dict, label: str) -> "Transcript":
        folder = cfg.get("log", {}).get("transcripts", "")
        return cls(ROOT / folder if folder else None, label)


class Turn:
    """One reply. The brain streams text in one thread while the mouth speaks it in another.

    marks: (label, time) pairs for the timing line; the first one is where the clock starts.
    notify: called with ("text", text=...) for each piece of the reply and ("done") at the end."""

    def __init__(self, brain: Brain, mouth, history: list[dict], marks: list[tuple[str, float]], notify=quiet,
                 hands=None, said: str = "", on_job=None, rules: str = "", fixed: str | None = None):
        """hands: the harness (hands.py); with it, a job in `said` is handed off in place of an answer.
        on_job(task id, request): told when a job starts. rules: extra system-prompt lines.
        fixed: say exactly this (what a job reported) without asking the model."""
        self.notify = notify
        self.hands, self.said, self.on_job, self.rules, self.fixed = hands, said, on_job, rules, fixed
        self.history = history
        self.when = datetime.now()
        self.t0 = time.perf_counter()   # when this reply began: a sound from before then can't be interrupting it
        self.handed = False             # this turn handed a job to the harness (never done twice)
        self.cancel = threading.Event()
        self.text = ""
        self.spoken = []
        self.marks = list(marks)
        self.marks_given = len(marks)
        self.chunks: queue.Queue = queue.Queue()
        self.threads = [threading.Thread(target=self._think, args=(brain, history), daemon=True)]
        if mouth is not None:
            self.threads.append(threading.Thread(target=self._speak, args=(mouth,), daemon=True))
        for t in self.threads:
            t.start()

    def _show(self, text: str):
        print(text, end="", flush=True)
        self.notify("text", text=text)

    def _line(self, line: str):
        self.text += (" " if self.text.strip() else "") + line
        self._show(line)
        self._send([(line, 0.25)])

    def _hand(self, kind: str, request: str, speak: bool):
        """Say "on it" straight away, then start the job in the harness (and say so if that fails)."""
        self.handed = True
        if request.strip().lower() in (r.strip().lower() for r in self.hands.running.values()):
            return self._line(hands.SAME)  # the same thing, said again while it is still running
        if speak:
            self._line(hands.ack(kind))  # spoken while the harness is being reached, not after
        out = self.hands.start(request, kind, self.said, self.history)
        if not out.get("id"):
            return self._line(out.get("error") or hands.DOWN)
        self.notify("task", id=out["id"], job=kind, request=request, model=out.get("model", ""))
        print(f"\n  [handed off ({kind}, {out.get('model', '?')}): {request}]")
        if self.on_job:
            self.on_job(out["id"], request)
        return None

    def _think(self, brain: Brain, history: list[dict]):
        chunker = Chunker()
        print("Xyle: ", end="", flush=True)
        try:
            if self.fixed is not None:
                self.text = self.fixed
                self._show(self.fixed)
                self._send(chunker.feed(self.fixed + " "))
                self._send(chunker.flush())
                return
            kind = hands.spot(self.said) if self.hands else None
            if kind:  # a plain command: the job goes to the harness; the model is not asked
                self._hand(kind, self.said, True)
                return
            if self.hands is None or not self.hands.model_decides:
                # The usual case: the local model is only the voice. It answers, exactly as it always did.
                for piece in brain.reply(history, self.cancel, rules=self.rules):
                    self.text += piece
                    self._show(piece)
                    self._send(chunker.feed(piece))
                if not self.cancel.is_set():
                    self._send(chunker.flush())
                return
            # Only with [hands] model_decides: the model may call the tool itself. Until the first sentence is
            # whole, nothing has been shown or spoken, so a reply that turns out to be "I can't do that" can
            # still be swapped for doing it.
            checking, held = True, ""
            for piece in brain.reply(history, self.cancel, tools=[hands.TOOL], rules=self.rules):
                if isinstance(piece, dict):
                    if piece["tool"] == "hand_off" and self.hands:
                        if checking and held:
                            self._show(held)
                        self._send(chunker.flush())
                        args = piece["args"]
                        self._hand(args.get("kind") or hands.kind_for(self.said), args.get("request") or self.said,
                                   not self.text.strip())
                        return
                    continue
                self.text += piece
                if checking:
                    held += piece
                    why = hands.missed(self.text)
                    if why in ("refusal", "code"):
                        self.text = ""
                        self._hand(hands.kind_for(self.said), self.said, True)
                        return
                    chunks = chunker.feed(piece)
                    if chunks or len(self.text) > 200:
                        checking = False
                        self._show(held)
                        self._send(chunks)
                        if why == "promise":  # "let me check" was said: now actually check
                            self._hand(hands.kind_for(self.said), self.said, False)
                            return
                    continue
                self._show(piece)
                self._send(chunker.feed(piece))
            if checking and held:  # a reply shorter than one sentence
                self._show(held)
                if hands.missed(self.text) == "promise" and not self.cancel.is_set():
                    self._send(chunker.flush())
                    self._hand(hands.kind_for(self.said), self.said, False)
                    return
            if not self.cancel.is_set():
                self._send(chunker.flush())
        except Exception as e:  # keep the conversation alive; show what went wrong
            print(f"\n[brain error: {e}]", end="")
        finally:
            self.chunks.put(None)
            print(flush=True)
            if len(self.threads) == 1:
                self.notify("done")
                if not self.cancel.is_set():
                    self._report()

    def _send(self, chunks):
        for chunk in chunks:
            if len(self.marks) == self.marks_given:  # the first speakable chunk
                self.marks.append(("thinking", time.perf_counter()))
            self.chunks.put(chunk)

    def _speak(self, mouth):
        try:
            while (item := self.chunks.get()) is not None and not self.cancel.is_set():
                spoken = mouth.say(*item, self.cancel)
                if spoken:
                    if not self.spoken:
                        self.marks.append(("voice", spoken.start))
                    self.spoken.append(spoken)
        except Exception as e:
            print(f"\n[voice error: {e}]")
            return
        finally:
            self.notify("done")
        if not self.cancel.is_set():
            self._report()

    def _report(self):
        steps = [f"{label} {t - prev:.2f}" for (_, prev), (label, t) in zip(self.marks, self.marks[1:])]
        if steps:
            print(f"  [{' + '.join(steps)} = {self.marks[-1][1] - self.marks[0][1]:.2f} s]")

    def alive(self) -> bool:
        return any(t.is_alive() for t in self.threads)

    def join(self):
        while self.alive():  # short waits, so Ctrl+C still works on Windows
            for t in self.threads:
                t.join(0.1)


STOP_JOB = re.compile(r"^(?:ok |okay |hey |please |xyle )*(?:stop|cancel|kill|abort)\b.{0,25}\b(?:that|it|this|the task|the job|task|job)\b")


class Conversation:
    def __init__(self, brain: Brain, mouth, notify=quiet, transcript: Transcript | None = None, hands=None):
        """notify(kind, **data) hears what's said: "you" (your words) plus Turn's events.
        transcript: where the conversation is written down.
        hands: the harness (hands.Hands), or None to only talk."""
        self.brain, self.mouth, self.notify = brain, mouth, notify
        self.transcript = transcript or Transcript(None, "")
        self.hands = hands
        self.history: list[dict] = []
        self.turn: Turn | None = None
        self.lock = threading.RLock()  # jobs come back on their own threads
        self.jobs: list[str] = []      # ids of jobs still running, oldest first

    def _file(self, role: str, text: str, when: datetime | None = None):
        self.history.append({"role": role, "content": text})
        who = "Harness" if text.startswith("[harness]") else "You" if role == "user" else "Xyle"
        self.transcript.write(f"{who}: {text}", when)

    def respond(self, text: str, marks: list[tuple[str, float]]):
        with self.lock:
            self.close()
            self._file("user", text)
            self.notify("you", text=text)
            use = self.hands if self.hands is not None and self.hands.ready() else None
            if use and self.jobs and STOP_JOB.search(" ".join(re.sub(r"[^a-z ]+", " ", text.lower()).split())):
                return self._stop_job()
            rules = "" if use is None else hands.RULES if use.model_decides else hands.TALK_RULES
            self.turn = Turn(self.brain, self.mouth, list(self.history), marks, self.notify, hands=use, said=text,
                             on_job=self._job_started, rules=rules)

    def _stop_job(self):
        """"Stop that": end the newest job and say so."""
        task = self.jobs[-1]
        ok = self.hands.stop(task)
        self._say("Stopped it." if ok else "I couldn't stop it. You can end it in the harness.")

    def _say(self, line: str):
        """Speak a fixed line as a turn of its own (it can be cut off like any other)."""
        self.turn = Turn(self.brain, self.mouth, list(self.history), [("said", time.perf_counter())], self.notify, fixed=line)

    def _job_started(self, task: str, request: str):
        self.jobs.append(task)
        threading.Thread(target=self._job_wait, args=(task, request), daemon=True).start()

    def _job_wait(self, task: str, request: str):
        """Runs beside the conversation: when the job comes back, Xyle tells you, once nobody is mid-sentence."""
        result = self.hands.wait(task)
        if task in self.jobs:
            self.jobs.remove(task)
        self.notify("task-done", id=task, state=result.get("state", "failed"))
        if result.get("state") == "stopped":
            return  # you stopped it; nothing to report
        text = hands.note(request, result)
        end = time.time() + 180
        while time.time() < end and self.active():
            time.sleep(0.2)
        with self.lock:
            self.close()
            # The whole result is filed as a note, so follow-up questions can be answered from it; what is said
            # out loud is the short spoken part the harness model wrote, word for word.
            self._file("user", text)
            self._say(hands.spoken(result))

    def active(self) -> bool:
        """Still writing or saying its reply."""
        return self.turn is not None and (self.turn.alive() or (self.mouth is not None and self.mouth.speaking()))

    def interrupt(self):
        """Stop mid-reply. History keeps only what you actually heard, so Xyle knows where it was cut off.
        Returns the reply that was cut off (to hand to again() if the interruption turns out to be nothing),
        or None when there was nothing left to cut."""
        with self.lock:
            return self._interrupt()

    def _interrupt(self):
        if self.turn is not None and not self.active():  # nothing left to cut off
            self.close()
            return None
        turn, self.turn = self.turn, None
        if turn is None:
            return None
        t = time.perf_counter()
        turn.cancel.set()
        if self.mouth is not None:
            self.mouth.stop()
        turn.join()
        said = turn.text.strip() if self.mouth is None else heard(turn.spoken, t)
        turn.cut_note = None
        if said:
            self._file("assistant", said + "—", turn.when)
            turn.cut_note = self.history[-1]
        return turn

    def again(self, cut: "Turn") -> bool:
        """Start a reply over. For when it was cut off by a sound that turned out not to be you saying anything
        (a cough, a door, the TV): without this the reply is simply lost and Xyle seems to have stopped answering."""
        with self.lock:
            if self.active() or cut.handed:  # something newer is being said, or the job it started is already running
                return False
            if getattr(cut, "cut_note", None) is not None and self.history and self.history[-1] is cut.cut_note:
                self.history.pop()  # the half-sentence that was heard: it is about to be said whole
            self.turn = Turn(self.brain, self.mouth, list(self.history), [("that was nothing", time.perf_counter())],
                             self.notify, hands=cut.hands, said=cut.said, on_job=cut.on_job, rules=cut.rules,
                             fixed=cut.fixed)
            return True

    def reply_began(self) -> float:
        """When the reply now being made or spoken began (0 if there is none)."""
        turn = self.turn
        return turn.t0 if turn is not None else 0.0

    def close(self):
        """File a finished reply into the history."""
        turn, self.turn = self.turn, None
        if turn is not None:
            turn.join()
            if turn.text.strip():
                self._file("assistant", turn.text.strip(), turn.when)

    def wait(self):
        if self.turn is not None:
            self.turn.join()
        while self.mouth is not None and self.mouth.speaking():
            time.sleep(0.05)

    def reset(self):
        self.interrupt()
        self.history.clear()
        self.transcript.write("(conversation reset)")


def text_chat(conv: Conversation):
    print("Type to talk. /reset forgets the conversation, /quit exits, Ctrl+C stops Xyle mid-reply.")
    while True:
        try:
            line = input("\nYou: ").strip()
        except EOFError:
            return
        if not line:
            continue
        if line in ("/quit", "/exit"):
            return
        if line == "/reset":
            conv.reset()
            print("(Forgot the conversation.)")
            continue
        conv.respond(line, [("you pressed Enter", time.perf_counter())])
        try:
            conv.wait()
        except KeyboardInterrupt:
            conv.interrupt()
            print("  [stopped]")


def voice_chat(conv: Conversation, ears, cfg: dict, blocks=None):
    """Talk until Ctrl+C. blocks: audio from the web page (see Ears.listen); None uses the mic."""
    e = cfg["ears"]
    if blocks is None:
        ears.start()
        print(f"Listening on {ears.mic_name}. Just talk. Ctrl+C quits.")
    cut = None  # a reply that a sound cut off, kept until we know whether that sound was you saying something
    for event in ears.listen(blocks):
        busy = conv.active()
        if event.kind == "stop":  # the web page's stop button
            cut = None
            if busy:
                conv.interrupt()
                print("  [stopped]")
            continue
        if event.kind == "faint":  # much quieter than you: a TV, a game, someone in the next room
            continue
        if event.kind == "barge":
            # A sound that began before this reply did is the tail of what you were already saying (or audio
            # being caught up on after a slow moment). It is not an interruption of the reply.
            if busy and e["barge_in"] and event.t_start >= conv.reply_began():
                cut = conv.interrupt() or cut
                print("  [you cut in]")
            continue
        if busy and (not e["barge_in"] or event.speech_ms < e["barge_in_ms"]):
            # Talking over Xyle: with barge-in off it's probably Xyle's own voice through the speakers;
            # with it on, anything this short is an "mm-hm", not a new turn
            continue
        if not busy and not e["barge_in"] and conv.mouth is not None and event.t_start < conv.mouth.play_end:
            continue  # started while Xyle was still talking
        t_detect = time.perf_counter()
        text = event.transcript.result()  # usually done already: it started early in the pause
        if not text:
            # No words in it. If it cut a reply off, that reply starts over; otherwise nothing happens.
            if cut is not None and conv.again(cut):
                print("  [that wasn't words: starting the reply again]")
            cut = None
            continue
        cut = None
        if hasattr(ears, "note_voice"):
            ears.note_voice(event.level)  # this is how loud you are; much quieter sounds stop counting
        if conv.active():
            conv.interrupt()
        t_heard = time.perf_counter()
        print(f"\nYou: {text}")
        conv.respond(text, [("you stopped", event.t_end), ("pause", t_detect), ("hearing", t_heard)])


def gpu_memory() -> str:
    """From nvidia-smi: on Windows, torch's own figure leaves out memory the driver hasn't committed yet."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        used, total = (int(x) / 1024 for x in out.split(","))
        return f"{used:.1f} of {total:.1f} GB in use."
    except (OSError, ValueError, subprocess.SubprocessError):
        return "unknown (nvidia-smi didn't answer)."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", action="store_true", help="type instead of talking")
    ap.add_argument("--mute", action="store_true", help="don't speak, just print the replies")
    ap.add_argument("--guest", action="store_true", help="someone else is talking to it")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
    if args.guest:
        cfg["persona"]["audience"] = "guest"

    # The brain goes on the GPU first: Ollama quietly runs on the CPU if it finds VRAM short
    print("Waking up the brain...")
    brain = Brain(cfg, ROOT)
    brain.start()
    ears = mouth = None
    if not args.text:
        print("Loading ears (Whisper)...")
        from ears import Ears
        ears = Ears(cfg, ROOT)
    if not args.mute:
        print("Loading voice...")
        from mouth import Mouth
        mouth = Mouth(cfg, ROOT)
    if ears or mouth:
        print(f"Ready. GPU memory: {gpu_memory()}")

    # Jobs are handed off only for the owner, never for a guest (and only if the hands add-on is there)
    helper = hands.Hands(cfg, ROOT) if hands is not None and cfg["persona"]["audience"] == "friend" else None
    if helper is not None:
        print("Hands: the harness is open, so jobs can be handed off." if helper.available()
              else "Hands: the harness isn't open (or hand-offs are off), so this run only talks.")
    conv = Conversation(brain, mouth, transcript=Transcript.from_config(cfg, "text" if args.text else "voice"),
                        hands=helper)
    try:
        if ears:
            voice_chat(conv, ears, cfg)
        else:
            text_chat(conv)
    except KeyboardInterrupt:
        pass
    finally:
        conv.interrupt()
    print("\nBye.")


if __name__ == "__main__":
    main()
