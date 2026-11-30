"""Checks of the listening loop without a microphone, Whisper or the voice: scripted sounds in, what happens out.

    python test_loop.py

Covers the "it stops answering" case: a sound cuts a reply off, turns out not to be words, and the reply used to be
lost for good.
"""
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

import ears as ears_module
from ears import BLOCK, BLOCK_MS, Ears, Heard, echoes_hotwords
from xyle import Conversation, voice_chat

CFG = {"ears": {"barge_in": True, "barge_in_ms": 300, "end_silence_ms": 600, "min_speech_ms": 250}}


def done(text: str) -> Future:
    f: Future = Future()
    f.set_result(text)
    return f


class SlowBrain:
    """Answers "reply to <last thing said>" one word at a time, slowly enough to be cut off."""
    max_history = 40

    def __init__(self, delay=0.12):
        self.delay, self.calls = delay, 0

    def reply(self, history, cancel=None, max_tokens=None, tools=None, rules=""):
        self.calls += 1
        said = next(m["content"] for m in reversed(history) if m["role"] == "user")
        for word in f"This is the whole reply to {said}. ".split(" "):
            if cancel is not None and cancel.is_set():
                return
            time.sleep(self.delay)
            yield word + " "


class ScriptedEars:
    """Yields the given events; a number in the script is a pause in seconds, a callable is called for its event."""

    def __init__(self, script):
        self.script, self.levels = script, []

    def listen(self, blocks=None):
        for step in self.script:
            if isinstance(step, (int, float)):
                time.sleep(step)
            else:
                yield step() if callable(step) else step

    def note_voice(self, level):
        self.levels.append(level)


def run(script, brain=None):
    brain = brain or SlowBrain()
    conv = Conversation(brain, None)
    voice_chat(conv, ScriptedEars(script), CFG, blocks=queue.Queue())
    conv.wait()
    conv.close()
    return conv, brain


def now():
    return time.perf_counter()


def said(t0=None, text="hello", ms=900, level=0.1):
    return lambda: Heard("utterance", now() - 1.0 if t0 is None else t0, now(), ms, done(text), level)


def test_noise_cuts_the_reply_and_it_starts_over():
    # You ask; while the reply is being made, a cough (speech-like for 0.3 s, no words in it).
    conv, brain = run([said(text="what is the plan"), 0.35,
                       lambda: Heard("barge", now(), level=0.1), 0.2,
                       lambda: Heard("utterance", now() - 0.3, now(), 320, done(""), 0.1), 3.0])
    replies = [m["content"] for m in conv.history if m["role"] == "assistant"]
    assert replies and replies[-1] == "This is the whole reply to what is the plan.", replies
    assert not any(r.endswith("—") for r in replies), f"the half-reply should not be left in the history: {replies}"
    assert brain.calls == 2, "the reply was made again after the noise"
    assert [m["content"] for m in conv.history if m["role"] == "user"] == ["what is the plan"], "you were not made to ask twice"


def test_a_sound_from_before_the_reply_began_does_not_cut_it():
    # The loop was behind: a sound that started before the reply did is reported just after the reply starts.
    early = now()
    conv, brain = run([0.05, said(text="tell me a joke"), 0.2,
                       lambda: Heard("barge", early, level=0.1), 2.5])
    assert [m["content"] for m in conv.history if m["role"] == "assistant"] == ["This is the whole reply to tell me a joke."]
    assert brain.calls == 1


def test_really_talking_over_it_still_interrupts():
    conv, brain = run([said(text="first question"), 0.35,
                       lambda: Heard("barge", now(), level=0.1), 0.3,
                       said(text="no wait, second question"), 3.0])
    replies = [m["content"] for m in conv.history if m["role"] == "assistant"]
    assert replies[-1] == "This is the whole reply to no wait, second question.", replies
    users = [m["content"] for m in conv.history if m["role"] == "user"]
    assert users == ["first question", "no wait, second question"], users


def test_an_empty_sound_over_a_reply_does_not_cut_it():
    # No barge was reported (say it was stale), then its utterance arrives with no words: the reply carries on.
    conv, brain = run([said(text="keep going"), 0.3,
                       lambda: Heard("utterance", now() - 0.5, now(), 400, done(""), 0.1), 2.5])
    assert [m["content"] for m in conv.history if m["role"] == "assistant"] == ["This is the whole reply to keep going."]
    assert brain.calls == 1


def test_faint_sounds_are_ignored_and_your_level_is_learned():
    script = [said(text="hi there", level=0.2), 0.3, lambda: Heard("faint", now(), now(), 800, None, 0.01), 2.5]
    ears = ScriptedEars(script)
    conv = Conversation(SlowBrain(), None)
    voice_chat(conv, ears, CFG, blocks=queue.Queue())
    conv.wait()
    conv.close()
    assert ears.levels == [0.2], ears.levels
    assert [m["content"] for m in conv.history if m["role"] == "assistant"] == ["This is the whole reply to hi there."]


# ---------------------------------------------------------------- the ears themselves, with a scripted VAD

def scripted_ears(quiet_ratio=0.3):
    e = object.__new__(Ears)  # no Whisper, no microphone
    e.end_silence_ms, e.min_speech_ms, e.barge_in_ms = 600, 250, 300
    e.hotwords, e.quiet_ratio, e.usual = None, quiet_ratio, 0.0
    e.pool = ThreadPoolExecutor(max_workers=1)
    e.heard = []
    e.transcribe = lambda audio: e.heard.append(len(audio)) or "some words"
    probs = []
    e.vad = lambda block, sr: type("P", (), {"item": lambda self: probs.pop(0)})()
    e.vad.reset_states = lambda: None
    e.probs = probs
    return e


def feed(e, pieces):
    """pieces: (seconds, speech?, loudness). Returns the events listen() gives for them."""
    q = queue.Queue()
    t = 100.0
    for seconds, speech, amp in pieces:
        for _ in range(int(seconds * 1000 / BLOCK_MS)):
            q.put((np.full(BLOCK, amp, np.float32), t))
            e.probs.append(0.9 if speech else 0.05)
            t += BLOCK_MS / 1000
    q.put(None)
    orig = ears_module.torch.from_numpy
    try:
        ears_module.torch.from_numpy = lambda block: block  # the scripted VAD does not need a tensor
        return list(e.listen(q))
    finally:
        ears_module.torch.from_numpy = orig


def test_ears_report_how_loud_and_drop_what_is_far_quieter_than_you():
    e = scripted_ears()
    events = feed(e, [(0.2, False, 0.0), (1.0, True, 0.2), (0.8, False, 0.0)])
    assert [x.kind for x in events] == ["barge", "utterance"], [x.kind for x in events]
    assert abs(events[1].level - 0.2) < 0.01, events[1].level
    assert events[1].transcript.result() == "some words"
    e.note_voice(events[1].level)
    transcribed = len(e.heard)
    # The TV in the room: speech-like, but a tenth as loud. No interruption, no transcription.
    events = feed(e, [(0.2, False, 0.0), (2.0, True, 0.02), (0.8, False, 0.0)])
    assert [x.kind for x in events] == ["faint"], [x.kind for x in events]
    assert len(e.heard) == transcribed, "a faint sound is not sent to Whisper"
    # You, a bit quieter than usual, still count.
    events = feed(e, [(0.2, False, 0.0), (1.0, True, 0.1), (0.8, False, 0.0)])
    assert [x.kind for x in events] == ["barge", "utterance"], [x.kind for x in events]
    # With the filter off, everything counts.
    e2 = scripted_ears(quiet_ratio=0)
    e2.note_voice(0.2)
    assert [x.kind for x in feed(e2, [(1.0, True, 0.02), (0.8, False, 0.0)])] == ["barge", "utterance"]


def test_whisper_reading_the_hotwords_back_is_not_something_you_said():
    hot = "Qwen Ollama LoRA VRAM CUDA Maya Tomas"
    assert echoes_hotwords("Tifo Lama LoRA VRAM CUDA", hot)
    assert echoes_hotwords("Qwen Ollama LoRA VRAM CUDA.", hot)
    assert not echoes_hotwords("I need more VRAM to train a LoRA with CUDA on this card", hot)
    assert not echoes_hotwords("Maya said hi", hot)
    assert not echoes_hotwords("hello there", hot)
    assert not echoes_hotwords("LoRA VRAM CUDA", None)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok    {name}")
        except AssertionError as err:
            failed += 1
            print(f"FAIL  {name}: {err}")
    print(f"{len(tests) - failed} of {len(tests)} passed")
    raise SystemExit(1 if failed else 0)
