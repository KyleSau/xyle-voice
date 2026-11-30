"""Xyle's ears: the microphone, Silero VAD to tell when you start and stop talking, and
Whisper large-v3-turbo (8-bit, through faster-whisper) to turn what you said into text.

Transcription starts a moment into each pause, while Xyle is still waiting to be sure you've
finished. That hides Whisper's time inside the pause, and it wakes the GPU up: after a few
seconds idle (you talking) its first burst of work runs about 3x slower."""
import os
import queue
import re
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sounddevice as sd
import torch  # first: CTranslate2 (under faster-whisper) uses the CUDA libraries that ship with torch

if os.name == "nt":
    os.add_dll_directory(str(Path(torch.__file__).parent / "lib"))
from faster_whisper import WhisperModel  # noqa: E402
from silero_vad import load_silero_vad  # noqa: E402

SR = 16000
BLOCK = 512                 # Silero VAD takes 32 ms blocks at 16 kHz
BLOCK_MS = BLOCK * 1000 // SR
START_PROB, STOP_PROB = 0.5, 0.35   # speech starts above the first, counts as silence below the second
PREROLL_MS = 320            # audio kept from just before speech starts, so the first word isn't clipped
TAIL_MS = 200               # silence kept after the last word
EARLY_MS = 250              # silence before transcription starts (if you keep talking, it's redone later)
MAX_UTTERANCE_MS = 30000
# Things Whisper writes for noise or silence (they come from video subtitles in its training data).
INVENTED = re.compile(r"sous-titrage|subtitles? by|amara\.org|thanks? (?:you )?for watching|please subscribe", re.IGNORECASE)


@dataclass
class Heard:
    # "barge": you've been talking for barge_in_ms. "utterance": you finished.
    # "faint": a sound much quieter than your voice came and went (a TV, a game, someone across the room).
    kind: str
    t_start: float          # time.perf_counter() when you started talking
    t_end: float = 0.0      # ...and when the last word was captured
    speech_ms: int = 0
    transcript: Future | None = None   # resolves to the text of an utterance
    level: float = 0.0      # how loud it was (RMS of the voiced part)


def _wasapi() -> int:
    return next((i for i, api in enumerate(sd.query_hostapis()) if api["name"] == "Windows WASAPI"), sd.default.hostapi)


def find_mic(name: str) -> int:
    api = _wasapi()
    if not name:
        return sd.query_hostapis(api)["default_input_device"]
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] == api and d["max_input_channels"] > 0 and d["name"] == name:
            return i
    names = [d["name"] for d in sd.query_devices() if d["hostapi"] == api and d["max_input_channels"] > 0]
    raise SystemExit(f"No microphone named '{name}'. Available: {', '.join(names)}")


class Ears:
    def __init__(self, cfg: dict, root: Path):
        e = cfg["ears"]
        self.end_silence_ms = e["end_silence_ms"]
        self.min_speech_ms = e["min_speech_ms"]
        self.barge_in_ms = e["barge_in_ms"]
        self.hotwords = e.get("hotwords") or None
        # Sounds this much quieter than your own voice are not you: 0.3 means under 30% of your usual level.
        # Your level is learned from what you say (note_voice); until then nothing is filtered. 0 turns it off.
        self.quiet_ratio = float(e.get("quiet_ratio", 0.3))
        self.usual = 0.0
        self.whisper = WhisperModel(str(root / e["whisper"]), device="cuda", compute_type="int8_float16")
        self.vad = load_silero_vad(onnx=True)
        self.mic_setting = e["mic"]
        self.mic = None
        self.blocks: queue.Queue = queue.Queue()
        self.stream = None
        self.pool = ThreadPoolExecutor(max_workers=1)  # transcribes while listening carries on
        # The first transcription sets up GPU kernels; take that hit now
        self.transcribe(np.zeros(SR, np.float32))

    @property
    def mic_name(self) -> str:
        return sd.query_devices(self.mic)["name"]

    def start(self):
        """Open the microphone. (The web app feeds its own audio to listen() instead.)"""
        self.mic = find_mic(self.mic_setting)

        def on_audio(indata, frames, time_info, status):
            self.blocks.put((indata[:, 0].copy(), time.perf_counter()))
        wasapi = sd.query_hostapis(sd.query_devices(self.mic)["hostapi"])["name"] == "Windows WASAPI"
        self.stream = sd.InputStream(samplerate=SR, blocksize=BLOCK, device=self.mic, channels=1, dtype="float32",
                                     latency="low", callback=on_audio,
                                     extra_settings=sd.WasapiSettings(auto_convert=True) if wasapi else None)
        self.stream.start()

    def listen(self, blocks: queue.Queue | None = None):
        """Yield a Heard for each thing you say: "barge" once you've talked for barge_in_ms
        (so Xyle can stop talking), then "utterance" with its transcript once you pause.

        blocks: (audio block, time) pairs from somewhere other than the mic, such as the web page.
        A Heard put in it passes straight through (the page's stop button); None ends listening."""
        blocks = self.blocks if blocks is None else blocks
        self.vad.reset_states()
        preroll = deque(maxlen=PREROLL_MS // BLOCK_MS)
        speech = None
        while True:
            try:
                item = blocks.get(timeout=0.5)  # with a timeout so Ctrl+C gets through
            except queue.Empty:
                continue
            if item is None:
                return
            if isinstance(item, Heard):
                yield item
                continue
            block, t = item
            prob = self.vad(torch.from_numpy(block), SR).item()
            if speech is None:
                preroll.append(block)
                if prob >= START_PROB:
                    speech, t_start, t_last = list(preroll), t, t
                    voiced_ms, silence_ms, barged, early = BLOCK_MS, 0, False, None
                    power, voiced = float(np.mean(block ** 2)), 1
                    preroll.clear()
                continue
            speech.append(block)
            if prob >= STOP_PROB:
                voiced_ms += BLOCK_MS
                silence_ms = 0
                t_last = t
                early = None  # still talking: an early transcript would miss the rest
                power += float(np.mean(block ** 2))
                voiced += 1
            else:
                silence_ms += BLOCK_MS
            level = (power / voiced) ** 0.5
            # Much quieter than you: someone else's sound. It never interrupts and is never transcribed
            # (transcribing a TV for 30 seconds at a time is what starves the voice of the GPU).
            faint = self.quiet_ratio > 0 and self.usual > 0 and level < self.quiet_ratio * self.usual
            if not barged and voiced_ms >= self.barge_in_ms and not faint:
                barged = True
                yield Heard("barge", t_start, level=level)
            if silence_ms >= EARLY_MS and early is None and voiced_ms >= self.min_speech_ms and not faint:
                early = self.pool.submit(self.transcribe, np.concatenate(speech))
            if silence_ms >= self.end_silence_ms or len(speech) * BLOCK_MS >= MAX_UTTERANCE_MS:
                if voiced_ms >= self.min_speech_ms:
                    if faint and not barged:
                        yield Heard("faint", t_start, t_last, voiced_ms, level=level)
                    else:
                        if early is None:  # cut off at the length limit, mid-speech (or it got quiet at the end)
                            early = self.pool.submit(self.transcribe, np.concatenate(speech))
                        yield Heard("utterance", t_start, t_last, voiced_ms, early, level)
                elif barged:
                    # It interrupted but was too short to be anything: say so, so a cut-off reply can restart
                    yield Heard("utterance", t_start, t_last, voiced_ms, _nothing(), level)
                speech = None

    def note_voice(self, level: float):
        """Tell the ears how loud something you really said was. A slow average, so one shout or one mumble
        doesn't move it much."""
        if level > 0:
            self.usual = level if self.usual <= 0 else 0.85 * self.usual + 0.15 * level

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _ = self.whisper.transcribe(audio, language="en", beam_size=1, without_timestamps=True,
                                              condition_on_previous_text=False, hotwords=self.hotwords)
        # Whisper invents words for noise. Those segments come out as "probably not speech" or with low confidence.
        text = " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.6 and s.avg_logprob > -1.0).strip()
        return "" if echoes_hotwords(text, self.hotwords) or INVENTED.search(text) else text


def _nothing() -> Future:
    f: Future = Future()
    f.set_result("")
    return f


def echoes_hotwords(text: str, hotwords: str | None) -> bool:
    """On noise, Whisper sometimes just reads the hotword list back, a little garbled ("Tifo Lama LoRA VRAM
    CUDA"). True when at least three of the words are hotwords and they make up most of what was "said"."""
    if not hotwords or not text:
        return False
    known = {w.lower() for w in hotwords.split()}
    words = [w.strip(".,!?;:\"'").lower() for w in text.split()]
    words = [w for w in words if w]
    hits = sum(w in known for w in words)
    return hits >= 3 and hits >= 0.6 * len(words)
