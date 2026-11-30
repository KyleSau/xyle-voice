"""Xyle's mouth: speaks text in the cloned voice, playing audio while it's still being generated.

The speech code comes from the voice project: fast.py (streaming generation) and player.py
(playback). Any voice folder made by its train.py works; set it in config.toml."""
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 24000


@dataclass
class Spoken:
    text: str
    start: float    # time.perf_counter() when its audio starts playing
    end: float      # ...and when it's done, pause included


def heard(spoken: list[Spoken], t: float) -> str:
    """Roughly the words that had been played by time t."""
    words = []
    for s in spoken:
        w = s.text.split()
        if t >= s.end:
            words += w
            continue
        if t > s.start:
            words += w[:int(len(w) * (t - s.start) / (s.end - s.start))]
        break
    return " ".join(words)


class Mouth:
    def __init__(self, cfg: dict, root: Path, player=None):
        """player: where the audio goes, anything with put(audio) and stop(). None means the speakers."""
        v = cfg["voice"]
        sys.path.insert(0, str((root / v["project"]).resolve()))
        import fast
        from common import FINETUNED_LANGUAGE, limit_gpu_memory, load_model, voice_speaker

        voice_dir = (root / v["voice"]).resolve()
        if not (voice_dir / "model.safetensors").exists():
            raise SystemExit(f"No voice at {voice_dir}. Set [voice] voice in config.toml to a folder made by train.py.")
        self.fast = fast
        self.name = voice_dir.name
        limit_gpu_memory()  # running out then raises an error instead of quietly spilling into system RAM
        self.tts = fast.speed_up(load_model(voice_dir))
        self.speaker = voice_speaker(voice_dir)
        self.language = FINETUNED_LANGUAGE
        self.temperature = v["temperature"]
        if player is None:
            from player import Player, default_output
            player = Player()
            player.use(v["play_on"] or [default_output()])
        self.player = player
        self.play_end = 0.0  # when everything queued so far will have finished playing
        self.say("Hi.", 0, threading.Event(), play=False)  # the first pass sets up GPU kernels; take it now

    def say(self, text: str, pause: float, cancel: threading.Event, play: bool = True) -> Spoken | None:
        """Generate `text` and queue its audio as it comes, then `pause` seconds of silence.
        Returns once it's all generated (playback runs on) or as soon as `cancel` is set."""
        t = self.temperature
        # A cap for the rare case where the voice model rambles: ~3x a normal speaking pace
        gen = dict(temperature=t, subtalker_temperature=t, max_new_tokens=min(2048, 60 + 3 * len(text)))
        run = lambda: self.tts.generate_custom_voice(text=text, speaker=self.speaker, language=self.language, **gen)
        start = None
        for audio in self.fast.stream(self.tts, run, cancel=cancel):
            if cancel.is_set():
                break
            if play:
                at = self._queue(np.clip(audio, -0.99, 0.99))
                start = at if start is None else start
        if start is None:
            return None
        if not cancel.is_set() and pause:
            self._queue(np.zeros(int(SR * pause), np.float32))
        return Spoken(text, start, self.play_end)

    def _queue(self, audio: np.ndarray) -> float:
        start = max(time.perf_counter(), self.play_end)
        self.play_end = start + len(audio) / SR
        self.player.put(audio)
        return start

    def speaking(self) -> bool:
        return time.perf_counter() < self.play_end

    def stop(self):
        self.player.stop()
        self.play_end = time.perf_counter()
