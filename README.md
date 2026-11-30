# Xyle Voice

Talk out loud with an AI version of yourself that answers in your own cloned voice. It all runs on
your PC: nothing you say and nothing it says leaves the machine.

```
mic → Silero VAD → Whisper turbo → Qwen3.5 4B (Ollama, thinking off) → your voice (Qwen3-TTS) → speakers
```

Everything streams. Whisper starts transcribing a moment into your pause, and the voice starts on
the first sentence while the language model is still writing the rest. From when you stop talking
to the first word back is about one second, and 0.6 s of that is waiting to be sure you have
finished.

The voice comes from [xyle-voice-studio](https://github.com/KyleSau/xyle-voice-studio): record
yourself for half an hour there, train a voice, then point this project at it.

Use it with your own voice, or with the voice of someone who has clearly said yes.

## What you need

- **[xyle-voice-studio](https://github.com/KyleSau/xyle-voice-studio) set up, with a voice
  trained.** This project uses the studio's Python environment and speech code, so the two folders
  sit side by side.
- **Windows 10 or 11 and an NVIDIA graphics card with 12 GB of memory.** Built and used on
  Windows 11 with an RTX 4070 Ti. Three models are loaded at once (see "Graphics memory" below).
- **[Ollama](https://ollama.com/download)**, which runs the language model.
- **Headphones.** Through speakers the microphone hears the voice and it interrupts itself.

## Setup

**1. Put this folder next to the studio.**

```
somewhere\
  xyle-voice-studio\     set up, with voices\<your voice>\ in it
  xyle-voice\            this project
```

```powershell
git clone https://github.com/KyleSau/xyle-voice.git
cd xyle-voice
```

**2. Add the few extra packages** to the studio's Python environment:

```powershell
..\xyle-voice-studio\.venv\Scripts\python -m pip install -r requirements.txt
```

**3. Download the speech-to-text model** (about 1.6 GB):

```powershell
..\xyle-voice-studio\.venv\Scripts\huggingface-cli download deepdml/faster-whisper-large-v3-turbo-ct2 --local-dir models/whisper-large-v3-turbo-ct2
```

**4. Build the language model.** With Ollama installed and running:

```powershell
ollama pull qwen3.5:4b
ollama create xyle -f Modelfile
```

`Modelfile` sets the sampling Qwen recommends for chat. Xyle always asks the model with thinking
switched off, which is what keeps replies starting in about a quarter of a second.

**5. Point it at your voice.** Open `config.toml` and change `myvoice` to the name you trained:

```toml
voice = "../xyle-voice-studio/voices/myvoice"
```

**6. Make it you.** Edit the two files in `persona\`:

- `persona\xyle.md` is what the model is told about who it is and how to talk. Rewrite "Who you
  are", "How you think" and the example exchanges at the bottom so they sound like you. Keep it
  short: a small model follows a short prompt better than a long one.
- `persona\facts.md` holds the only facts it may use about your life, one per line. Anything not
  listed it treats as unknown, so it will not make up a job or a hometown for you.

Both are read again on every turn, so you can edit them while it is running.

## Run it

Double-click `xyle.bat`, or from PowerShell in this folder:

```
xyle.bat                 voice chat: just talk (wear headphones)
xyle.bat --text          type, and it answers out loud
xyle.bat --text --mute   text only: the quickest way to tune the persona
xyle.bat --guest         for someone else talking to it: it says up front that it is an AI
```

It takes a minute to load. Then talk. It answers when you pause; talk over it to cut it off.

Close the studio's speak app (`3_speak.bat`) first. Both load the voice model and the card does not
have room for two copies.

### In a browser, or on your phone

```
web.bat                  serve the page on this PC and print its link
web.bat --guest          for someone else
```

Open the printed `http://localhost:8770/?key=...` link, press Start, allow the microphone, and
talk. Press the orb (or Stop) to cut it off, or just talk over it. Run only one of `xyle.bat` and
`web.bat` at a time.

**On your phone:** set `tunnel = true` under `[web]` in `config.toml` and install
[cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)
(`winget install Cloudflare.cloudflared`). `web.bat` then also prints a public https link and a QR
code. Anyone who has that link can talk to your voice. The link carries a random key that changes
every run, and the address changes every run too; still, treat it like a password and leave the
tunnel off when you are not using it.

## Settings worth knowing

All in `config.toml`, with a comment on each.

| Setting | What it does |
|---|---|
| `[voice] voice` | which trained voice speaks |
| `[voice] temperature` | lower is steadier, higher is livelier |
| `[persona] audience` | `friend`: it just talks as you. `guest`: it tells people up front it is an AI |
| `[ears] end_silence_ms` | how long you pause before it answers (600) |
| `[ears] barge_in` | whether talking over it interrupts it. Needs headphones |
| `[ears] quiet_ratio` | sounds this much quieter than your voice are ignored (0.3 = under 30%) |
| `[ears] hotwords` | unusual words Whisper should expect: names, products, jargon |
| `[log] transcripts` | where each conversation is written; empty turns that off |

## If something goes wrong

- **It hears you (your words show up) but stops answering.** Something else is making sound: a TV,
  a game, another person, or its own voice coming out of speakers. A sound that cuts a reply off
  and turns out not to be words makes the reply start over, and sounds much quieter than you are
  ignored, but a loud voice nearby is still a voice. Wear headphones, raise `quiet_ratio`, or set
  `barge_in = false`.
- **It does not react when you speak softly.** Lower `quiet_ratio`, or set it to 0.
- **It interrupts itself.** That is its own voice reaching the microphone. Use headphones, or set
  `barge_in = false`.
- **"Ollama has no model 'xyle'".** Do step 4 of the setup.
- **"No voice at ..."** The `voice` path in `config.toml` does not point at a folder made by the
  studio's `train.py`.
- **Replies start slowly, or it warns that the model is not fully on the graphics card.** The card
  is full. See below.

## Graphics memory

With everything loaded on a 12 GB card, about 11 GB is in use: Windows and your apps around 2 GB,
the language model around 3 GB, the voice around 5 GB and Whisper around 1 GB. Browsers, Discord
and games all use graphics memory. When the card fills up, replies slow down badly, so close what
you can before starting. `Modelfile` has a note on saving about 650 MB.

## Files

| | |
|---|---|
| `config.toml` | voice, model, microphone and speakers, turn-taking |
| `persona\xyle.md` | what the model is told about who it is and how to talk |
| `persona\facts.md` | the only facts it may use about your life |
| `Modelfile` | builds the `xyle` model in Ollama |
| `brain.py` / `ears.py` / `mouth.py` | language model, microphone + voice detection + Whisper, the voice |
| `speech.py` | splits streamed text into sentences to speak and strips markdown and emoji |
| `xyle.py` | the conversation: turn-taking, interruptions, timing |
| `web.py` / `web\` | the browser version: server, optional tunnel, the page, the microphone code |
| `test_loop.py` | checks of the turn-taking with scripted sounds: `python test_loop.py` |
| `transcripts\` | your conversations, one text file each (not added to Git) |

`xyle.py` and `web.py` also look for an optional `hands.py`, an add-on for handing spoken jobs to an
agent app. It is not part of this repository; without it Xyle only talks.

## Credits

- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (the voice) and Qwen3.5 (the language model) by
  Alibaba's Qwen team
- [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) by OpenAI, run
  through [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [Silero VAD](https://github.com/snakers4/silero-vad) for telling speech from silence
- [Ollama](https://ollama.com) for running the language model

The models have their own licenses; read them on their pages.
