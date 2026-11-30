"""Turn the LLM's streamed text into chunks the voice can speak.

Chunks are whole sentences, which the voice model phrases best. The LLM writes much faster
than speech, so waiting for a full sentence costs little; only a long first sentence is cut
early, at a comma, so the voice can start sooner."""
import re

PAUSE_CLAUSE, PAUSE_SENTENCE, PAUSE_PARAGRAPH = 0.1, 0.25, 0.5
FIRST_CUT_WORDS = 12   # a first sentence this long may be cut at a comma...
FIRST_MIN_WORDS = 5    # ...if at least this many words come before it
MAX_CHARS = 220        # a sentence longer than this is cut at its last comma (or space)
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "vs", "e.g", "i.e", "st", "jr", "sr", "approx"}

SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]]*(?=\s)")
CLAUSE_END = re.compile(r"[,;:](?=\s)|\s[-–—](?=\s)|—")
URL = re.compile(r"https?://\S+|www\.\S+")
STAGE = re.compile(r"[*(\[]\s*(?:laugh|chuckl|sigh|grin|smirk|shrug|paus|smil|snort|scoff|groan)\w*[^*)\]]{0,30}[*)\]]",
                   re.IGNORECASE)
MARKERS = re.compile(r"^\s*(?:[-*•>#]+|\d+[.)])\s+", re.MULTILINE)
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]")


def speakable(text: str) -> str:
    """Strip what shouldn't be read aloud: markdown, emojis, links, *stage directions*."""
    text = text.replace("<think>", "").replace("</think>", "")
    text = URL.sub("a link", text)
    text = STAGE.sub(" ", text)
    text = MARKERS.sub("", text)
    text = re.sub(r"[*_`#~]+", "", text)
    text = EMOJI.sub("", text)
    text = text.replace("&", " and ").replace("%", " percent")
    text = re.sub(r"\s+", " ", text).strip()
    return text if re.search(r"[A-Za-z0-9]", text) else ""


class Chunker:
    """Feed it text as it streams in; it hands back (chunk, pause after it) pairs."""

    def __init__(self):
        self.buffer = ""
        self.first = True

    def feed(self, text: str) -> list[tuple[str, float]]:
        self.buffer += text
        out = []
        while (cut := self._cut()) is not None:
            end, pause = cut
            chunk, self.buffer = self.buffer[:end], self.buffer[end:]
            if clean := speakable(chunk):
                out.append((clean, pause))
                self.first = False
        return out

    def flush(self) -> list[tuple[str, float]]:
        chunk, self.buffer = self.buffer, ""
        return [(clean, PAUSE_SENTENCE)] if (clean := speakable(chunk)) else []

    def _cut(self) -> tuple[int, float] | None:
        buf = self.buffer
        cuts = []
        for m in SENTENCE_END.finditer(buf):
            word = re.findall(r"[\w.]+$", buf[:m.start()])
            initial = len(word[0]) == 1 and word[0].isupper() and word[0] not in "IA" if word else False
            if word and (word[0].lower().rstrip(".") in ABBREVIATIONS or initial):
                continue  # "Dr. Smith", "J. R. R."
            cuts.append((m.end(), PAUSE_SENTENCE))
            break
        if (nl := buf.find("\n")) >= 0:
            cuts.append((nl + 1, PAUSE_PARAGRAPH))
        if cuts:
            return min(cuts)
        words = len(buf.split())
        if (self.first and words >= FIRST_CUT_WORDS) or len(buf) > MAX_CHARS:
            clauses = [m.end() for m in CLAUSE_END.finditer(buf) if len(buf[:m.end()].split()) >= FIRST_MIN_WORDS]
            if clauses:
                return (clauses[0] if self.first else clauses[-1]), PAUSE_CLAUSE
            if len(buf) > MAX_CHARS:
                return buf.rfind(" ", 0, MAX_CHARS) + 1 or MAX_CHARS, PAUSE_CLAUSE
        return None
