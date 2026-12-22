"""Segment rendering for TFO-03 conditions. A condition is a list of segment codes (X/S/M audio, Q/O/N text).
Text segments end with '\\n' when another segment follows; adjacent text segments therefore read 'Q\\nO' exactly like P0."""
import numpy as np
from .common import CFG, build_QO

# Neutral listening instructions of increasing length (no reference to any item, option or answer).
N_BANK = [
    "Listen to the audio.",
    "Listen to the audio clip.",
    "Listen carefully to the audio clip.",
    "Listen carefully to the following audio clip.",
    "Listen carefully to the following audio clip in full.",
    "Listen carefully to the whole of the following audio clip.",
    "Listen carefully to the following audio clip from beginning to end.",
    "Listen carefully to the following audio clip from its beginning to its end.",
    "Listen carefully to the following audio clip and pay attention to what you hear.",
    "Listen carefully to the following audio clip and pay attention to everything you hear.",
    "Listen carefully to the following audio clip and pay close attention to everything you hear.",
    "Listen carefully to the following audio clip, paying attention to everything you hear from beginning to end.",
    "Listen carefully to the following audio clip, paying close attention to everything you hear from its beginning to its end.",
    "Listen carefully to the following audio clip. Pay attention to every sound, voice and musical element you hear.",
    "Listen carefully to the following audio clip. Pay attention to every sound, voice and musical element you hear from beginning to end.",
    "Listen carefully to the following audio clip. Pay close attention to every sound, voice and musical element that you hear from beginning to end.",
    "Listen carefully to the following audio clip. Pay attention to every sound, voice and musical element you hear, and to the order in which they occur.",
    "Listen carefully to the following audio clip. Pay attention to every sound, voice and musical element you hear, and to the order in which they occur, from beginning to end.",
    "Listen carefully to the following audio clip. Pay close attention to every sound, voice and musical element that you hear, the order in which they occur, and how they change over time.",
    "Listen carefully to the following audio clip. Pay close attention to every sound, voice and musical element that you hear, the order in which they occur, and how they change over time, from beginning to end.",
    "Listen carefully to the following audio clip. Pay close attention to every sound, voice and musical element that you hear, the order in which they occur, and how they change over time. Notice both the foreground and the background, from beginning to end.",
    "Listen carefully to the following audio clip. Pay close attention to every sound, voice and musical element that you hear, the order in which they occur, and how they change over time. Notice both the foreground and the background, and keep track of anything that starts, stops or repeats, from the beginning to the very end of the recording.",
    "Listen carefully to the following audio clip. Pay close attention to every sound, voice and musical element that you hear, the order in which they occur, and how they change over time. Notice both the foreground and the background, keep track of anything that starts, stops or repeats, and pay attention to pitch, loudness, rhythm and timing, from the beginning to the very end of the recording.",
]


def n_tokens(tok, s):
    return len(tok.encode(s, add_special_tokens=False))


class NeutralPicker:
    """Picks the bank sentence whose token length (model tokenizer) is closest to the question's."""
    def __init__(self, tok):
        self.tok = tok; self.lens = [n_tokens(tok, s) for s in N_BANK]
    def pick(self, question):
        q = n_tokens(self.tok, question); j = int(np.argmin([abs(l - q) for l in self.lens]))
        return N_BANK[j], self.lens[j], q


def segments_for(cond, question, shown_choices, wav, sil, mis, neutral):
    """Returns list of ("audio", np.ndarray) / ("text", str) for the condition."""
    Q, O = build_QO(question, shown_choices)
    aud = {"X": wav, "S": sil, "M": mis}; txt = {"Q": Q, "O": O, "N": neutral}
    out = []
    for code in CFG["conditions"][cond]["segments"]:
        out.append(("audio", aud[code]) if code in aud else ("text", txt[code]))
    return out


def render_text_parts(segments):
    """Text joining rule shared by all adapters: text segment + '\\n' if another segment follows."""
    n = len(segments); parts = []
    for i, (k, v) in enumerate(segments):
        parts.append((k, v + ("\n" if i < n - 1 else "")) if k == "text" else (k, v))
    return parts
