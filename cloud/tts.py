"""Cloud voice + word timings for "ML, Line by Line" in one step.

    .venv/bin/python cloud/tts.py script/part-NN-x.txt audio/part-NN-x.wav \
        --voice af_heart --words build/part-NN/words.json --transcript build/part-NN/transcript.txt

Same Kokoro v1.0 voice (af_heart) as the local pipeline, run through ONNX. Word times are exact:
they come from Kokoro's own per-phoneme durations (1 duration unit = 600 samples at 24 kHz),
so there is no speech recognition step, and none of its timing errors.

words.json has the faster-whisper shape the local words.py is expected to emit:
  {"text": ..., "duration": s, "words": [{"word","start","end"}], "segments": [{"start","end","text","words"}]}
transcript.txt lists every paragraph as  word  /phonemes/  start-end  so pronunciation can be
checked by reading how espeak will say each term (e.g. "np" -> /ˌɛnpˈiː/).
"""
import argparse, json, re, sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from kokoro_onnx import Kokoro

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
SR, HOP = 24000, 600
SENT_GAP, PARA_GAP, LEAD, TAIL = 0.25, 0.6, 0.3, 0.6
MAX_TOK = 500


def sentences(par):
    return [s for s in re.split(r"(?<=[.!?])\s+", par.strip()) if s]


def chunks(sent, k):
    """Split a sentence that phonemizes past the token limit at commas, then at words."""
    if len(k.tokenizer.phonemize(sent, "en-us")) <= MAX_TOK:
        return [sent]
    parts = re.split(r"(?<=[,;:])\s+", sent)
    if len(parts) == 1:
        w = sent.split()
        parts = [" ".join(w[: len(w) // 2]), " ".join(w[len(w) // 2:])]
    return [c for p in parts for c in chunks(p, k)]


def word_spans(words, ph, k):
    """Map each text word to a [start, end) range of phoneme characters in ph."""
    groups, pos = [], 0
    for g in ph.split(" "):
        groups.append((pos, pos + len(g)))
        pos += len(g) + 1
    lens = [max(1, len(k.tokenizer.phonemize(w, "en-us").replace(" ", ""))) for w in words]
    if len(groups) == len(words):
        return groups
    # espeak merged words ("on the" -> "ɔnðə") or split one: align words to phoneme groups with a
    # small DP (1:1, up to 3 words in one group, or one word over up to 3 groups), cost = length gap
    W, G = len(words), len(groups)
    glen = [b - a for a, b in groups]
    INF = float("inf")
    cost = [[INF] * (G + 1) for _ in range(W + 1)]
    back = [[None] * (G + 1) for _ in range(W + 1)]
    cost[0][0] = 0
    for i in range(W + 1):
        for j in range(G + 1):
            if cost[i][j] == INF:
                continue
            for dw, dg in ((1, 1), (2, 1), (3, 1), (1, 2), (1, 3)):
                if i + dw <= W and j + dg <= G:
                    c = cost[i][j] + abs(sum(lens[i:i + dw]) - sum(glen[j:j + dg])) + (dw + dg - 2) * 0.5
                    if c < cost[i + dw][j + dg]:
                        cost[i + dw][j + dg] = c; back[i + dw][j + dg] = (dw, dg)
    if cost[W][G] == INF:  # give up: spread words over the string by their own lengths
        total, acc, out = sum(lens), 0, []
        for L in lens:
            a0 = round(acc / total * len(ph)); acc += L
            out.append((a0, round(acc / total * len(ph))))
        return out
    out, i, j = [], W, G
    while i or j:
        dw, dg = back[i][j]
        a0, b0 = groups[j - dg][0], groups[j - 1][1]
        ws = lens[i - dw:i]
        acc, part = 0, []
        for L in ws:  # several words in one group: split it by their own lengths
            s0 = a0 + round(acc / sum(ws) * (b0 - a0)); acc += L
            part.append((s0, a0 + round(acc / sum(ws) * (b0 - a0))))
        out = part + out
        i, j = i - dw, j - dg
    return out


def synth(text, voice, k, sess, style_table):
    ph = k.tokenizer.phonemize(text, "en-us")
    tok = k.tokenizer.tokenize(ph)
    style = style_table[len(tok)].reshape(1, 256).astype(np.float32)
    audio, dur = sess.run(None, {"tokens": np.array([[0, *tok, 0]], dtype=np.int64),
                                 "style": style, "speed": np.ones(1, dtype=np.float32)})
    dur = dur.ravel().astype(int)
    assert len(dur) == len(tok) + 2 and dur.sum() * HOP == len(audio), "duration/audio mismatch"
    edges = np.concatenate([[0], np.cumsum(dur)]) * HOP / SR  # edges[i] = start of token i (0 = pad)
    words = text.split()
    spans = word_spans(words, ph, k)
    # phoneme char j is token j+1 (tokenize keeps one token per char for Kokoro's vocab)
    if len(tok) != len(ph):
        keep = [c for c in ph if c in k.tokenizer.vocab]
        assert len(keep) == len(tok), "tokenizer dropped characters; cannot map timings"
    timed = []
    for w, (a, b) in zip(words, spans):
        a, b = min(a, len(ph) - 1), max(min(b, len(ph)), a + 1)
        timed.append({"word": w, "start": float(edges[a + 1]), "end": float(edges[b + 1]),
                      "phonemes": ph[a:b]})
    return audio.astype(np.float32), timed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script"); ap.add_argument("wav")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--words", required=True); ap.add_argument("--transcript", required=True)
    a = ap.parse_args()

    k = Kokoro(str(MODELS / "kokoro-v1.0.onnx"), str(MODELS / "voices-v1.0.bin"))
    sess = ort.InferenceSession(str(MODELS / "kokoro-v1.0-dur.onnx"))
    style_table = k.get_voice_style(a.voice)

    pars = [p.strip() for p in Path(a.script).read_text().split("\n\n") if p.strip()]
    pieces, words, segs, lines, t = [np.zeros(int(LEAD * SR), np.float32)], [], [], [], LEAD
    for pi, par in enumerate(pars):
        seg_words = []
        sents = sentences(par.replace("\n", " "))
        for si, s in enumerate(sents):
            for c in chunks(s, k):
                audio, timed = synth(c, a.voice, k, sess, style_table)
                for w in timed:
                    w["start"] = round(w["start"] + t, 3); w["end"] = round(w["end"] + t, 3)
                seg_words += timed
                pieces.append(audio); t += len(audio) / SR
            gap = PARA_GAP if si == len(sents) - 1 else SENT_GAP
            pieces.append(np.zeros(int(gap * SR), np.float32)); t += int(gap * SR) / SR
        segs.append({"start": seg_words[0]["start"], "end": seg_words[-1]["end"], "text": par,
                     "words": [{k2: w[k2] for k2 in ("word", "start", "end")} for w in seg_words]})
        words += seg_words
        lines.append(f"[{seg_words[0]['start']:7.2f}] " + " ".join(
            f"{w['word']}/{w['phonemes']}/" for w in seg_words))
    pieces.append(np.zeros(int(TAIL * SR), np.float32))
    audio = np.concatenate(pieces)

    Path(a.wav).parent.mkdir(parents=True, exist_ok=True)
    Path(a.words).parent.mkdir(parents=True, exist_ok=True)
    sf.write(a.wav, audio, SR)
    out = {"text": "\n\n".join(pars), "duration": round(len(audio) / SR, 3),
           "words": [{k2: w[k2] for k2 in ("word", "start", "end")} for w in words], "segments": segs}
    Path(a.words).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    Path(a.transcript).write_text("\n\n".join(lines) + "\n")
    print(f"{a.wav}: {len(audio) / SR:.2f} s, {len(words)} words", file=sys.stderr)


if __name__ == "__main__":
    main()
