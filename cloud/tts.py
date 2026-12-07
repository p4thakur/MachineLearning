"""Cloud voice + word timings for "ML, Line by Line": engine/voice.py + engine/words.py in one step.

    .venv/bin/python cloud/tts.py script/part-NN-x.txt audio/part-NN-x.wav --voice af_heart \
        --words build/part-NN/words.json --transcript build/part-NN/transcript.txt

Audio: the same Kokoro v1.0 voice and layout as engine/voice.py (0.25 s lead, one Kokoro call per
paragraph, 0.45 s gap). It runs models/kokoro-v1.0-dur.onnx (made by cloud/make_dur_model.py), which
exposes Kokoro's per-phoneme durations, so kokoro-onnx's create_timed() returns phoneme timings.
With timings, kokoro-onnx also adds its short sentence/clause pauses after every mark, so the voice
runs about 3% longer than engine/voice.py. Word times are exact; no Whisper is needed (its models
can't be downloaded in the cloud).

words.json is [[word, start], ...] like engine/words.py, but the words are the script's own
("twelve", not Whisper's "12"), so W.at() phrases can be copied straight from the script.
transcript.txt shows each word as word[start]/phonemes/ for the pronunciation check.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

MODELS = Path(__file__).resolve().parent.parent / "models"
SR, LEAD, GAP = 24000, 0.25, 0.45


def align(words, groups, k, lang):
    """Map text words onto espeak's phoneme word-groups. Usually 1:1, but espeak merges some
    ("on the" -> "ɔnðə"). DP over (1:1, 2-3 words in one group, 1 word over 2-3 groups),
    cost = phoneme-length gap. Returns, per word, (first group, last group, share start, share end)."""
    lens = [max(1, len(k.tokenizer.phonemize(w, lang).replace(" ", ""))) for w in words]
    glen = [len(g) for g in groups]
    W, G, INF = len(words), len(groups), float("inf")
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
                        cost[i + dw][j + dg], back[i + dw][j + dg] = c, (dw, dg)
    if cost[W][G] == INF:
        raise SystemExit(f"cannot align words to phonemes: {' '.join(words)[:80]}")
    out, i, j = [], W, G
    while i or j:
        dw, dg = back[i][j]
        ws, acc = lens[i - dw:i], 0
        part = []
        for L in ws:
            part.append((j - dg, j - 1, acc / sum(ws), (acc + L) / sum(ws))); acc += L
        out = part + out
        i, j = i - dw, j - dg
    return out


def timed_words(text, timings, k, lang):
    """Turn kokoro-onnx phoneme timings into [{word, start, phonemes}] for the words of text."""
    groups, cur = [], []
    for t in timings:
        if t.phoneme == " ":
            if cur:
                groups.append(cur); cur = []
        else:
            cur.append(t)
    if cur:
        groups.append(cur)
    words = text.split()
    res = []
    for w, (g0, g1, f0, f1) in zip(words, align(words, ["".join(p.phoneme for p in g) for g in groups], k, lang)):
        ph = [p for g in groups[g0:g1 + 1] for p in g]
        a = ph[min(int(f0 * len(ph) + 0.5), len(ph) - 1)]
        b = ph[max(int(f1 * len(ph) + 0.5) - 1, 0)]
        res.append({"word": w, "start": a.start, "phonemes": "".join(
            p.phoneme for p in ph[int(f0 * len(ph) + 0.5):int(f1 * len(ph) + 0.5)])})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script"); ap.add_argument("wav")
    ap.add_argument("--voice", default="af_heart"); ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--gap", type=float, default=GAP)
    ap.add_argument("--words", required=True); ap.add_argument("--transcript", required=True)
    a = ap.parse_args()
    lang = "en-us" if a.voice[0] == "a" else "en-gb"

    k = Kokoro(str(MODELS / "kokoro-v1.0-dur.onnx"), str(MODELS / "voices-v1.0.bin"))
    assert k.has_timings, "models/kokoro-v1.0-dur.onnx has no duration output: run cloud/setup.sh"

    pars = [" ".join(p.split()) for p in Path(a.script).read_text().split("\n\n") if p.strip()]
    pieces, words, lines, t = [np.zeros(int(SR * LEAD), np.float32)], [], [], LEAD
    for i, par in enumerate(pars):
        audio, sr, timings = k.create_timed(par, a.voice, speed=a.speed, lang=lang)
        seg = timed_words(par, timings, k, lang)
        for w in seg:
            w["start"] += t
        words += seg
        lines.append(" ".join(f"{w['word']}[{w['start']:.2f}]/{w['phonemes']}/" for w in seg))
        gap = np.zeros(int(SR * a.gap), np.float32)
        pieces += [audio.astype(np.float32), gap]
        t += (len(audio) + len(gap)) / SR
        print(f"{i + 1}/{len(pars)}  {len(audio) / SR:5.1f}s  {par[:60]}", file=sys.stderr)
    audio = np.concatenate(pieces)

    for f in (a.wav, a.words, a.transcript):
        Path(f).parent.mkdir(parents=True, exist_ok=True)
    sf.write(a.wav, audio, SR)
    Path(a.words).write_text(json.dumps([[w["word"], round(w["start"], 2)] for w in words]))
    Path(a.transcript).write_text("\n".join(lines) + "\n")
    print(f"wrote {a.wav} {len(audio) / SR:.1f}s, {len(words)} words", file=sys.stderr)


if __name__ == "__main__":
    main()
