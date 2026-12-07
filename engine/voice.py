"""Voiceover with Kokoro (open-source TTS, runs offline on CPU).

  python voice.py script.txt out.wav [--voice am_michael] [--speed 1.0] [--gap 0.45]
  python voice.py --samples "some sentence" outdir/       one short clip per candidate voice

Model files: ~/.cache/kokoro/kokoro-v1.0.onnx + voices-v1.0.bin (thewh1teagle/kokoro-onnx releases, model-files-v1.0).
Each paragraph is spoken on its own (keeps the pace steady) and joined with `gap` seconds of silence.
"""
import argparse, pathlib
import numpy as np, soundfile as sf
from kokoro_onnx import Kokoro

M = pathlib.Path.home() / '.cache' / 'kokoro'
CANDIDATES = ['am_michael', 'am_adam', 'am_fenrir', 'am_puck', 'bm_george', 'bm_fable', 'af_heart', 'af_bella']

ap = argparse.ArgumentParser()
ap.add_argument('src'); ap.add_argument('out', nargs='?')
ap.add_argument('--voice', default='am_michael'); ap.add_argument('--speed', type=float, default=1.0)
ap.add_argument('--gap', type=float, default=0.45); ap.add_argument('--samples', action='store_true')
a = ap.parse_args()
k = Kokoro(str(M / 'kokoro-v1.0.onnx'), str(M / 'voices-v1.0.bin'))

if a.samples:
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for v in CANDIDATES:
        audio, sr = k.create(a.src, voice=v, speed=a.speed, lang='en-us' if v[0] == 'a' else 'en-gb')
        sf.write(out / f'{v}.wav', audio, sr); print('wrote', out / f'{v}.wav')
    raise SystemExit

paras = [p.strip() for p in pathlib.Path(a.src).read_text().split('\n\n') if p.strip()]
lang = 'en-us' if a.voice[0] == 'a' else 'en-gb'
chunks, sr = [], 24000
for i, p in enumerate(paras):
    audio, sr = k.create(p, voice=a.voice, speed=a.speed, lang=lang)
    chunks += [audio, np.zeros(int(sr * a.gap), dtype=audio.dtype)]
    print(f'{i + 1}/{len(paras)}  {len(audio) / sr:5.1f}s  {p[:60]}')
full = np.concatenate([np.zeros(int(sr * .25), dtype=chunks[0].dtype)] + chunks)
sf.write(a.out, full, sr)
print('wrote', a.out, f'{len(full) / sr:.1f}s')
