"""Word timings for a voiceover: python words.py voice.wav words.json [model]
Writes [[word, start_seconds], ...] (the format s3lib.Words reads) and prints the transcript with times.
Uses openai-whisper from the kinetic-multicam venv (run it with that python).
"""
import json, sys, whisper
src, dst = sys.argv[1], sys.argv[2]
m = whisper.load_model(sys.argv[3] if len(sys.argv) > 3 else 'small')
r = m.transcribe(src, language='en', word_timestamps=True, fp16=False)
words = [[w['word'].strip(), round(w['start'], 2)] for s in r['segments'] for w in s['words']]
json.dump(words, open(dst, 'w'))
for s in r['segments']:
    print(' '.join(f"{w['word'].strip()}[{w['start']:.2f}]" for w in s['words']))
