# ML, Line by Line - how an episode is made

Style: modelled on another creator's reel "Build a Neural Network, 15 lines of NumPy" (`reference/`).
Look: dark 9:16, red series line, animated stage on top, the full NumPy program below with an outlined box on the running line.

## Folders
| Folder | What |
|---|---|
| `script/` | voiceover scripts (one per part), spoken by Kokoro |
| `code/` | the program shown on screen + `check_part_NN.py` asserting every spoken number |
| `audio/` | Kokoro voiceovers (`part-NN-*.wav`), `voice-samples/` (one clip per candidate voice) |
| `engine/` | renderer: `mlreel.html` (layout), `stages/*.js` (one visual per topic), `render.py`, `s3lib.py`, `words.py` |
| `build/part-NN/` | `build.py` (real run -> timings -> spec.json), renders, previews |
| `reference/` | the reference reel: transcript, frame grid, its verified code |
| `engine_src/` | the original LeetCode skill the engine was forked from |

## Steps for one episode
1. **Script** (Claude): write `script/part-NN-*.txt` + `code/part-NN-*.py` + `code/check_part_NN.py`. Run the check.
   Spell out names the voice may mangle: "d w" not "dw", "L R" not "lr", "np dot array".
2. **Voice** (Claude, Kokoro - free, open source, offline):
   `.venv/bin/python engine/voice.py script/part-NN-*.txt audio/part-NN-*.wav --voice af_heart`
   Model files in `~/.cache/kokoro/` (kokoro-v1.0.onnx + voices-v1.0.bin). Change voice with `--voice`, pace with `--speed`.
3. **Timings**:
   `~/.claude/skills/kinetic-multicam/.venv/bin/python engine/words.py audio/<file>.wav build/part-NN/words.json small`
4. **Spec**: `cd build/part-NN && ../../.venv/bin/python build.py words.json ../../audio/<file>.wav`
5. **Preview**: `cd engine && ../.venv/bin/python render.py ../build/part-NN/spec.json --preview 4,20,40,... ../build/part-NN/sheet.png`
6. **Render**: `../.venv/bin/python render.py ../build/part-NN/spec.json ../build/part-NN/<name>.mp4 ../audio/<file>.wav`

Python: `.venv` (Python 3.13: playwright, pillow, numpy). Whisper comes from the kinetic-multicam venv.
