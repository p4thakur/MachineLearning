# Running "ML, Line by Line" in Claude Code cloud

Each cloud run starts in a fresh container with a fresh clone of this repo. It can't see your Mac, so
everything the pipeline needs has to come from GitHub or from `cloud/setup.sh`.

| Local (Mac)                                   | Cloud                                                        |
|-----------------------------------------------|--------------------------------------------------------------|
| project folder `~/Documents/Claude/MachineLearning` | repo checkout (cwd)                                     |
| `engine/voice.py` (Kokoro, PyTorch, HuggingFace weights) | `cloud/tts.py` (same Kokoro v1.0 model via ONNX, weights from GitHub releases) |
| `engine/words.py` + kinetic-multicam Whisper venv | not needed: `cloud/tts.py` writes exact word timings from Kokoro's own durations |
| Mac browser                                   | preinstalled Chromium, Playwright pinned by `cloud/setup.sh` |
| routine prompt with `/Users/...` paths        | `cloud/ROUTINE.md`                                           |

Why the voice and timing changed: the cloud network policy blocks huggingface.co and the Whisper model
hosts. GitHub and PyPI are reachable.

## One-time steps (on your Mac)

1. Push the project to GitHub. Nothing is there yet. `.venv/`, `reference/` and WAV files stay out
   (see `.gitignore`).
   ```
   cd ~/Documents/Claude/MachineLearning
   git fetch origin claude/zen-shannon-8ddljy
   git checkout origin/claude/zen-shannon-8ddljy -- cloud .gitignore   # merge your own ignores if you had a .gitignore
   git add -A && git commit -m "Add project + cloud pipeline"
   git push -u origin main
   ```
   If any rendered MP4 is over 100 MB, either track MP4s with Git LFS before committing
   (`git lfs track "build/**/*.mp4"`) or leave the MP4s out.
2. On GitHub, make `main` the default branch (Settings > Branches), then delete the
   `claude/zen-shannon-8ddljy` branch.
3. Change the scheduled routine's prompt (claude.ai/code > Routines > MachineLeanring) to:
   > Follow cloud/ROUTINE.md in this repository exactly.

   Keep the repository `p4thakur/MachineLearning`. The routine also has to be allowed to push to `main`.
4. Optional, for a faster start: put `bash cloud/setup.sh` in the cloud environment's setup script.

## Tested in the cloud container (2026-12-07)
- `cloud/setup.sh` runs. The model download is about 350 MB and takes a few seconds.
- `cloud/tts.py` with `af_heart` speaks about 28 s of audio in about 8 s on 4 CPUs. The WAV length equals the sum of
  Kokoro's durations exactly, and word boundaries are right even when espeak merges words ("on the").
- Python Playwright 1.63.0 launches the preinstalled Chromium.
- Not tested: `engine/render.py`, `build.py` and the stages, because they are not in the repo yet.
