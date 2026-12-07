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

## One-time steps

Already done from the cloud: `cloud/`, `.gitignore` and `CLAUDE.md` are on `main`. `CLAUDE.md` makes a
session whose prompt is only the repo URL follow `cloud/ROUTINE.md`, so the routine's prompt can stay as it is.

Still needed, because these can't be done from the cloud:
1. On your Mac, push the project:
   ```
   cd ~/Documents/Claude/MachineLearning
   git pull --no-rebase --allow-unrelated-histories origin main   # brings in cloud/, CLAUDE.md, .gitignore
   git add -A && git commit -m "Add project"
   git push -u origin main
   ```
   If `.gitignore` conflicts, keep both sets of lines. If any MP4 is over 100 MB, track MP4s with LFS first
   (`git lfs track "build/**/*.mp4"`) or leave them out.
2. On GitHub, open Settings > General > Default branch, switch it to `main`, then delete the
   `claude/zen-shannon-8ddljy` branch. The cloud proxy blocks repository settings changes, so this has to
   be done by hand. Until then the routine still works, because that branch is identical to `main`.

## Tested in the cloud container (2026-12-07)
- `cloud/setup.sh` runs. The model download is about 350 MB and takes a few seconds.
- `cloud/tts.py` with `af_heart` speaks about 28 s of audio in about 8 s on 4 CPUs. The WAV length equals the sum of
  Kokoro's durations exactly, and word boundaries are right even when espeak merges words ("on the").
- Python Playwright 1.63.0 launches the preinstalled Chromium.
- Not tested: `engine/render.py`, `build.py` and the stages, because they are not in the repo yet.
