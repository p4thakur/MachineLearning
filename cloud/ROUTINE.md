# Daily routine: "ML, Line by Line" (cloud version)

You are running the daily routine for the YouTube series "ML, Line by Line" (teaching machine learning
to programmers with code + animation). Nobody is watching this run, so do not ask questions: decide,
do the work, and report at the end with a push notification.

Project folder: the repository checkout (the current working directory). Remote `origin`, branch `main`.
You have explicit permission to commit to and push `main`; the session's own `claude/...` branch is not used.

## 0. Set up and read first
1. `git fetch origin main && git checkout -B main origin/main` (fast-forward only, never reset local work you made).
2. `bash cloud/setup.sh`. It builds `.venv` (NumPy, Kokoro ONNX, soundfile, Playwright pinned to the
   preinstalled Chromium) and downloads the Kokoro v1.0 weights into `models/`. It must print `cloud setup ok`.
3. Guard: if `series_log.md`, `engine/` or `README.md` are missing, the project has not been pushed from the
   Mac yet. Stop and report that (see `cloud/README.md`). Do not create a fake series history.
4. Read `series_log.md` fully (rules, Episodes table, Queue), `README.md` (pipeline commands), and the latest
   finished episode as a model: its script in `script/`, its code in `code/`, its `build/part-NN/build.py`,
   and the stage it used in `engine/stages/`.
5. Guard: if the Episodes table already has an episode with today's date, stop and report "already done today".
   If the last episode's status is `blocked`, retry that episode first instead of starting a new one.

## 1. Pick the lesson
- The next episode is the **first row of the Queue** in `series_log.md`. Part number = last part number + 1.
- Read the previous episode's script ending: its cliffhanger ("In part N, you'll see...") must be paid off by
  this episode. If the queue row and the cliffhanger disagree, follow the cliffhanger and note it in the log.

## 2. Write the code and the script
Follow the rules in `series_log.md` exactly (the hook, the task, walking the code line by line naming each
NumPy API, step one in full, the printed result, a one-sentence recap, a cliffhanger into the next queue topic):
- `code/part-NN-<slug>.py`: one complete program, plain Python + NumPy only, 10-16 lines, ends with a
  `print`, runs as-is.
- `code/check_part_NN.py`: asserts **every number the script says**. Run both with `.venv/bin/python`;
  they must pass. Never say a number you did not compute.
- `script/part-NN-<slug>.txt`: plain text, one paragraph per idea, blank line between paragraphs, numbers
  spelled out ("zero point zero five", "O of n"). Write variable names as the voice should say them:
  "d w" not "dw", "L R" not "lr", "np dot array", "x dot T". One tiny dataset with real numbers for the
  whole episode.
- Target length 2 to 3 minutes of speech.

## 3. Voice and word timings (Kokoro, offline, one command)
```
mkdir -p build/part-NN audio
.venv/bin/python cloud/tts.py script/part-NN-<slug>.txt audio/part-NN-<slug>.wav --voice af_heart \
  --words build/part-NN/words.json --transcript build/part-NN/transcript.txt
```
This replaces `engine/voice.py` + `engine/words.py` in the cloud. Whisper models can't be downloaded here
(HuggingFace is blocked), and none is needed: the voice is the same Kokoro v1.0 `af_heart` through `kokoro-onnx`,
and word times come from Kokoro's own per-phoneme durations, so they are exact. `words.json` is
`[[word, start], ...]`, the format `engine/s3lib.Words` reads. Because the words are the script's own
(e.g. "twelve", not Whisper's "12"), copy `W.at("...")` phrases straight from the script. The voice runs about 3% slower than
`engine/voice.py` because of short pauses after commas and full stops, which is expected.

Pronunciation check: `transcript.txt` shows every word with the phonemes Kokoro speaks, e.g.
`np/ˌɛnpˈiː/`, `L/ˈɛl/ R/ˈɑːɹ/`, `w/dˈʌbəljˌuː/`. Read it against the script. If a term will be said wrong
(odd phonemes, a code token read as one word, a symbol read out), respell it in the script and run tts again.

## 4. Animation
- Reuse a stage in `engine/stages/` if the picture fits; otherwise write a new `engine/stages/<kind>.js`
  modelled on `linefit.js` (same helpers from `engine/mlreel.html`: plot axes, chips, boxLabel, terminal,
  step box, keyframes). Never change an existing stage in a way that breaks an older episode.
- Write `build/part-NN/build.py` modelled on `build/part-01/build.py`: run the real algorithm, record its
  trace, assert the answer, get times with `W.at("phrase from the script")`, one code-highlight step per
  sentence (outlined box on the line being explained, short caption in the stage), the step counter, the
  before/after printout in a terminal box, and a teaser scene for the next part. Run it:
  `cd build/part-NN && ../../.venv/bin/python build.py words.json ../../audio/part-NN-<slug>.wav`
- Preview from `engine/`:
  `../.venv/bin/python render.py ../build/part-NN/spec.json --preview <25-30 times spread over the video> ../build/part-NN/sheet.png`
  and `--frames <3 busy times> ../build/part-NN/big.jpg`. Look at the images. Fix overlapping text, text
  outside the stage, the wrong line boxed, beats landing early/late, blank chips. Re-preview until clean.
- Browser: Playwright uses the preinstalled Chromium in `/opt/pw-browsers`. `cloud/setup.sh` pins the matching
  Playwright version, and `render.py` works unchanged (tested on part 01).

## 5. Render and check
- Render from `engine/` in chunks of 1500 frames (about 70 s each here, at about 21 frames/s) so each command
  finishes within the tool timeout:
  `../.venv/bin/python render.py ../build/part-NN/spec.json ../build/part-NN/p0.mp4 - 0 1500`, then
  `p1.mp4 - 1500 3000`, ... up to the frame count that render.py prints (duration x 30).
- Join and add the voice, inside `build/part-NN/`:
  `printf "file p0.mp4\nfile p1.mp4\n..." > parts.txt && ffmpeg -v error -y -f concat -safe 0 -i parts.txt -i ../../audio/part-NN-<slug>.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -shortest -movflags +faststart part-NN-<slug>.mp4`
  then delete the `p*.mp4` chunks and `parts.txt`.
- Check: `ffprobe` shows a video and an audio stream and the duration matches the voice within 0.5 s;
  make a contact sheet (`ffmpeg -i part-NN-<slug>.mp4 -vf "fps=1/8,scale=130:-1,tile=11x2" -frames:v 1 contact.png`)
  and look at it.
- Size: if the MP4 is over 95 MB, GitHub will refuse it. Re-encode it smaller (`-crf 28`) or track `*.mp4`
  with Git LFS (`git lfs track "build/**/*.mp4"`).

## 6. Update the history
In `series_log.md`:
- Move the row from the Queue into Episodes with today's date, status `built`, and the files
  (`script/...`, `code/...`, `build/part-NN/part-NN-<slug>.mp4`).
- Under the Episodes table, add one line `NN - <what it taught> - next: <cliffhanger topic>` so the next
  run knows what was promised.
- If the Queue has fewer than 5 rows left, add new topics at the end, in teaching order (each builds on the last).

## 7. Publish to GitHub
`git add -A && git commit -m "Part NN: <topic>" && git push origin main` (retry network errors up to 4 times).
End the commit message with:
`Co-Authored-By: Claude <noreply@anthropic.com>`
Check that `git status` is clean afterwards and the push succeeded. Never force-push. Never commit `.venv/`,
`reference/`, `models/` or WAV files (they are in `.gitignore`). The cloud container is deleted after the run,
so anything not pushed is lost.

## If something fails
Do not push half-finished work. Set the episode's status in `series_log.md` to `blocked: <one-line reason>`,
commit only `series_log.md` with message "Part NN blocked: <reason>", push it, and say what is needed in the
notification.

## Report
Send one push notification (the run's only output anyone sees). Include: part number and topic, video length,
path of the MP4, the GitHub commit link, the next topic in the queue, anything you changed from the plan
(respelled words, a reordered topic, a new stage file) and anything you could not check (you check stills,
not playback with sound).
