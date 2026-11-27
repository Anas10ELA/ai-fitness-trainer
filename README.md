# AI Fitness Trainer

> **Portfolio project, shown for reading, not offered for use.** A research prototype built to
> learn and to document what works and what does not; it is not a product, not a coach and not a
> medical device. Datasets, videos, labels and model weights are **not** in this repository (see
> *Data and licences* at the end); only code, documentation and the push-up correct-form norms.

## Portfolio highlights

- **Push-up review, live and from an uploaded video:** YOLOv8 person lock + RTMPose keypoints,
  reps counted by a model-free segmenter, each rep judged against correct-form norms built from a
  public dataset (depth, arm lockout, hip sag / pike), with a per-rep panel, spoken cues and a saved
  session report.
- **Honest evaluation:** leave-one-person-out on a CC BY dataset (3 of 3 bad-form clips flagged,
  3 of 4 good clips passed, 3 refused), 187 hand-annotated Penn Action clips for tracking accuracy,
  and 265 non-push-up clips plus 60 squat clips to measure false counts.
- **Found and fixed real failures:** the pose model silently ignored the person box (41 of 187
  clips tracked a bystander, now 13); arm movement and squats were counted as push-ups (108 -> 2
  and 122 -> 8 false reps); the app refuses to judge when tracking is physically impossible.
- **Engineering:** FastAPI upload service and WebSocket API, 450 automated tests, and an Arabic
  engineering log (`docs/upload_first_ar.md`) recording every decision, including the ones that failed.
- **What it does not do:** squat form is evaluated but disabled (it failed its criterion); other
  exercises keep unvalidated rule-based cues. Not a product, not a medical device.

Computer-vision coaching from a single camera, in two modes that share one pose pipeline
(YOLOv8 person detection → RTMPose COCO-17 keypoints → per-exercise phase classifier → rep logic):

| Mode | What it does | Entry point | Scope today |
|------|--------------|-------------|-------------|
| **Video review** (primary) | Upload a recorded set; get an annotated video, per-cycle timing and body measurements, and differences from a reference clip | `server.upload_api` (local web app) | Pull-ups, push-ups |
| **Live coaching** | Webcam or file: rep counting, timed holds, form messages, spoken cues | `main.py` (desktop) · `server.main_api` (WebSocket API) | 12 exercises with a checkpoint |

The project prefers **abstaining over guessing**: when a joint is not visible, tracking breaks, or a
reference does not fit, the report says so and gives the reason instead of producing a number.
Form is judged in one case only, where it has been measured against labelled data: **side-view push-ups**
(see [Form check](#form-check-push-ups-side-view)). Everywhere else form is reported as not assessed; see
[Limits](#limits-read-before-quoting-numbers).

---

## Quick start (Windows)

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip install -r requirements-upload.txt -r requirements-offline.txt
```

`setup.bat` / `setup.sh` do the first two steps but create `.venv` instead of `venv`; the commands
below assume `venv`. Model weights (`yolov8n.pt`, RTMPose) are loaded on first run.

### 1. Review an uploaded video

```powershell
.\venv\Scripts\python.exe -m uvicorn server.upload_api:app --host 127.0.0.1 --port 8765 --workers 1
```

Open `http://127.0.0.1:8765` (use the IP: `localhost` adds about 2 s to every request on Windows
because the server listens on IPv4 only), choose the exercise and an MP4/MOV (up to 128 MB,
2 minutes), optionally a reference clip, and press **Review video**. A 16-second clip took about 105 s end to end on the development
machine, about 24 s of that loading models. Single user, loopback only: this is not a public
upload service.

You get:

- an H.264 review video with the skeleton, movement phase and cycle count;
- per-cycle timing (ascent, top, descent) and tempo against the set median;
- per-cycle measurements. Pull-ups, in torso lengths: pull height, shoulder-to-hands distance at the
  top and at the hang, hip sway, elbow angle at the top for each arm and the difference between
  them. Push-ups, in degrees: elbow range, body line (shoulder-hip-ankle) at its straightest and
  most bent, knee angle;
- with a reference: signed joint-angle differences per phase after phase-wise DTW alignment, and,
  when the reference has three or more cycles, each difference scaled by the reference's own spread
  and shown as *within / outside / far outside* in the table and on the skeleton (green / amber / red);
- a JSON report with every number, its abstention reasons, and SHA-256 provenance of the model,
  inputs and outputs.

### 2. Register a reference clip

References live in `results/reference_library/` and are registered by the local operator only;
there is no upload or approval endpoint.

```powershell
# Diagnostic (unreviewed) reference from cycles of a finished review:
.\venv\Scripts\python.exe -m scripts.register_diagnostic_reference --review <32-hex id> --rep 2,3,4,5 `
    --id my_back_left --title "My clean set" --variant bodyweight_bar_pullup `
    --view back --side left --facing away
```

- `--rep`: one cycle, or three to eight to also measure the spread between cycles.
- `--view`: `side`, `side_oblique`, `back` or `front` (back/front for pull-ups only; use
  `--facing away` or `--facing camera` with them). The view is **declared by you**, not verified,
  and an upload is only compared with a reference declared the same way.
- A diagnostic reference is labelled *Unreviewed* everywhere: a difference from it is not an error
  and a match is not correct form. Coach-approved references use
  `scripts/register_review_reference.py` and need labels marked `coach_approved`.

### 3. Add external clips for evaluation (YouTube CC BY or own recordings)

New good/bad clips make the form checks testable on people outside the Mendeley set. `scripts/youtube_cc.py`:

```powershell
.\venv\Scripts\python.exe -m scripts.youtube_cc add --exercise squat --view side https://youtu.be/VIDEO_ID
$env:YOUTUBE_API_KEY = '...'     # a YouTube Data API key; read from the environment, never stored
.\venv\Scripts\python.exe -m scripts.youtube_cc verify
.\venv\Scripts\python.exe -m scripts.youtube_cc import --id VIDEO_ID --file clip.mp4 --start 12 --end 40
.\venv\Scripts\python.exe -m scripts.youtube_cc review --clip yt_VIDEO_ID_00120_00400 --label good --reviewer "Name"
.\venv\Scripts\python.exe -m scripts.youtube_cc status
```

- **Licence:** only videos that YouTube's own Data API reports as Creative Commons (CC BY) can be imported;
  the standard YouTube licence is refused. The check and its time are stored with each clip, plus an
  attribution line. Own recordings use `own --consent` instead.
- **No downloading from YouTube.** CC BY covers copyright, but YouTube's Terms of Service restrict
  third-party downloaders, so you supply the media file and the tool records its SHA-256.
- **Nothing counts until reviewed.** Imports start as `pending` with a `review_sheet.jpg` (start, middle and
  end frame of every detected rep). Only a named `review` (good / bad, optionally excluding reps) lets a clip
  into norms or evaluation; `rejected` keeps it out.
- **One channel = one person** in the leave-one-person-out split, so a creator never tests against themself.
- Squat clips also get Halpe-26 foot keypoints, so the relative heel-rise idea can be tested on new people.

### 4. Live coaching

```powershell
.\venv\Scripts\python.exe main.py                       # webcam, menu to pick the exercise
.\venv\Scripts\python.exe main.py --exercise pushup
.\venv\Scripts\python.exe main.py --source clip.mp4 --save out.mp4
.\venv\Scripts\python.exe main.py --no-voice
```

Keys in the workout view: `Esc` quit · `M` menu · `R` reset the count.

Pull-ups are counted live with the upload method (`live_pullup.py`: four-phase model + set
detector on a sliding 12 s buffer): your 5-rep test clip counts 5, where the old live counter said 9.

Push-ups show a **live report** panel (left): reps, good form, issues, and the last six reps with
their verdict. On `Esc`, `R` or `M` the session is saved to `results/live_sessions/<time>_<exercise>/`
as `report.json` and `report.html` (verdicts and numbers only: no video, images or keypoints); the
path is printed in the terminal. The WebSocket `/session/end` returns the same summary as `form_report`.

Spoken cues (Windows Speech): the rep number, form corrections and hold time. One voice at a time;
a correction waits for the rest window after a rep and replaces that rep's number; a cue that can
no longer be said on time is dropped; only a rep-blocking issue may interrupt.

**Push-ups live use the same validated form check as uploads** (live_form.py, desktop app and
WebSocket API). Film side-on. Each rep is judged after it ends (about 0.2-0.5 s later): its frames
are RTS-smoothed and checked against the installed norms exactly like an uploaded rep; the HUD and
voice give one short cue (Go lower: chest closer to the floor, Hips sagging: brace your core, ...)
or Good form (rep N), and the elbow / hip are drawn green or red. A front or diagonal view gets
Form not assessed: turn side-on to the camera. Push-ups are also **counted** by the upload
segmenter on a sliding 8 s buffer, because the live DLEngine counter found only 29 of 80 reps on
the 10 labelled side-view clips (0 on five of them). In the API, rep_blocked / is_form_good now
mean "the last completed rep had a form issue"; the rep is still counted. Other exercises keep the
old rule-based messages, which are not validated.

WebSocket API for a client app:

```powershell
.\venv\Scripts\python.exe -m uvicorn server.main_api:app --host 0.0.0.0 --port 8000
```

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Server health + active backends |
| `/session/start` | POST | Create a session |
| `/session/end/{id}` | POST | End a session, get its summary |
| `/stream/{session_id}` | WebSocket | Frames in (`{"frame_b64": "<JPEG>", "exercise": "squat"}`), results out |
| `/voice/instructions/{exercise}` | GET | Setup instructions (+ optional audio URL) |
| `/exercises` · `/metrics` · `/backends` · `/config` · `/docs` | GET | Registry, queue telemetry, backends, configuration, Swagger |

Each session's frames are processed one at a time and in order; a client that sends faster than the
server can process gets a backpressure error instead of unbounded queueing.

---

## How it works

```
                 ┌──────────── shared ────────────┐
video / camera → YOLOv8 person box → RTMPose COCO-17 → keypoint gate ─┬→ live: DLEngine phase MLP → anchor FSM → reps / holds
                                                        (raw kept)    │         FeedbackEngine → HUD + voice scheduler
                                                                      │         push-ups: LiveFormCoach → upload segmenter + form check per rep
                                                                      │
                                                                      └→ upload: 4-phase pull-up classifier → set detector → cycles
                                                                                 RTS smoothing → measurements
                                                                                 reference library → phase-wise DTW → spread → video overlay
```

**Keypoint filtering: what is and is not smoothed**

- *Live path and classifier input* (`KalmanKeypoints` in `utils.py`): has the structure of a Kalman
  filter, but as tuned it does **not** smooth. Accepted measurements pass through unchanged; it
  rejects spike outliers and zeroes a joint missing for more than one frame (measured 2026-11-10:
  89.5% of real samples bit-identical to the raw input). It is left as is on purpose: the
  classifiers were trained on this output, and smoothing their input turned a verified 5-rep clip
  into 6 counted cycles. Two tests record the unmet smoothing specification as expected failures.
- *Upload measurement, reference comparison and drawing* (`offline_analysis/smoothing.py`): a
  two-pass Rauch-Tung-Striebel smoother over the raw keypoints. No lag, never fills a missing
  joint, never crosses a tracking gap. On the development clip it cut frame-to-frame wrist jitter
  from 9.1 to 6.5 px while changing each cycle's elbow range by less than 1.7°.

**Push-up phases without a model** (`offline_analysis/pushup_phases.py`): the project has under 900
reviewed push-up frames, too few to train a classifier and still hold some out. A recorded clip can
be read in both directions, so a repetition is found as a valley of the smoothed elbow angle between
two tops, with thresholds set as fractions of that repetition's own amplitude. A cycle cut by the
clip edge is not counted; one or two dropped pose frames are bridged, longer gaps are not; and a
posture gate drops elbow cycles made while the body changes posture (kneeling, getting up); a
hands-planted gate drops cycles where the wrists are not below the shoulders and the hips, move more
than the shoulders, where the knees bend by more than 40 deg, or, in a side view, where the thigh is
more than 30 deg from horizontal (arm movement while standing, pull-ups, squats, and bending the arms
on all fours with the hips folded up; a knee push-up with the thigh in line still counts). On 265 non-push-up Penn Action clips false reps fell from 108 to 2 and on the 60 Mendeley squat
clips from 122 to 8 of 157 cycles; real push-ups 393 -> 370 (Penn -6%, Mendeley 196 -> 190, labelled 30/30;
`scripts/evaluate_pushup_gate.py`); a leg
reading that is anatomically impossible (body line < 45°, knee < 20°: a mis-placed ankle) counts as
not visible rather than as a posture change. The
reviewed clips are used to evaluate it: 30 of 33 labelled cycles found, none invented, median
boundary error 0.07 s (`results/pushup_phases_v1/evaluation.json`; a development check, see Limits).

### Form check (push-ups, side view)

Each push-up rep is checked against the range of the same measurement over **54 correct-form reps from 4
people** in a public dataset ([Mendeley kgbb3yn47p v3](https://doi.org/10.17632/kgbb3yn47p.3), CC BY 4.0),
extracted under the exact upload conditions (`offline_analysis/form_norms.py`):

| Check | Measurement | Flagged when |
|-------|-------------|--------------|
| Depth | lowest elbow angle in the rep | elbow stays too open: *not deep enough* |
| Lockout | highest elbow angle | elbow never straightens: *arms not fully extended* |
| Hip sag | hip's signed distance from the shoulder-ankle line | hip too far below: *hips sagging* |
| Hip pike | the same signed distance | hip too far above: *hips piked* |

A check fails when the value is more than 2 robust standard deviations past the correct-form median in its
error direction. The signed hip offset tells a sag from a pike, which the unsigned body-line angle cannot.
The review shows the verdict per rep with the reason in words, and colours the elbow and hip green or red on
the video.

**How well it separates the dataset's labels** (leave-one-person-out; rule fixed before the bad clips were
measured; on poses re-extracted after the pose-model fix of
2026-11-13; as in the app, clips with unstable tracking are refused, see Limits):

| | Bad-form clips | Good-form clips |
|---|---|---|
| Flagged | 3 of 3 | 1 of 4 |
| Passed | 0 | 3 of 4 |
| No decision | 2 (003 tracking; 009 no rep left after the squat rule) | 1 (024 tracking) |

(`pushup_side_v6_evaluation.json`.) Balanced accuracy 0.875 (the project's earlier logistic-regression pilot: 0.67 on 4 clips). Earlier builds on
poses that could follow a bystander (v1/v2) reported 5/5 and later 3/3 bad flagged; those numbers are superseded.
The one good clip flagged (005) shows hips above the line on every rep: a real measurement, accepted by the
dataset's annotator. Two held-out bad clips (checked before the pose fix) uploaded through the app were checked frame by frame: *arms not
fully extended* (11 of 11 reps) and *hips sagging* (5 of 7 reps) were both visibly correct.

**Squats were tested the same way and failed, so they get no verdict.** Checks fixed in advance (side:
depth, standing up, forward lean; front: knees caving in), same protocol and dataset:

| View | Bad-form clips flagged | Good-form clips passed | Balanced accuracy |
|------|---|---|---|
| Side | 2 of 5 | 3 of 4 | 0.575 |
| Front | 0 of 5 | 4 of 5 | 0.40 |
| Diagonal | 2 of 5 | 2 of 5 | 0.40 |

The dataset's bad squats are mostly **heels lifting** (COCO-17 has no heel or toe points) and **hands on the
knees with the trunk collapsing**, not the errors that were checked. A heel-lift check was then tested with a
pose model that has foot points (RTMPose-s Halpe-26, `scripts/extract_feet.py`), criterion fixed beforehand
(≥ 4/5 bad flagged and ≥ 3/4 good passed): heel only 1/5 and 3/4 (0.475); with the three side checks 3/5 and
2/4 (0.55). Failed. The absolute heel-toe angle carries a per-camera offset of −5° to +9°. Measured after
the fact, the rise relative to each clip's own resting angle separated the groups (bad 11–47°, good 8–10°),
but that was found on the same 9 clips with a 1° margin, so it is a hypothesis for new data, not a result. Squat
upload was then removed from the app (2026-11-22): its counting (from hip height) was never evaluated
against labels and its form check failed, so the app offers pull-ups and push-ups only. The squat code stays in
`offline_analysis/squat_form.py`, disabled, with the rejected evaluations in `results/form_norms/`.

**It only works side-on.** From a diagonal camera the same checks scored a balanced accuracy of **0.375, worse
than chance**, so the app measures the view (shoulder width ÷ torso length, calibrated on the dataset's view
labels) and refuses to judge anything that is not side-on. Pull-ups get no form verdict: there is no labelled
pull-up data yet.

**Reference comparison** (`offline_analysis/`): poses are torso-normalised and resampled on the media
clock (`normalization.py`); each cycle is split into departure / turn / return and each phase is
aligned to the reference phase with banded, confidence-weighted DTW (`matching.py`). With several
reference cycles the medoid cycle becomes the template and the RMS distance of the other cycles
from it becomes the per-phase, per-joint spread (`reference_band.py`); a user difference is reported
as a multiple of that spread. Reference and upload must share exercise, variant, declared view,
arm and smoothing method, otherwise the comparison is refused.

---

## Project layout

```
main.py                     Desktop live app (OpenCV window, voice cues)
live_form.py                Live push-ups: counting with the upload segmenter, per-rep form verdicts
dl_engine.py                Live phase classifier + anchor-hysteresis rep counter (_RepCounterFSM)
feedback.py  angles.py      Rule-based form messages and joint geometry (15 exercises)
voice_scheduler.py          When to say what: cue priorities, expiry, rest windows, speaker
voice_coach.py voice_cues.py  Setup instructions and TTS
detector.py  pose.py  tracker.py  trt_*.py   Detection, pose, tracking, ONNX/TensorRT backends
utils.py                    Keypoint gate (see note above), FPS counters, drawing
counter.py                  Earlier counter design; no longer imported

offline_analysis/
  normalization.py  features.py  segmentation.py   Stage 1: normalise, resample, angles, cycles
  matching.py                Phase-wise DTW with visibility and context gates
  reference_library.py  reference_band.py  upload_reference.py   References, spread, upload comparison
  smoothing.py               Two-pass RTS smoother
  rep_assessment.py          Per-cycle descriptive measurements
  phase_model.py  pullup_session.py   Pull-up phase classifier and set detector
  pushup_phases.py           Push-up phases from the elbow curve, clip-edge and posture gates
  form_norms.py              Form checks against correct-form norms; view gate; which exercises are enabled
  squat_form.py              Squat phases from hip height; squat checks (evaluated, not enabled)
  external_clips.py          External clips: licence gate, review gate, channel grouping

server/
  upload_api.py  review_store.py  web/   Video review app (FastAPI + static UI)
  main_api.py  inference_queue.py  session_manager.py  frame_processor.py   Live WebSocket API

scripts/                    Review worker, renderers, reference registration, data and training tools
checkpoints_v3/             Live per-exercise checkpoints (dl_model_<exercise>.pt)
results/                    Reviews, reference library, experiment outputs (local, not for sharing)
tests/                      pytest suite (tests/prevwork/: archived, not collected)
docs/                       Design notes and dated engineering log (Arabic)
deployment/                 Dockerfile, docker-compose, nginx for the live API
tools/  benchmarks/         ONNX/TensorRT export and benchmark scripts
```

---

## Tests

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

453 passed, 2 expected failures (the unmet Kalman smoothing specification) on 2026-11-13. An earlier
372-test revision ran green 16 times in a row. One unidentified intermittent failure was seen once before that. The JavaScript
tests (`tests/upload_selection.test.cjs`) need Node and were not run in this revision.

---

## Limits (read before quoting numbers)

- **No accuracy figures yet.** There is no labelled evaluation set. One clip has a human-confirmed
  count (5 pull-ups, counted correctly). Per-exercise live checkpoints report frame-level test
  accuracy between 0.62 (squat) and 0.98 (plank) in `checkpoints_v3/training_summary_v4.json`;
  frame accuracy is not rep-count accuracy and those splits have not been re-audited.
- **The form check is evidence from 10 clips of about 9 people in one dataset.** An interval on 3/3 and 3/4 is
  wide; labels are per clip (the dataset does not say which error a bad clip has), so per-rep accuracy is
  unmeasured. Not validated on other cameras, people or set-ups. Not a coach and not a medical assessment.
- **Known counting errors in push-ups, left in place.** A one-frame pose glitch can create a 0.3-second false
  rep, and one clip produced a 10-second cycle; a duration floor and a glitch gate that removed them also removed real reps, so both were reverted. The pull-up phase model was trained and checked on
  little data. The push-up segmenter's 30/33 figure comes from 11 short clips labelled by visual
  review (not by a coach), with thresholds chosen while looking at that same set; the three misses
  are cycles at a clip edge that the reviewer counted and the edge rule does not. On two further
  real clips one false cycle (the athlete getting up) appeared before the posture gate was added and
  none after; their true counts were only spot-checked. Push-ups need a side view; standard and
  knee-supported push-ups are not told apart; no push-up reference has been registered.
- **The only registered reference is the developer's own clip** (diagnostic). The comparison has been
  exercised end to end only against the clip it came from, so it shows the chain works, not that the
  comparison is accurate.
- **2D only.** Angles are image-plane angles; the camera view is declared, not estimated. The bar
  and the chin are not detected: the wrists stand in for the bar.
- **Spread floors (3°, 0.03 torso) and the 1× / 2× labels are engineering choices**, not calibrated
  tolerances. A reference recorded while tired gives a wide spread and lenient labels.
- **Pose-model fix (2026-11-13, POSEFIX-3).** Until then mmpose 1.3.2 discarded the person box we passed
  and ran its own detector, so with someone else in view the pose could belong to the wrong person
  (Penn Action push-ups: 41 of 187 clips followed a bystander). Uploads now lock the person once, then
  give the pose model a tight detector box each frame, without the extra POSEFIX-1 padding (the model
  pads 1.25x itself). On Penn Action (hand-annotated joints, scripts/evaluate_penn_tracking.py):
  wrong person 41 -> 13 clips, median elbow-angle error 9.8 -> 8.5 deg; on the 129 clips every variant
  tracked correctly, 8.4 -> 7.7 deg. A static box or per-frame re-detection from the largest person
  were each worse (14.1 deg / 22 wrong-person clips). Live mode now picks the largest person seen over
  its first 8 detections (about 0.8 s at 30 fps with YOLO every 3rd frame) instead of the first frame,
  and searches the same way after losing the target (`tracker.py`, ACQUIRE-1). On Penn Action that
  picks the athlete in 181 of 203 clips (first frame: 177). Most remaining misses are athletes lying on
  the floor that YOLO does not detect at all; a push-up "torso horizontal" rule gave no gain.
  YOLOv8n finds the athlete on the floor in 67.5% of Penn frames; mmpose's RTMDet-m in 96.3%. In the
  full upload pipeline the gain was small (wrong person 13 -> 9 of 187, same elbow accuracy, 2x
  detection time), so YOLOv8n stays; RTMDet-m is available as `KeypointExtractor(detector='rtmdet')`.
- **Tracking check (push-ups)** (offline_analysis/tracking_quality.py): when more than 1% of frame
  steps show physically impossible motion (elbow angle > 900°/s, or the body centre > 7.5 torso
  lengths/s), the upload marks the count *unreliable* and does not judge form; live, a rep with such
  a jump gets Form not assessed: tracking unstable. On Penn Action push-ups (fixed poses, clips long
  enough for the upload rule) it refused 14 of 49 badly tracked clips and 1 of 72 well-tracked ones;
  per rep (live rule, side views) 27 of 67 and 5 of 83. So it rarely refuses good tracking but misses
  most bad tracking, which is often smooth (a steady wrong arm). On the 30 Mendeley push-up clips it
  refuses 4 (side 003 and 024, front 017, diagonal 019). A refusal rule, not a calibrated accuracy.
- **Counts on the Mendeley side clips still differ from what is visible** in some clips (003: 9 counted,
  ~15 visible, now refused for tracking; 024: 3 counted, ~9-10 visible because the elbow is hidden at
  the bottom of each rep; 002: 12 counted, ~20 visible with a second person moving behind). Visual
  counts are the assistant's, not reviewed labels.
- **Live exercises**: 15 are defined, 12 have a checkpoint (no checkpoint for high knees, mountain
  climber, burpee). The live path has no real smoothing (see above).
- **Voice cues** are unit-tested as logic; timing has not been tuned with a person exercising.
  Spoken cues are wired into the desktop app only, not the WebSocket API.
- Not a medical device: nothing here assesses injury risk.

---

## Engineering log

Dated notes with the measurements behind every statement above:
[docs/upload_first_ar.md](docs/upload_first_ar.md) (Arabic). Design background:
[post-workout design](docs/post_workout_design_ar.md), [stage 1](docs/offline_stage1_ar.md),
[stage 2](docs/offline_stage2_ar.md), [pull-up phase model](docs/pullup_phase_model_ar.md),
[data collection](docs/data_collection_ar.md).

---

## Carried over from earlier revisions (not re-verified on 2026-11-10)

### TensorRT / ONNX acceleration

```bash
python tools/export_yolo_onnx.py --model yolov8n.pt --output models/yolo.onnx --trt
python tools/export_rtmpose_onnx.py --output models/rtmpose.onnx --trt
python tools/benchmark_inference.py --output results/inference.json
DETECTOR_BACKEND=auto POSE_BACKEND=auto uvicorn server.main_api:app   # TRT → ONNX → PyTorch
```

### Training the live checkpoints

```bash
python scripts/extract_keypoints.py --video-dir data/raw/ --output data/processed/
python scripts/train_dl_v4.py --exercise squat      # or no argument for every exercise
# → checkpoints_v3/dl_model_<exercise>.pt
```

New media is staged in `data/external/fitness_batch` and is not merged into training automatically;
see the [collection guide](docs/data_collection_ar.md).

### Benchmarks

```bash
python benchmarks/bench_rep_accuracy.py --output results/accuracy.json
python benchmarks/bench_memory.py        --output results/memory.json
python benchmarks/bench_fps.py           --output results/fps.json
python benchmarks/bench_multi_session.py --ramp --max-sessions 8 --output results/multi_session.json   # server running
python benchmarks/report_generator.py    # → results/BENCHMARK_REPORT.md
```

### Configuration

Environment variables, documented in `.env.example`:

| Variable | Default | Description |
|----------|---------|-------------|
| `DETECTOR_BACKEND` / `POSE_BACKEND` | `auto` | `trt` / `onnx` / `pytorch` (`mmpose`) / `auto` |
| `DETECTION_INTERVAL` | `3` | Run YOLO every N frames |
| `QUEUE_MAX_PER_SESSION` | `4` | Frames waiting per session before backpressure |
| `QUEUE_INFERENCE_THREADS` | `4` | Inference threads (sessions in parallel) |
| `SESSION_TIMEOUT_SECS` | `300` | Session inactivity timeout |
| `VOICE_ENABLED` | `true` | Spoken instructions and live cues |
| `VOICE_PROVIDER` | `auto` | `auto`, `openai`, `windows_sapi`, `none` (setup instructions) |
| `VOICE_LANGUAGE` | `en-US` | Voice language |

### Docker (live API)

```bash
docker-compose -f deployment/docker-compose.yml up -d
```

---

## Data and licences

- **Code:** GNU AGPL-3.0 (it uses Ultralytics YOLOv8, AGPL-3.0). See `LICENSE`.
- **Not included:** videos, pose files, labels, review outputs (`data/`, `results/`) and model
  weights (`*.pt`, `checkpoints_v3/`, `yolov8n.pt`, RTMPose). YOLOv8n and RTMPose download on first
  run; the live phase checkpoints are not published.
- **Included data:** `results/form_norms/pushup_side_v6*.json`, aggregate statistics computed from
  Mendeley Data kgbb3yn47p v3 (https://doi.org/10.17632/kgbb3yn47p.3, CC BY 4.0).
- **Used for evaluation only, never redistributed:** Penn Action (Zhang, Zhu, Derpanis, ICCV 2013;
  no licence stated, citation requested) and two Zenodo records (CC BY 4.0, cited in the engineering log).

