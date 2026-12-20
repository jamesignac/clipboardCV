# Highlight Clipboard — GPU PC handoff

**Stopped 19 December 2026 · Source checkpoint `5c4d2df` · Backend prototype**

The goal is to turn one basketball clip into a synchronized, editable overhead X-and-O replay. The requested scope covers phases 1 and 2 plus five action tags from phase 3 — screens, cuts, passes, drives and handoffs. See [research.md](research.md) for the original design and research.

**Resume on the PC by getting one sample clip through the API.** The last full-clip attempt stopped while loading a corrupted court model. I restored the file and verified its SHA-256, then stopped before retrying. The frontend, automated tests and GPU support are still outstanding. No jobs were left running on the Mac.

## Moving the project

Git contains the Python source, dependency list, research and SkillCorner license. [The ignore rules](.gitignore) exclude the data and ONNX weights. Copy this handoff alongside the source if it hasn't been committed yet.

| Bring to the PC | Why |
|---|---|
| **`models/adapted.onnx`** | The locally fine-tuned detector. This is the most important file to copy. Without it, inference uses the original detector. |
| `models/players.onnx`, `models/court.onnx` | Original detector and court model. The fetch script can restore both and verify their checksums. |
| `data/test.mp4`, `data/114086.*`, `data/114099.*`, `data/114169.*`, `data/cut-labels.zip` | Sample footage, tracking, event labels and cut annotations. All can be fetched again. |
| `data/train.json`, `data/images/`, `data/classifier.npz`, `data/train.log`, `data/test.log` | Training inputs, fitted classifier weights and logs from the Mac. Only the first two are needed to repeat the fit. |

Skip the Mac virtual environments, caches and `data/court-corrupt.bak`. The files named `cuts.zip`, `annotations.zip` and `sequences.zip` were exploratory CSV downloads. The actual 462-sequence archive is **`cut-labels.zip`**.

## First run on the PC

These PowerShell commands assume Windows with Python 3.11. Run them from the project root. They are a proposed restart procedure and have not been tested on Windows.

```powershell
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --only-binary=:all: -r requirements.txt
& $python -m tools.fetch models sample
& $python -m uvicorn backend.main:app --host 127.0.0.1 --port 8012
```

**This starts the CPU version.** The earlier Mac load came from overlapping local training and an unnecessary OpenCV source build. The build was canceled. The wheel-only install above avoids compiling dependencies. The backend uses one job worker and limits CPU threads. Starting the server alone does not process footage.

Open [the API docs](http://127.0.0.1:8012/docs). The root page has no UI yet. Use a short clip for the first check.

1. Submit `data/test.mp4` as the `clip` field of `POST /api/clips`. Copy the returned `id`.
2. Poll `GET /api/clips/{id}` until `ready` or `error`. Check the server traceback on error. Use `DELETE /api/clips/{id}` to cancel or remove the job.
3. Retrieve `GET /api/clips/{id}/film.mp4` and `GET /api/clips/{id}/tracks.json`. Inspect several timestamps for stable IDs, distinct teams, believable court positions and gaps when the ball is hidden. A successful HTTP response alone does not validate tracking.
4. Check `POST /api/review` with the returned `frames`. Optional fields include `offense` (0 or 1), `basket` (left or right), frame index `at` and matching `image` and `court` point arrays for recalibration. Use at least four well-spaced pairs. Review returns a revised document. Saving edits is unfinished.

**GPU work still required.** [requirements.txt](requirements.txt) installs CPU ONNX Runtime and [backend/detector.py](backend/detector.py) explicitly selects `CPUExecutionProvider`. For an NVIDIA PC, choose a compatible GPU runtime and CUDA/cuDNN combination for that machine, then update `session()` to prefer `CUDAExecutionProvider` with explicit CPU fallback. Verify the active providers for both models and compare runtime and outputs on the same clip. The SciPy classifier optimization remains CPU-based.

## What was built and tested

| Component | Current state |
|---|---|
| [Detector](backend/detector.py) and [fine-tuning](tools/finetune.py) | Ran the original RF-DETR model on individual sample frames. Refit three classification outputs for ball, player and official using frozen query features. The downloaded ONNX graph expects 640 × 640 despite the model name mentioning 560. |
| [Court mapping](backend/court.py) | Probed a 33-landmark model on individual frames. Wrote homography estimation, optical flow for pans and zoom, and manual re-anchoring. Check the point order on both baskets and measure drift before trusting positions. |
| [Video and tracking](backend/vision.py) | Successfully transcoded the sample. Code limits uploads to the first 60 seconds, produces a silent 24 fps MP4 and samples at 8 fps. Tracking uses motion, jersey colors and Hungarian assignment. Short gaps can be interpolated. Handler estimates use image-space ball proximity. Full sequence behavior is unverified. |
| [Actions](backend/actions.py) | Rules suggest all five actions using changes of control, spacing, movement toward the rim and defender proximity. The pass/handoff split defaults to 5 ft. No end-to-end action accuracy has been established. |
| [API](backend/main.py) and [pipeline](backend/pipeline.py) | Upload, status, cancellation, file retrieval and review routes written. Jobs live in memory and outputs go under `data/jobs/`. The API has not been smoke-tested. |
| Frontend and tests | `web/` contains only the SkillCorner license. No upload UI, animation, edit controls, export UI or automated tests yet. |

### Detector experiment

Used 160 [basketball COCO frames](https://huggingface.co/datasets/koppolusameer/basketball-coco-player-detection) for fitting and held out 32 Golden State frames. Each cell below shows matched queries divided by positive queries at the script's thresholds. Ground truth totals are in the last row.

| Run | Ball | Player | Official |
|---|---:|---:|---:|
| Original | 18 / 55 | 204 / 316 | 72 / 93 |
| Adapted | 15 / 24 | 214 / 346 | 72 / 88 |
| Labeled objects | 32 | 318 | 88 |

The adapted head found more players but missed more balls. These are small-sample query counts before final filtering. Compare both models on the same video before choosing a default. Running `python -m tools.finetune` again overwrites `models/adapted.onnx`. Fetch the images first with `python -m tools.fetch images` if needed.

## Action labels and next steps

- [SkillCorner ACB data](https://github.com/SkillCorner/opendata-basketball) supplies tracking and model-derived events. The three downloaded games contain 1,439 passes, 459 picks, 314 off-ball screens, 199 drives and 113 handoffs. Keep the [license](web/SkillCorner-LICENSE.txt) and attribution with the demo.
- [PLOS supporting file S1](https://doi.org/10.1371/journal.pone.0281467.s031) supplies player-level annotations across 462 NBA sequences focused on cuts during a teammate's drive. These labels use a different time base from SkillCorner. Broader cut recognition still needs validation.
- [tools/actions.py](tools/actions.py) was written but never run. On the PC, run `python -m tools.fetch actions` followed by `python -m tools.actions`. Check frame indexing and missing player IDs. Expected outputs are `data/labels.jsonl` and `models/exchange.json`. It fits only the pass/handoff distance threshold on games 114086 and 114099, then tests on 114169 with known exchanges. Its F1 cannot measure detection of all five actions from video.

**Next UI task:** build the synchronized replay in `web/`. The planned lightweight demo uses SkillCorner game 114086, frames 4419–4825 at 25 Hz. It includes passes, off-ball screens and a handoff. Credit SkillCorner and label it as supplied tracking. For uploaded video, drive playback from `frame.t` in seconds. Draw `player.xy` in feet on a 94 × 50 court with the origin at the far left. Image boxes and ball coordinates are normalized. Fade estimated tracks, leave missing positions blank and ring the handler.

Then add team and handler correction, identity swaps, calibration clicks, editable action timestamps and export. Cover those workflows with tests, including camera cuts and clips with no visible court. The first milestone is one real upload that a coach can play, scrub, correct and export.
