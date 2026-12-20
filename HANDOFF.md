# Highlight Clipboard — GPU PC handoff

**19 December 2026 · Windows GPU checkpoint · Backend prototype**

The goal is to turn one basketball clip into a synchronized, editable overhead X-and-O replay. The requested scope covers phases 1 and 2 plus five action tags from phase 3 — screens, cuts, passes, drives and handoffs. See [research.md](research.md) for the original design and research.

**Next step is tracking quality review.** The original player and court models passed checksum verification on the PC. The entire sample went through the API with both models on the RTX 4070. Review identity changes, camera calibration and ball control before relying on the action suggestions. The custom Mac detector is absent from this checkout.

## Moving the project

Git contains the Python source, dependency list, research and SkillCorner license. [The ignore rules](.gitignore) exclude the data and ONNX weights. Copy this handoff alongside the source if it hasn't been committed yet.

| Bring to the PC | Why |
|---|---|
| **`models/adapted.onnx`** | The locally fine-tuned detector. This is the most important file to copy. Without it, inference uses the original detector. |
| `models/players.onnx`, `models/court.onnx` | Original detector and court model. The fetch script can restore both and verify their checksums. |
| `data/test.mp4`, `data/114086.*`, `data/114099.*`, `data/114169.*`, `data/cut-labels.zip` | Sample footage, tracking, event labels and cut annotations. All can be fetched again. |
| `data/train.json`, `data/images/`, `data/classifier.npz`, `data/train.log`, `data/test.log` | Training inputs, fitted classifier weights and logs from the Mac. Only the first two are needed to repeat the fit. |

Skip the Mac virtual environments, caches and `data/court-corrupt.bak`. The files named `cuts.zip`, `annotations.zip` and `sequences.zip` were exploratory CSV downloads. The actual 462-sequence archive is **`cut-labels.zip`**.

## Run on the PC

This PC already has a project-local Python 3.11.9 runtime in `.venv-runtime` and an environment in `.venv`. Keep both directories. From the project root in PowerShell, start the local server with GPU inference required.

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:CLIPBOARD_DEVICE = "cuda"
& $python -m uvicorn backend.main:app --host 127.0.0.1 --port 8012
```

For a fresh Windows checkout with the Python install manager, run these setup steps once before starting the server.

```powershell
py install --target=.\.venv-runtime 3.11
.\.venv-runtime\python.exe -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --only-binary=:all: -r requirements-gpu.txt
& $python -m tools.fetch models sample
& $python -m pytest -q
& $python -m pytest -q -s tests/gpu_smoke.py
```

Use [requirements-gpu.txt](requirements-gpu.txt) for NVIDIA or [requirements.txt](requirements.txt) for CPU in separate environments. The runtimes share a Python module and must never be installed together. The GPU installation includes CUDA 12 and cuDNN 9 wheels. Windows Application Control blocked a library in the uv-managed Python build on this PC, so use the official Windows runtime. The wheel-only install avoids compiling OpenCV. Processing uses one job worker and limits CPU threads.

Open [the API docs](http://127.0.0.1:8012/docs). The root page has no UI yet. Use a short clip for the first check.

1. Submit `data/test.mp4` as the `clip` field of `POST /api/clips`. Copy the returned `id`.
2. Poll `GET /api/clips/{id}` until `ready` or `error`. Check the server traceback on error. Use `DELETE /api/clips/{id}` to cancel or remove the job.
3. Retrieve `GET /api/clips/{id}/film.mp4` and `GET /api/clips/{id}/tracks.json`. Inspect several timestamps for stable IDs, distinct teams, believable court positions and gaps when the ball is hidden. A successful HTTP response alone does not validate tracking.
4. Check `POST /api/review` with the returned `frames`. Optional fields include `offense` (0 or 1), `basket` (left or right), frame index `at` and matching `image` and `court` point arrays for recalibration. Use at least four well-spaced pairs. Review returns a revised document. Saving edits is unfinished.

**Device selection.** Set `CLIPBOARD_DEVICE` before starting the process. The default `auto` prefers CUDA with CPU fallback. Use `cpu` for comparison. Use `cuda` to require the CUDA provider for each model and prevent whole-session retries on CPU. Individual unsupported operations can still use CPU. Restart after changing modes because sessions are cached. The explicit GPU smoke test profiles the original models on one sample frame and requires actual CUDA compute operations. Video conversion, tracking and the SciPy classifier optimization still use CPU.

## Windows benchmark

On 19 December 2026, the RTX 4070 (12 GB) and Ryzen 9 7900X processed the 20.15-second sample with the original detector. Timings cover upload through ready, including conversion and tracking. The single-threaded ONNX CPU baseline took 174.9 seconds using the in-process API client. Over loopback HTTP, CUDA took 16.55 seconds on the first request and 14.14 seconds on the second. The two GPU runs peaked at 49°C and 2,741 MiB of total GPU memory in quarter-second samples. These short runs do not establish sustained training temperatures.

The GPU smoke test traced CUDA operations on both models. Disabling TF32 restored a handoff missed under the default GPU precision. With that setting, the CPU and GPU agreed on player ID and team sets and handler assignments for all 162 frames. The 1,564 comparable court positions differed by at most 0.01 ft. Both produced the same five suggested passes, one handoff and one drive. This checks consistency only. The tracker assigned 19 IDs within one continuous shot, so inspect lost tracks and identity switches next.

## What was built and tested

| Component | Current state |
|---|---|
| [Detector](backend/detector.py) and [fine-tuning](tools/finetune.py) | Ran the original RF-DETR model on individual sample frames. Refit three classification outputs for ball, player and official using frozen query features. The downloaded ONNX graph expects 640 × 640 despite the model name mentioning 560. |
| [Court mapping](backend/court.py) | Probed a 33-landmark model on individual frames. Wrote homography estimation, optical flow for pans and zoom, and manual re-anchoring. Check the point order on both baskets and measure drift before trusting positions. |
| [Video and tracking](backend/vision.py) | Processed the sample. Code limits uploads to the first 60 seconds, produces a silent 24 fps MP4 and samples at 8 fps. Tracking uses motion, jersey colors and Hungarian assignment. Short gaps can be interpolated. Handler estimates use image-space ball proximity. Tracking accuracy still needs review. |
| [Actions](backend/actions.py) | Rules suggest all five actions using changes of control, spacing, movement toward the rim and defender proximity. The pass/handoff split defaults to 5 ft. No end-to-end action accuracy has been established. |
| [API](backend/main.py) and [pipeline](backend/pipeline.py) | Fixed upload size checking after file close. Verified upload, status, film and track retrieval, and review on the sample. Cancellation and manual recalibration still need testing. Jobs live in memory and outputs go under `data/jobs/`. |
| Frontend and tests | Device and upload tests plus an explicit GPU smoke test are in `tests/`. The `web/` directory contains only the SkillCorner license. Upload UI, animation, edit controls and export UI are outstanding. |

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
