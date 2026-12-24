# Highlight Clipboard — GPU PC handoff

**24 December 2026 · Windows GPU checkpoint · Local film review**

The goal is to turn one basketball clip into a synchronized, editable overhead X-and-O replay. The app suggests screens, cuts, passes, drives, handoffs, shots, rebounds, steals and blocks. See [research.md](research.md) for the original design and research.

### Rebounds, steals and blocks

On the sample, jump to **18.25 s** for a possible defensive rebound by #7 after #6 misses. These experimental events show **Possible** in the timeline and a question mark during playback. Use the pencil to correct the time, players and rebound type, or **Add action** to enter a missed play. Block lists the blocker first and the shooter second. Edits persist in the browser and JSON export. A manual timeline edit preserves the rest of the timeline, so check related plays after changing a shot outcome. Export edits before reanalyzing older uploads.

[Detection rules](backend/defense.py) use existing 8 Hz tracks with no additional detector pass. Camera cuts and gaps over 0.25 s break the evidence.

- Rebounds require repeated control near the basket within two seconds of a miss, a visible ricochet on an unclear shot or a possible block. The shooter's team determines offensive versus defensive. If the shooter is unknown, the rules use the selected offense or recent control.
- Steals require a sustained change of team with nearby pressure or a visible interception path. The rules exclude recent shot and rim activity. A tracking error in a crowd can still look like a steal.
- Blocks require an upward lift followed by a sharp change in ball direction within reach of an opponent. The broadcast view often hides contact between frames. Check the actual film before crediting a player.

Run `python -m tools.defense_check --validation` with CUDA to reproduce the [BARD](https://huggingface.co/datasets/GabrieleGiudici/BARD) check. The first run downloads 30 clips from six games separate from the 32 development and 52 diagnostic clips. Subsequent runs reuse tracks under `data/bard/shot-check`. Each game contributes a block, an offensive rebound, a defensive rebound, a steal and a made-shot control. Captions can contain multiple events. Rebound side comes from comparing jersey colors after a miss.

| Event | Clips with label | Matching clips | Extra clips without label |
| --- | ---: | ---: | ---: |
| Offensive rebound | 7 | 1 | 2 |
| Defensive rebound | 7 | 3 | 1 |
| Steal | 6 | 3 | 7 |
| Block | 6 | 0 | 0 |

The check counts each event type at most once per clip. It cannot verify player identity, timing or every play in the footage. All seven rebound suggestions occurred in labeled rebound clips, with three assigned to the wrong side. Review handoffs of control between nearby players and collect time-stamped ball and defender contact labels at higher frame rates before using these events for statistics.

### Expand the court

The split view uses the browser width. Click the expand icon next to **Pass line** or press **F** for a court-only view that fills the available window while preserving court proportions. The replay, pass line and laser share the same clock and coordinates. The court rotates vertically in tall windows and player numbers stay upright. Click restore or press **F** again to return to the film. **Esc** exits the laser first, then the expanded view.

### Laser pencil

Click **Laser** (the pencil icon on compact screens) or press **L**. Tap to point or drag on the court with a mouse, pen or finger while paused or playing. After the last release, the whole drawing holds for 0.65 seconds and fades over another 0.65 seconds. Start another stroke before it disappears to restore all marks to full brightness. Once the fade finishes, the next stroke starts a fresh drawing. Seeking clears the marks. Press **Esc** or toggle the pencil off to resume selecting players on the court. [Laser strokes](web/laser.js) live in a separate overlay and never enter saved edits, undo history or exports.

### Pass line

**Pass line** is on by default. Orange dots link the passer at release to the receiver at the catch. The moving dot estimates flight between those positions. Suggested passes clear at the first directly observed receiver control or the event end, whichever comes first. Edited passes use the times you set. The [pass trace](web/paths.js) requires mapped endpoints on the same team within a single camera segment and possession. SVG exports include the visible pass line. Player markers move without trails.

On the sample, try 9.625 seconds for a pass, 11 seconds for the screen and 14.5 seconds for the cross-court pass. The last pass clears at 15 seconds.

### Shot review

At release a white ring grows outward from inside the shooter's marker. It turns green for a make or red for a miss at estimated rim contact, then fades over 0.72 seconds. Unknown results stay white. Shots without a contact timestamp use the action end time. Assign a shooter to see the ring. The effect follows film time and stops at camera cuts. Reduced motion keeps the radius fixed.

Select a **Shot** row to jump to the estimated release or shortly before the rim approach if the shooter is unclear. The timeline shows **Made**, **Missed** or **Unknown**. Use the pencil to correct the shooter and outcome, or choose **Add action → Shot** for a missed detection. Corrections persist in the browser and JSON export. Export edits before reanalyzing an older upload. To update an older sample, run `python -m tools.sample` with the server stopped, then restart. On the rebuilt NVIDIA sample, track #6 releases at 15.875 s and the ball bounces away near 17.5 s.

[Shot inference](backend/shots.py) uses the existing full-frame RF-DETR pass. At 8 Hz, `rim_ball` stores the ball center relative to the hoop in rim widths and the ball confidence. It checks for approach, a drop near the center followed by further descent, or a rebound away. A possession switch can occur during a shot. Camera cuts and time gaps break the trajectory. The shooter needs repeated observed control and a visible lift. A blank shooter is valid. The frame field `shot` remains the camera segment ID. The action has `kind: "shot"`, an estimated `contact` time and an `outcome`.

These are review suggestions. A side view can make a ball passing in front of the rim look like a make. Airballs, blocks, fast putbacks, cropped rims and occlusions can leave no suggestion. No points, shot type or official player identity are inferred.

Run `python -m tools.shot_check` with CUDA for a [BARD](https://huggingface.co/datasets/GabrieleGiudici/BARD) clip-level check. The first run downloads 36 clips from 12 games outside the existing benchmark. Each game contributes one labeled make, one miss and a steal clip without a shot label. The sample alternates two- and three-point attempts by game. The tool reuses cached tracks and reruns the shot rules. Use `--refresh` after changing the detector and `--development` for the older eight games used during development. Captions cannot verify exact times, shooter IDs or every action visible in a clip.

The December 23 CUDA check found at least one attempt in 19 of 24 shot clips. Of 12 labeled makes, seven were called made, two missed and three undetected. Of 12 labeled misses, five were called missed, two made, two unknown, two undetected and one returned multiple attempts. That gives **12 correct outcomes in 16 clips with a single decided result** and **12 of 24 overall**. Two of 12 controls raised alerts. This small, balanced sample measures agreement with captions. Review suggested outcomes before using them for stats.

### Player continuity update

X and O encode defense and offense. A possession change swaps those roles for everyone. Team assignments stay fixed per track. Use the Offense selector to lock roles for a single possession. The tracker now checks repeated ten-player lineups for a single uncertain jersey in a 6–4 split and suppresses brief automatic possession reversals lasting up to 0.75 s. Real quick turnovers can also be suppressed. Review those against the film.

**Missing** toggles dashed markers. In Tracking review, choose **Predict movement when possible** or **Last seen only**. The ≈ symbol marks a prediction and the seconds show time since the last observation. The model forecasts up to one second from recent motion or fits a path through a gap of up to three seconds when the player returns. Unreliable history falls back to the last known position for up to three seconds. All modes stop at camera cuts. The SVG captures visible markers. JSON stores predicted coordinates separately under each frame’s optional `projections` array. They never enter handler, possession or action inference. Reanalyze old uploads for updated IDs. Export existing edits first because new results can change the browser storage key.

The [SportVU test](tools/sportvu_check.py) reads two January 1, 2016 games from the [historical NBA archive](https://github.com/linouk23/NBA-Player-Movements/tree/f7d4cf2c7e607029abfd5715a0d4073bedae328e/data/2016.NBA.Raw.SportVU.Game.Logs). Run `python -m tools.sportvu_check` for Charlotte–Toronto and `python -m tools.sportvu_check --game dal-mia` for Dallas–Miami. The tool downloads checksum-pinned archives and needs a 7z-capable tar such as Windows bsdtar. Data stays under ignored `data/`.

The check removes duplicate timestamps and samples five-second windows at approximately 8 Hz. It hides two teammates at a time and checks the ID on their first frame back. The boxes and two uniform colors are synthetic. The player trajectories and IDs are real. Charlotte–Toronto supplied the motion fit. Dallas–Miami was excluded from fitting and used for repeated evaluation.

| Hidden time | Correct before (ef59816) | Correct after | Wrong previous ID after | No match after |
|---|---:|---:|---:|---:|
| 0.5 s | 584/586 | 584/586 | 1 | 1 |
| 1 s | 561/586 | 561/586 | 6 | 19 |
| 2 s | 405/586 | 437/586 | 6 | 143 |
| 3 s | 314/582 | 344/582 | 16 | 222 |

The [motion and appearance weights](models/continuity.json) run locally with NumPy and OpenCV. The [trainer](tools/train_continuity.py) fits displacement and interpolation coefficients at each gap length. On 5,710 Dallas–Miami player windows, one-second mean position error was 2.77 ft versus 5.76 ft when holding the last position. For three-second gaps with known endpoints, mean error was 1.20 ft versus 2.48 ft with linear interpolation. These are model errors on supplied coordinates before the app’s quality filters.

The small neural matcher compares color distributions in four vertical bands. It uses 11,360 balanced pairs from 24 public BARD clips in 12 games. Cached tracker IDs are noisy training labels. On 6,338 pairs from eight separate games, AUC rose from 0.595 for jersey color alone to 0.740. The model only contributes to same-team matches within a shot. No appearance features are written to the replay. Team voting favors complete crops over clipped uniforms. When a pan disrupts camera calibration, consecutive image centers can restore matches if most players agree and the median error is within a quarter of a player box height.

Run `python -m tools.continuity_check dal-mia` and `python -m tools.continuity_check sample`. The sample uses 472 same-team pairs at manual landmarks (AUC 0.665 to 0.803). Masking two teammates between labeled frames produced 229 correct returns, 35 wrong IDs and 120 misses across 384 trials, versus 221, 42 and 121 before. These trials overlap and the sample informed development. They reuse detected boxes, with no detector rerun on edited pixels.

To refit on this PC, `python -m tools.train_continuity` stages `data/continuity.json`. The original fit uses the pre-change BARD film and track caches in `data/bard/revised` and `data/bard/confirm`. These caches are excluded from Git. Preserve them to reproduce the exact weak labels. The checked-in weights are sufficient to run the app.

These results isolate identity recovery under ideal team and position inputs. They cannot establish broadcast accuracy. Correspondence still breaks down on fast pans, close-ups and long absences. The tracker deliberately starts fresh after camera cuts.

**The local replay is working.** The original player and court models passed checksum verification and ran on the RTX 4070. The custom Mac detector is absent. The sample uses predictions from the same pipeline as uploaded clips. Automatic possession can now change within a camera shot. Check the timing and the selected team around turnovers. All tags require review.

## Moving the project

Git contains the Python source, web client, tests, dependency lists, research and SkillCorner license. [The ignore rules](.gitignore) exclude the data and ONNX weights.

| Bring to the PC | Why |
|---|---|
| `models/adapted.onnx` | Optional Mac experiment. Its presence changes the detector automatically. Keep it outside this folder to reproduce the Windows results. |
| `models/players.onnx`, `models/court.onnx` | Original detector and court model. The fetch script can restore both and verify their checksums. |
| `data/test.mp4`, `data/114086.*`, `data/114099.*`, `data/114169.*`, `data/cut-labels.zip` | Sample footage, tracking, event labels and cut annotations. All can be fetched again. |
| `data/train.json`, `data/images/`, `data/classifier.npz`, `data/train.log`, `data/test.log` | Training inputs, fitted classifier weights and logs from the Mac. Only the first two are needed to repeat the fit. |

Skip the Mac virtual environments, caches and `data/court-corrupt.bak`. The files named `cuts.zip`, `annotations.zip` and `sequences.zip` were exploratory CSV downloads. The actual 462-sequence archive is **`cut-labels.zip`**.

## Run on the PC

This PC already has a project-local Python 3.11.9 runtime in `.venv-runtime` and an environment in `.venv`. Keep both directories. On December 20 the updated app was launched on [port 8013](http://127.0.0.1:8013/) to preserve an earlier user session on 8012. Each port has separate browser storage. Use the existing app if it is running. For a new session choose a free port and start the server with GPU inference required.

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
$env:CLIPBOARD_DEVICE = "cuda"
& $python -m tools.sample
& $python -m pytest -q
& $python -m pytest -q -s tests/gpu_smoke.py
```

Use [requirements-gpu.txt](requirements-gpu.txt) for NVIDIA or [requirements.txt](requirements.txt) for CPU in separate environments. The runtimes share a Python module and must never be installed together. The GPU installation includes CUDA 12 and cuDNN 9 wheels. Windows Application Control blocked a library in the uv-managed Python build on this PC, so use the official Windows runtime. The wheel-only install avoids compiling OpenCV. Processing uses one job worker and limits CPU threads.

Open [Highlight Clipboard](http://127.0.0.1:8012/) or [the API docs](http://127.0.0.1:8012/docs). The optional demo is generated by `tools.sample` from NVIDIA's public basketball clip. Without it, the page offers upload.

1. Upload a short single-possession clip up to 250 MiB. Only the first 60 seconds are processed. The film is silent at 24 fps. Tracks are sampled at 8 Hz. Step with the arrow keys, scrub, or jump to a suggested action.
2. Select a player on the film or diagram. Numbers are track IDs. A dashed orange ring indicates inferred control. Faded markers are estimates. Missing positions stay blank. Correct the handler per frame, team per ID, or swap two IDs from the selected frame through the current camera shot. Offense and basket overrides apply to the clip.
3. To correct drift, pause and mark at least four well-spaced matching floor intersections on the film and court. Calibration propagates within the shot until motion is unavailable or another manual anchor is reached. Review both directions.
4. Edit, add or delete actions. Editing the timeline preserves it across subsequent tracking changes, so check it again after corrections. Undo retains up to 15 changes during the current session.
5. Export JSON for the review, SVG for the current diagram, or the silent game film as a separate MP4. There is no combined annotated video export. Browser storage is local to the origin and keyed by the film and original predictions, with demo edits kept separate. Export JSON before clearing storage or changing models. There is no JSON import yet.

The server binds only to loopback with the command above. Job IDs are in memory and expire on restart. Generated film and tracks stay in `data/jobs/` unless removed. This checkout is under OneDrive, so check sync settings before using private footage. Reuploading the same clip can restore local edits if the film and predictions are identical. For API use, submit `clip` to `POST /api/clips`, poll `GET /api/clips/{id}`, then retrieve `film.mp4` and `tracks.json` under that URL. Use `DELETE /api/clips/{id}` to cancel or remove a job. `POST /api/review` returns revised frames and events without overwriting the original.

**Device selection.** Set `CLIPBOARD_DEVICE` before starting the process. The default `auto` prefers CUDA with CPU fallback. Use `cpu` for comparison. Use `cuda` to require the CUDA provider for each model and prevent whole-session retries on CPU. Individual unsupported operations can still use CPU. Restart after changing modes because sessions are cached. The explicit GPU smoke test profiles the original models on one sample frame and requires actual CUDA compute operations. Video conversion, tracking and the SciPy classifier optimization still use CPU.

## Windows benchmark

On December 20, with CUDA crop recovery enabled, two live uploads of the same 20.15-second sample took **18.74 and 16.85 seconds**. Both matched the regenerated demo exactly, including all 162 frames and seven suggested events. Sampled GPU readings peaked at **50°C and 3,878 MiB total** with the earlier server still available. The additional searches cost processing time. The figures below predate the crop and possession changes.

On 19 December 2026, the RTX 4070 (12 GB) and Ryzen 9 7900X processed the 20.15-second sample with the original detector and revised tracker. Two loopback HTTP uploads took **14.86 and 12.55 seconds** from upload through ready, including conversion and tracking. Quarter-second samples peaked at **52°C and 2,751 MiB** of total GPU memory. System CPU usage averaged 23% and 19%. Both responses matched the regenerated sample exactly, including the prepared film digest, all 162 frames and five events. These short runs do not establish sustained training temperatures.

The GPU smoke test traced CUDA operations on both models. With the **previous tracker**, single-threaded ONNX CPU inference plus preprocessing and tracking took 174.9 seconds in the in-process API client. CUDA took 16.55 and 14.14 seconds over loopback. Disabling TF32 restored a missed handoff and brought CPU and GPU handler assignments into agreement. CPU parity was checked on that version only.

### Sample quality checks

[Sparse manual labels](tools/sample_check.py) cover a single continuous shot used during development. At 11 timestamps, match visible player foot points to boxes with one-to-one assignment and a 45-pixel cutoff at 1280 × 720. Use the first frame as the identity reference. Rerun with `python -m tools.sample_check data/sample/tracks.json`.

| Check | Previous | Revised |
|---|---:|---:|
| Unique IDs in the shot | 19 | 10 |
| Visible points matched | 106/107 | 107/107 |
| Later observations retaining the first ID | 61/97 | 97/97 |
| Correct team among matches | 92/106 | 107/107 |
| Handler or airborne ball checks | 7/14 | 13/14 |

The latest CUDA pass improved control from 12/14 to 13/14. The remaining miss returned unknown. A transform was available on all 162 frames. Across 18 approximate floor intersections in six frames the median mapping error changed from 0.82 to 0.84 ft and the worst was still 5.57 ft at the edge of the opening frame. This measures landmark alignment. The sparse checks cannot rule out switches between timestamps or establish performance on unseen video.

## What was built and tested

| Component | Current state |
|---|---|
| [Detector](backend/detector.py) and [fine-tuning](tools/finetune.py) | Ran the original RF-DETR model on individual sample frames. Refit three classification outputs for ball, player and official using frozen query features. The downloaded ONNX graph expects 640 × 640 despite the model name mentioning 560. |
| [Court mapping](backend/court.py) | A 33-landmark model and optical flow map the film to a 94 × 50 ft court. The origin is the far left. Manual anchors rebuild short interpolations and stop at camera cuts. |
| [Video](backend/vision.py) and [tracking](backend/tracking.py) | Camera motion, jersey appearance, player scale and two rounds of assignment handle crossings and short occlusions. At most two missing samples are interpolated. Handler estimation suppresses stationary ball lookalikes, checks for flight and expires after three hidden samples. |
| [Actions](backend/actions.py) | [Two compact classifiers](backend/tactics.py) rank drive and screen candidates. Passes, handoffs and cuts use rules. The default handoff split is 7 ft. No end-to-end action accuracy has been established. |
| [API](backend/main.py) and [pipeline](backend/pipeline.py) | Verified upload, retrieval, queued job cancellation, review validation and recalibration. All jobs share one worker. |
| [Web client](web/index.html) and [tests](tests/) | Synchronized film and diagram, automatic attacking team, timeline, corrections and export. Verified 50 default tests, one four-game benchmark, two GPU profiles and five Chrome workflows. The regenerated sample has seven suggested actions. |

Run the optional browser tests with Chrome installed, after preparing the sample.

```powershell
& $python -m pip install --only-binary=:all: playwright
$env:CLIPBOARD_DEVICE = "cuda"
& $python -m pytest -q tests/browser_smoke.py
```

### Detector experiment

Used 160 [basketball COCO frames](https://huggingface.co/datasets/koppolusameer/basketball-coco-player-detection) for fitting and held out 32 Golden State frames. Each cell below shows matched queries divided by positive queries at the script's thresholds. Ground truth totals are in the last row.

| Run | Ball | Player | Official |
|---|---:|---:|---:|
| Original | 18 / 55 | 204 / 316 | 72 / 93 |
| Adapted | 15 / 24 | 214 / 346 | 72 / 88 |
| Labeled objects | 32 | 318 | 88 |

The adapted head found more players but missed more balls. These are small-sample query counts before final filtering. Compare both models on the same video before choosing a default. Running `python -m tools.finetune` again overwrites `models/adapted.onnx`. Fetch the images first with `python -m tools.fetch images` if needed.

## Action labels and next steps

- [SkillCorner ACB data](https://github.com/SkillCorner/opendata-basketball) supplies tracking and model-derived events. The ten-game split below keeps games separate. Keep the [license](web/SkillCorner-LICENSE.txt) and attribution with the demo.
- [PLOS supporting file S1](https://doi.org/10.1371/journal.pone.0281467.s031) supplies player-level annotations across 462 NBA sequences focused on cuts during a teammate's drive. These labels use a different time base from SkillCorner. Broader cut recognition still needs validation.

```powershell
& $python -m tools.fetch tactics
& $python -m tools.evaluate --split validation
& $python -m tools.evaluate --split test
& $python -m tools.evaluate
& $python -m pytest -q -s tests/action_benchmark.py
```

[Label indexing](tools/actions.py) uses the supplied frame index across period breaks. Completed passes sharing a chance and directed pair with a nearby handoff count as one exchange. To reproduce the earlier threshold experiment, run `python -m tools.fetch actions` and `python -m tools.actions`. The 7 ft split fitted on known exchanges in 114086 and 114099 improved handoff F1 from 0.520 to 0.663 on full validation sequences while pass F1 stayed at 0.847. The live default is now 7 ft. A local `models/exchange.json` overrides it if present.

### Drive and screen models

The checked-in [model file](models/tactics.json) is ready to use. To reproduce the fit, run `python -m tools.train_tactics` after fetching tactics. The [trainer](tools/train_tactics.py) checks tree predictions against scikit-learn and stages a candidate in `data/tactics.json`. It does not replace the served model. The runtime caches the weights, so restart after replacing them.

- Training games 114086, 114099, 114234 and 114243 supplied 11,825 drive proposals and 34,057 screen proposals. Positives require the correct participants in order and onset within 0.25 s. The two gradient-boosted models use court geometry, movement and control history. Drive proposals look ahead up to 2.5 s. A short finish at a shot boundary can qualify with continuous direct control and at least 10 ft of progress into a 10 ft radius in one second.
- Validation games 178442 and 179612 set thresholds using event F1 with correct participants after suppressing duplicate proposals. No test games enter fitting or threshold selection.
- Test games 114169, 184439, 188630 and 191313 contributed 756 usable scoring chances. The original benchmark had already reported 114169. The other three games were new to this evaluation. On those three alone drive F1 rose from 0.272 to 0.614 and screen F1 from 0.461 to 0.782.

[Evaluation](tools/evaluate.py) uses supplied tracking, offensive rosters and touch intervals at approximately 8 Hz. Only directly observed positions contribute. The original one-to-one matching by chance, type and onset within 0.5 seconds is unchanged. F1 combines precision and recall using pooled event counts. The final column requires correct participants in the matched event. The baseline is commit `baee481`.

| Action | Baseline F1 | New F1 | Precision | Recall | Correct participants / matches |
|---|---:|---:|---:|---:|---:|
| Drive | 25.9% | 62.8% | 56.9% | 70.2% | 170/170 |
| Screen | 45.4% | 77.5% | 75.7% | 79.3% | 809/820 |
| Handoff | 41.3% | 57.4% | 52.7% | 63.0% | 87/87 |
| Pass | 85.0% | 84.5% | 95.7% | 75.7% | 1,186/1,187 |

The wider handoff cutoff moved some true passes into handoffs. Handoff recall increased from 32.6% to 63.0% while precision fell from 56.2% to 52.7%. Pass recall fell from 78.4% to 75.7%. On the original 200 chances alone, drive matches increased from 14 to 45 of 61, and screen matches from 95 to 197 of 262. See `data/action-evaluation-test.json` for all games or `data/action-evaluation.json` for the original one.

These scores isolate action recognition with supplied inputs. The data has no paired reference for cuts.

## Full video evaluation on December 20

The [benchmark](tools/video_benchmark.py) uses [BARD](https://huggingface.co/datasets/GabrieleGiudici/BARD) by Gabriele Giudici, Andrea Maurino and Paola Zuccolotto and the [E-BARD detection annotations](https://huggingface.co/datasets/GabrieleGiudici/E-BARD-detection) from Gabriele Giudici. Both dataset cards list [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The local benchmark converts clips to silent 24 fps film and samples at 8 Hz. It groups frames by game across the archive folders. The repo stores [clip references and approximate review marks](tools/bard_cases.json). Downloads and generated film stay under ignored `data/bard/`. No user uploads entered this benchmark or weight fitting. The first 12 games later supplied the appearance model’s training pairs, so reserve other footage for independent evaluation.

The first four games supplied development examples. Eight more games supplied paired steal and assisted-shot clips and 240 manually labeled images. The video results prompted a retry for unbalanced jersey clusters, so those eight games are also diagnostic. The final eight games contributed a separate confirmation set of steal clips. No detector or action weights were fitted to these games.

| Measurement | Before (c5802e0) | After |
|---|---:|---:|
| Ball centers matched on 194 labeled images | 155 (79.9%) | 163 (84.0%) |
| Precision across all 240 images | 155/183 (84.7%) | 163/192 (84.9%) |
| Frames with a court transform in 16 clips | 1,250/1,320 | 1,250/1,320 |
| Median error on 30 floor intersections | 0.417 ft | 0.403 ft |
| Transfer near approximate assist pass time | 5/8 | 5/8 |
| In-shot team switch near approximate steal time | 0/6 | 2/6 |

The image check scores the highest-confidence ball above 0.38, requiring its center within half the longer box side of the annotated center. It isolates localization before temporal filtering. On wide frames without a ball at 0.55 confidence, CUDA checks two overlapping square crops. CPU inference skips this extra work. The calibrated three-point corner now uses the [NBA arc and sideline dimensions](https://official.nba.com/rule-no-1-court-dimensions-equipment/). The court check uses approximate floor intersections marked at 4 seconds in eight assisted-shot clips. The small difference in residuals is within manual marking uncertainty.

The [possession logic](backend/possession.py) looks for four direct observations of the same team among the first five known observations in a 0.76-second window. It backdates the switch to the first supporting frame. It resets at camera cuts. A clip-wide manual offense override still takes precedence. Automatic basket direction is inferred separately for each segment.

BARD captions identify events at clip level. I estimated the additional timestamps by visually reviewing half-second samples. The check counts any switch within one second of the steal or any transfer starting within 0.75 seconds of the assist pass. It does not verify actor identity or direction. Three steal clips lacked a clear timestamp and stay in the clip counts. Seven of eight diagnostic steal clips and six of eight confirmation clips had at least one switch. Only **4/7** timed confirmation clips matched. Some had multiple extra switches. These are sparse checks on selected positive clips, so they cannot estimate false-positive rates or full action precision. The next priority is continuous, independently reviewed handler labels including negative examples, inbounds and changes of camera angle.

To reproduce, run from PowerShell in the project root. The image archive alone is about 663 MB. Use `--split dev` for development examples. Reports go to `data/bard/`.

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:CLIPBOARD_DEVICE = "cuda"
& $python -m tools.video_benchmark fetch
& $python -m tools.video_benchmark images
& $python -m tools.video_benchmark videos
& $python -m tools.video_benchmark fetch --split confirm
& $python -m tools.video_benchmark videos --split confirm
```
