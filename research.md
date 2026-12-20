# Highlight Clipboard

## Can game film become a coach’s moving X-and-O diagram?

**Yes, when the camera shows enough of the floor.** Start with one continuous, elevated sideline view of a half-court possession. Let the coach mark a few court lines, confirm the offense and correct a player swap. Return the original video beside a synchronized, scrubbable diagram with numbered O’s on offense, X’s on defense and a ring around the likely ball handler.

**The first model to train is RF-DETR Small.** Fine-tune it to locate players, officials and the ball. Use a tracker to link detections over time and court geometry to translate pixels into feet. Once the diagram is trustworthy, identify the starting formation, tag actions in order and join the possession to its recorded result.

The first product test is whether a coach can review and correct the diagram faster than drawing the possession by hand. A useful diagram can survive an unreadable jersey, an unknown play name or a missing scoreboard. An off-screen cutter’s exact route cannot be recovered reliably from a single view. Show a gap where the evidence runs out.

*Research and proposed experiments, 19 December 2026. No model has been trained or evaluated for this project. Quantities and thresholds below are planning estimates unless attributed to a source.*

## What the Spurs–Knicks example can tell us

The supplied image looks consistent with the [16 December 2025 NBA Cup final](https://www.nba.com/game/sas-vs-nyk-0062500001/box-score). Its header reads Q1 6:04, while the embedded broadcast appears to read 5:51 with San Antonio ahead 17–15. These could be the start of the set and the current frame. Store and label both times separately.

| Evidence | What the app should display |
|---|---|
| The [official gamebook, first quarter](https://statsdmz.nba.com/pdfs/20251216/20251216_SASNYK_book.pdf#page=9) records an Anunoby three at 6:12 that made it 17–15 San Antonio. | An anchor for the preceding score and the next Spurs possession. |
| The same gamebook records a Wembanyama bad-pass turnover and Hart steal at 5:50. | If the clip matches this possession, show **Turnover · 0 points**. Count the steal and turnover as one change of control. |
| The graphic says Horns, Castle’s pass and cut, then Barnes to Wembanyama. | Keep these as proposed annotations until the sequence can be reviewed. The gamebook cannot establish those earlier passes, the opening shape or the intended play call. |

This makes a useful integration test. Seek to 5:51 and check that the diagram shows the frame at 5:51, the set marker remains at 6:04 and the result links to 5:50. If the clip ends early, label the result as coming from the gamebook. A single screenshot cannot validate tracking or the displayed 79% confidence.

## What existing research demonstrates

| Evidence | Design decision |
|---|---|
| [CourtNet, December 2026 preprint, §§4 and 6.4](https://arxiv.org/html/2612.25695v1) paired 6,231 broadcast clips from 98 NBA games with SportVU trajectories. Its separate tactical evaluation used 392 plays from two games. Event micro-F1 was 61.92 on a 100-point scale and fell to 50.47 when participant identities also had to match. | Recognizing an action and naming everyone involved are different tests. Start with anonymous IDs. These scores cover passes, shots, handoffs and on-ball screens. They do not measure Horns recognition or whole-game coverage. |
| [Classifying NBA Offensive Plays Using Neural Networks, §3](https://www.cs.toronto.edu/~zemel/documents/1536-Classifying-NBA-Offensive-Plays-Using-Neural-Networks.pdf) used Raptors labels and SportVU tracking. Filtering 7,481 sequences to 11 play classes left 1,435 examples. | A team-specific library is plausible with coach labels. Keep transition, broken plays, unrecognized sets and incomplete clips in the evaluation population. |
| [SkillCorner’s broadcast data notes](https://github.com/SkillCorner/opendata-basketball) report that roughly 76–83% of player positions per sample game were directly detected. The rest were extrapolated. | Store visibility per player and frame. A percentage of visible positions says little about how many complete possessions can be analyzed. |

## Data to obtain

### Start with one game of coordinates and a small collection of video

The coordinate data lets us build and test playback immediately. Video with independent annotations is what lets us measure whether the app reconstructed those movements correctly.

| Source | Useful material | How to use it and where it stops |
|---|---|---|
| [SkillCorner basketball open data](https://github.com/SkillCorner/opendata-basketball) and [frame schema](https://github.com/SkillCorner/opendata-basketball/blob/main/docs/data_dictionary/tracking_data.md) | Ten Spanish ACB games with 25 Hz player and ball tracks, possessions, passes, picks, drives, handoffs and other derived events. | Prototype playback and action logic. Read one `*_tracking_data.jsonl.gz` file via Git LFS and join its `*_dynamic_events.json` by frame index using the [primer](https://github.com/SkillCorner/opendata-basketball/blob/main/docs/PRIMER.md). Preserve `isDetected`, verify orientation and use the appropriate court template. Credit SkillCorner. The events are model-derived and the files do not provide paired NBA video. |
| [SportsMOT](https://github.com/MCG-NJU/SportsMOT) | Basketball subset of a 240-clip, three-sport collection with player boxes and track IDs. Clips have no camera cuts. | Benchmark tracking through traffic. It cannot test cut recovery or supply court coordinates. The repository specifies CC BY-NC 4.0. Keep this research benchmark separate from commercial training. |
| [DeepSportradar-v1](https://arxiv.org/abs/2208.08190) and [calibration kit](https://github.com/DeepSportradar/camera-calibration-challenge) | Basketball images with camera parameters and separate tasks for calibration, 3D ball location, segmentation and re-identification. | Test court alignment and ball localization. Check access and usage terms for each task. Validate again on the intended broadcast or gym cameras. |
| [Historical NBA SportVU logs](https://github.com/linouk23/NBA-Player-Movements) | Archived NBA trajectories and a visualization example. | Test NBA spacing and movement logic. Treat as historical research material. Recent equivalent tracking, aligned video and play names would require separate sourcing. |
| [PL-NBA annotations](https://github.com/holhouse/PL-NBA-Dataset) and [paper](https://arxiv.org/abs/2608.19646) | Possession clips described by timestamped events and participants. The repository lists 40 games and 7,000+ clips, while the paper reports 60 games and 11,000 clips. | Count the actual release before planning experiments. The repository specifies research use, CC BY-NC 4.0 and separate video access. Do not assume a complete library of named sets. |
| Team-provided or licensed footage, rosters, events and coach tags | Exact input cameras, jerseys, scoreboards, playbook terminology and outcomes. | Use this as the core training and acceptance set. Ask for synchronized tracking or a second fixed wide view for a small subset if available. It gives an independent check on off-camera estimates. |

Record source, version, game ID, permission for training, commercial use, clip display, retention and deletion with every asset. Verify footage, annotations, model weights and feed terms separately. Use authorized exports for the pilot. A downloadable repository alone does not settle rights to broadcast footage. For team uploads, keep film private and make reuse for training an explicit team choice.

### What to label ourselves

Start with **30 clips from at least six games** for a feasibility check. Include clean wide views, screens with overlapping bodies, camera pans, weak-side players leaving frame, replays and close-ups. Collect possessions consecutively for coverage testing. Separately seek out rare actions for training. Highlight reels overrepresent made shots and often omit the initial alignment.

| Layer | Proposed pilot budget | Annotation record |
|---|---|---|
| Detection | 1,000–2,000 diverse frames, starting with 200 to measure effort | Tight visible boxes for active player, official and visible ball. Include bench, crowd, logos and empty-floor negatives. Mark occluded or truncated players and whether feet are visible. |
| Tracking and court | 20–30 dense sequences of 8–15 seconds | Stable local ID, team, visible foot contact, occlusion intervals, view changes, named line intersections and independently checked floor positions. Preserve unknowns. |
| Possession and tactics | 200–300 possessions for initial rules and review | Start/end, offense, attack direction, opening interval, set, timed actions, participant IDs, outcome, evidence source and reviewer. Include confusing negatives and an unobservable label. |
| Full-game test | At least two additional untouched games as an initial audit | Independent possession list, clock anchors, substitutions, scoring trips, outcomes and rejection reasons. Expand across teams and venues before making general claims. |

Split by **game before extracting frames**. Keep alternate edits and replays of the same play together. Reserve a different venue or broadcaster to test generalization. Use [CVAT video tracks](https://github.com/cvat-ai/cvat/blob/develop/site/content/en/docs/dataset_management/formats/format-cvat.md) for boxes and IDs. Inspect interpolated frames around screens. Have two reviewers label 20% of the tactic sample independently and resolve disagreements with a coach. Record time spent per frame and per possession to estimate the next labeling budget.

## How the video becomes a diagram

### 1. Decode the clip and identify usable views

Use Python with FFmpeg or PyAV. Keep presentation timestamps so variable frame rates and edits do not shift the replay. Start with manual trim points, court type, attacking basket and team selection. For full games, split at cuts, classify wide live play, replay, close-up and break, then exclude duplicates. Reset camera calibration and local tracks at every cut.

An elevated fixed phone or tripod showing the half court is a good starting input even without a scoreboard. A moving broadcast needs repeated calibration. On tight portrait footage, show only supported tracks or offer manual drawing. If too little floor is visible to locate anyone, explain which markings are needed and leave the diagram blank.

### 2. Fine-tune one detector

Use [RF-DETR Small](https://github.com/roboflow/rf-detr) because it has a pretrained checkpoint, a documented Python training path and Apache-2.0 licensing for this size. Test the original person and sports-ball detections first. Count missed athletes, spectators mistaken for players and missed balls at the far end. Fine-tune on the three basketball classes above. Keep team color, jersey number and identity as attributes associated with a track so the detector can transfer to new teams.

A starting experiment based on the [RF-DETR training guide](https://rfdetr.roboflow.com/latest/learn/train/) follows. Install `rfdetr[train]` in a Python environment with CUDA-enabled PyTorch on an NVIDIA GPU. Export COCO detection annotations and images into `train/`, `valid/` and `test/`, each with `_annotations.coco.json`. Keep temporal labels in a separate table.

```python
from rfdetr import RFDETRSmall

if __name__ == "__main__":
    model = RFDETRSmall()
    model.train(
        dataset_dir="data/clipboard/detection",
        output_dir="runs/clipboard-small",
        epochs=30,
        batch_size="auto",
        lr=1e-4,
    )
```

Treat 30 epochs as a first budget. Select a checkpoint on validation games and compare it with the original model on identical clips. Track player recall and ball recall separately by object size. For tiny balls, test overlapping high-resolution crops with the same weights and merge duplicate detections. Add missed examples and false positives from training games. Record package versions, GPU memory, processing seconds per video minute and annotation effort before sizing hardware or estimating costs.

### 3. Map the floor accurately

1. Draw a 94 × 50 ft NBA template using [NBA Rule 1](https://official.nba.com/rule-no-1-court-dimensions-equipment/). Use the left baseline and near sideline intersection as the origin. Keep league-specific dimensions configurable.
2. On a keyframe, click at least four well-spaced floor points in general position, with no three collinear. Aim for six to ten, including lane corners, elbows and line intersections outside the paint. Keep additional points for checking accuracy. Avoid the raised rim and backboard.
3. Fit an image-to-floor homography with [OpenCV `findHomography` and RANSAC](https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html). With court feet as the destination, the residual threshold is in feet. Overlay the inverse projection of the lines on the video and check the far side. Four points alone can fit perfectly even when one click is wrong.
4. Project the midpoint of the grounded feet via `perspectiveTransform`. Start with the bounding box’s bottom center when feet are visible. Flag jumps and cropped feet. A fixed camera can reuse the transform. For pans and zooms, track floor features between frames, mask moving people and refit against fresh landmarks. Reject drift, request a new keyframe and later train a landmark detector on approved clicks.

Store original coordinates. To compare offenses attacking opposite baskets, rotate one direction by 180° using `(94 − x, 50 − y)`. Preserve the original side for film review. Use the chosen court’s length and width for other leagues.

### 4. Keep identities, teams and the ball separate

- **Tracking.** Feed player boxes to [ByteTrack](https://github.com/FoundationVision/ByteTrack). Its second association step can retain partially obscured players using weaker detections. Check implausible jumps in court coordinates. If pans drive most identity swaps, benchmark [BoT-SORT](https://github.com/NirAharon/BoT-SORT) with camera motion compensation on the same clips.
- **Teams and names.** Sample jersey torso colors over multiple clear frames, cluster into two teams and let the coach confirm the mapping. Use substitutions and repeated readable jersey numbers to resolve names. A track such as O3 is useful even when two teammates cross and the jersey evidence is inconclusive. Allow a coach to swap IDs from a selected frame onward.
- **Ball control.** Follow the ball in image space. Combine proximity to a player’s hands or torso, motion and persistence across frames. Allow controlled, in flight, loose and unknown states. A floor transform applied to an airborne ball gives a misleading position. Show a handler ring and a dashed pass between confirmed endpoints. [Single-camera 3D ball estimation](https://openaccess.thecvf.com/content/CVPR2022W/CVSports/papers/Van_Zandycke_3D_Ball_Localization_From_a_Single_Calibrated_Image_CVPRW_2022_paper.pdf) is a separate research task.
- **Playback.** Save timestamp, track ID, team, optional player ID, floor coordinates, visibility, calibration quality and evidence source. Render with SVG or Canvas using video time. Use solid markers for observations and faded markers for short estimates. Initially bridge at most 0.3 seconds between matching observations in one camera view. Leave longer gaps empty. Keep coach corrections as reversible edits.

## How to recognize Horns and what follows

Separate the **alignment** at the start, the **actions** that unfold and the **outcome**. A coach can call two possessions Horns even if one becomes a handoff and the other a pick-and-roll. The [FIBA coaching manual, §2.1.5](https://assets.fiba.basketball/image/upload/documents-corporate-wabc-coaching-manual-level-3-eng.pdf#page=172) shows variations. Agree with the coach on how far the two high players can extend and when a wing counts as corner spacing.

```text
              Attacking basket
  ┌─────────────────┬─○─┬─────────────────┐
  │ O2              │   │              O3 │  corners
  │                 │   │                 │
  │             O4  └───┘  O5             │  elbows
  │                                       │
  │                  O1•                  │  handler
  └─────────────── midcourt ──────────────┘
       Example Horns spacing, schematic
```

**First classifier.** Search the settled half-court interval before the first action. At 10 samples per second, assign five distinct offensive tracks to five zones by minimum total distance. Require the handler up top. As an initial rule, try both high players within 6 ft of their respective elbows and a spacer in each deep corner. Require the shape in at least 7 of 10 consecutive samples. Compare against five-out and four-out/one-in examples. Tune zones and duration on validation film. If a corner is off-screen, mark the set uncertain. If all five are visible but no template fits, mark it other.

| Action | Evidence to look for | Common false positive |
|---|---|---|
| Pass and cut | Control moves from A to B, then A moves quickly toward or through the lane without the ball. | A relocates along the perimeter. |
| Ball screen and roll | B establishes a screen near A’s defender, A moves past B, then B moves toward the rim. | A teammate crosses the path or pops out for a shot. Tag the screen and roll separately. |
| Dribble handoff | A dribbles into close proximity with B, control switches at the meeting point and B departs with the ball. | A short airborne pass or an obscured exchange. |
| Wing drive | A controls the ball on a wing and advances toward the paint while retaining control. | A cuts off ball or the camera pans. |

Save intervals and actors, then compose a description such as **Horns → pass and cut → wing drive** only when each link has evidence. A team’s internal play name requires a coach-approved mapping. Let coaches save confirmed examples and retrieve similar possessions by comparing role-aligned paths with dynamic time warping, which tolerates different execution speeds. Once labels accumulate, compare the rules with a small temporal classifier using positions, velocities, distances, control and visibility masks. Exclude final scores and outcome text from the input.

## Connect plays to outcomes and tendencies

For NBA research, inspect the [nba_api event schema](https://github.com/swar/nba_api/blob/master/docs/nba_api/live/endpoints/playbyplay.md) and [pbpstats possession parser](https://pbpstats.readthedocs.io/en/latest/). For supported feed access, evaluate [Sportradar’s NBA game play-by-play](https://developer.sportradar.com/basketball/docs/nba-ig-live-game-retrieval). For a gym with no feed, support manual possession boundaries, team and result. Keep unknown outcomes distinct from zero points.

1. Read the period, game clock and both scores from a user-confirmed scoreboard crop. Track the shot clock separately. Smooth OCR over neighboring frames and allow the game clock to stop. Fit separate video-time to game-clock mappings across breaks, edits and replays.
2. Within a game and period, match ordered events using clock proximity, team, score changes and visible event type. Keep the provider’s event ID. Multiple events can share a clock value. If two candidates remain plausible, leave the join unresolved and let the reviewer anchor it.
3. Group events by control. Keep offensive rebounds within the same possession and tag second chances separately. Include related free throws, handle retained possession and isolate technical points. Audit end-of-period plays and reconcile each team’s total with the gamebook.
4. Count the first settled set once per possession. Tag subsequent actions independently. Keep labels from vision, the event feed and coach edits separately attributable.

**Illustrative scouting report.** Of 100 half-court possessions, 80 had identifiable opening sets. Twelve of those 80 were Horns (15%), seven of the twelve led to a ball screen and the twelve produced 13 total points (1.08 points per possession). The 20 unclassified trips leave the true Horns share uncertain. Link every count to film. Show sample size, missing outcomes, opponent and date range. Compare matched groups across several games before attributing an efficiency difference to a play.

## How to test the 74% claim

“Insights from 74% of possessions” is an unverified coverage claim. Define the deliverable before watching test film. Use an independent list of all possessions from complete held-out games, including transition, cutaways and possessions with no recognized set.

For the pilot, have a reviewer mark the start of the setup and the end of the first action. Sample that interval twice a second. Call the offensive diagram usable if it faces the correct basket, preserves the identities of the players involved, and places all five attackers within 5 ft of independently reviewed positions at 80% or more of the samples. Count missing or unverifiable samples as failures. Apply the same test to all ten players for the full diagram. Keep possessions without a reviewable interval in the overall denominator.

| Measure | What to count |
|---|---|
| Diagram coverage | Possessions with a usable, correctly oriented replay under a written visibility rule. Report five-player offense and full ten-player coverage separately. |
| Automatic analysis coverage | Possessions with a usable diagram, a named set, at least one action and a uniquely linked outcome, divided by all reference possessions. Report half-court coverage separately. |
| Reliability | Coach-verified correct complete analyses divided by returned analyses. Also divide correct analyses by **all** possessions. For example, 74 returned and 60 correct out of 100 means 74% coverage, 81% precision and 60% verified yield. |
| Failure analysis | Count missing camera views, calibration failures, identity swaps, unknown ball control, unsupported sets and ambiguous clock joins. Report automatic and corrected results separately. |

### Proposed decision gates

1. **Diagram first.** On the 30-clip pilot, compare against independently marked visible feet and held-out floor landmarks. Aim for median player error under 2 ft and 90th percentile under 5 ft on supported views. Report missing positions, identity swaps per possession and review time alongside error. If lines drift, fix calibration before collecting more play labels.
2. **Actions second.** Compare the same rules on manually corrected tracks and raw predictions. A large performance gap points to tracking or ball control. Measure per-set precision and recall, and match action events one-to-one by type and start time within 0.5 seconds. Score participant matches separately. Aim for 85% precision on displayed Horns suggestions and publish the number of examples and recall. Use review labels until confidence percentages are calibrated on unseen games.
3. **Full games last.** Aim for 95% correct outcome matches among auto-linked possessions and report the unmatched fraction. Audit the complete games without cherry-picking clips. Time coaches reviewing generated diagrams versus drawing comparable plays manually. Expand the test set if a few examples can swing the result.

**First build milestone.** Animate one SkillCorner possession, then reproduce the same playback format from one authorized clip with manually clicked floor points and corrected tracks. Have a coach scrub through a screen and a pass. If the coach can identify the same players, timing and spacing in both views, scale to the pilot and spend the next labeling budget on the most frequent failure.
