Purpose: ADR 0015: the plan for fine-tuning the object detector on nuScenes so it can name traffic cones and barriers, and the tests it must pass before fusion uses it.

# ADR 0015: Detector fine-tune for work-zone labels

Status: accepted (2026-10-26). The owner approved the plan and the pass limits. Result (2026-10-26): FAIL, the zero-shot detector stays (see Results at the end).

## Context
The zero-shot COCO detector ([ADR 0014](0014-object-detector.md)) has no word for traffic cones or barriers. On nuScenes mini (404 front-camera frames) that is 20% of all annotated objects, and 457 of the clearly visible ones. The owner chose to fine-tune. Whether a portfolio project counts as non-commercial, and whether a public demo may serve a model fine-tuned on nuScenes, is not confirmed: no written reply from Motional is on file (corrected 2026-12-07; an earlier version of this ADR said Motional had confirmed both) ([DATA_AND_LICENSES.md](../DATA_AND_LICENSES.md)). The weights still carry the nuScenes terms and stay out of the repo.

The data is the problem, not the code. What nuScenes mini holds (clearly visible boxes, all six cameras, 2,424 images from 10 scenes):

| Scene | Barriers | Traffic cones |
|---|---|---|
| scene-0061 | 975 | 493 |
| scene-0553 | 492 | 0 |
| scene-0655 | 0 | 199 |
| scene-0757 | 0 | 129 |
| scene-1077 (night) | 44 | 0 |
| scene-0103 | 0 | 42 |
| the other 4 scenes | 0 | 0 |

So barriers appear in only 3 scenes, and one construction scene holds most of everything. Frames in a scene are 0.5 s apart, so neighbors are near copies: 2,374 boxes are far fewer independent examples. The other work-zone labels are too rare to learn: 193 construction workers, 196 construction vehicles, 13 pieces of debris (all annotations, not only the visible ones).

## Options
1. **Fine-tune the pinned COCO detector on nuScenes (recommended).** Start from the published weights, keep what it knows about the six road users, and add two new classes. Cheap (minutes per run on the RTX 5080) and uses the code we already have.
2. **Train a small second detector for only cones and barriers.** Keeps the first model untouched, but doubles the work at run time and the CPU speed target (p95 2 s) is already tight.
3. **Wait for more data** (full nuScenes, about 300 GB, or our own labeled photos). The right long-term answer, but it blocks everything and is Parked until the mini result shows what is missing.

## Decision (proposed)
Option 1, with a deliberately small scope and strict tests, so a thin result cannot slip into the product.

**Scope.** Eight classes: the six existing (pedestrian, cyclist, motorcycle, car, truck, bus) plus `barrier` and `traffic_cone`. Construction worker, construction vehicle and debris stay as they are (family labels), because there are too few examples. Revisit with more data.

**Model.** Same MobileNetV3 Faster R-CNN. Replace only the last classification and box layers. The six old classes start from their COCO rows, so the model begins by knowing what it knew; the two new rows start at random. Train all layers at a small learning rate, with horizontal flips and mild color jitter. A fixed schedule chosen before looking at any held-out result (about 12 epochs, cosine learning rate), not tuned on the test scenes. The two new classes get their own score cutoff, chosen on the training scenes only (the same way as the crack classifier's thresholds), so the balance between false and missed objects is set without looking at the held-out scenes. The six old classes keep 0.5.

**Data.** All six cameras for training (2,424 images), ground truth from the projected 3D boxes exactly as `tools/eval_detector.py` does today (same visibility and size rules, so numbers stay comparable).

**Splits: leave one scene out.** Mini has 10 scenes, and a normal 80/20 split would hold out two scenes that may contain no barriers at all. Instead train 10 models, each leaving out one scene, and score every scene only with the model that never saw it. About an hour of GPU time in total. Scenes are the unit, never frames, because neighboring frames are near copies. Per-scene results are reported next to the pooled numbers.

## What it must pass (provisional, set in `configs/detector_finetune.yaml`)
Measured at the shipped score 0.5 on the held-out scenes, front camera first (to match the Done numbers), all cameras second, with 90% ranges.

1. **New labels:** for traffic cones and for barriers, precision of at least 70% and recall of at least 40%. Precision is the stricter limit on purpose: a missed cone leaves us where the zero-shot detector is today (it finds none), but a false one raises a hazard score for no reason (barrier and cone weights are 0.5, above a car's 0.3). Counted only over scenes that contain at least 20 clearly visible boxes of that class. Barriers pass only if at least two held-out scenes do so on their own. A number that passes but whose 90% range reaches below its limit is reported as a pass with a caveat, not a clean pass.
2. **No regression:** for each of the six old classes, recall no more than 3 points below the zero-shot detector on the same scenes and precision no more than 5 points below.
3. **Speed:** the CPU p95 stays at or below 2 s per image at 24, 4 and 2 threads.
4. **Sanity outside nuScenes:** on the 20 local images from `smoke_analyze` (nuScenes and RDD2022 frames) and the Stellenbosch photos, the fine-tuned model must not invent objects on empty road. Counted, shown to the owner side by side, not scored.

If any item fails, the zero-shot detector stays, the numbers are recorded in the roadmap, and the next step is more data. A result that passes on 2 or 3 scenes is reported as "works on these scenes", never as general accuracy.

## Work, in order (each step is a PR)
1. `perception/finetune.py` and `tests/perception/`: the 8-class label set, building training samples from nuScenes boxes, the head swap that keeps the six COCO rows, the leave-one-scene-out folds. Pure functions, tested without a GPU.
2. `tools/finetune_detector.py` and `configs/detector_finetune.yaml`: train one fold, with a progress bar and a run id (same habits as the classifier). A 1-epoch smoke run first, to check the loss falls.
3. `tools/eval_detector.py` and `eval/detector.py`: score the new labels, per scene and pooled, with the zero-shot model on the same scenes. The report keeps its provenance block.
4. Run all 10 folds and the evaluation. Record the result in the roadmap.
5. Only if the tests pass: train the final model on all 10 scenes, hash-pin it like the other weights (`perception/detector.py`), keep it out of the repo, and let fusion use the two new labels (weights already in `configs/fusion.yaml`).

## Consequences and risks
- **Overfitting to a few scenes.** The main risk. Leave-one-scene-out shows it honestly; it cannot remove it. Boston and Singapore only.
- **Weights carry the nuScenes terms.** Not committed, not shared, and not served by the hosted demo unless written permission from Motional is on file (corrected 2026-12-07; this line used to cite a reply from Motional that is not on file).
- **Fine-tuning can erase what was learned.** The old-class regression test and the outside-nuScenes check are there for this.
- **The final model is trained on all scenes,** so no honest score exists for it. It is judged by the fold results, which is the usual practice.
- **Small objects** (under 32 x 32 px) are almost never found by the zero-shot model; fine-tuning may not change that. We report by size.

## What the owner decides
Decided 2026-10-26: the scope (two new classes only) and the pass limits above (precision 70%, recall 40%, own cutoffs for the new classes). Still open: whether a thin pass should be shipped behind a flag. The recommendation is no flag: a detector that passed on two scenes should not change hazard scores for users.

## Updates
- 2026-10-26, time: training runs at about 24 images per second, so one fold (about 2,200 images, 12 epochs) takes about 22 minutes and the 10 folds about 3.7 hours, not "about an hour" as first written.
- 2026-10-26, new-class cutoffs: "chosen on the training scenes only" is done as leave-one-scene-out on the held-out detections. For each scene, the cutoff is the lowest score on the grid at which precision on the OTHER nine scenes' held-out detections reaches 70% (the model that scored each of those scenes never saw it). A scene's own detections never influence its own cutoff, and no model is scored on images it trained on. Choosing the cutoff from the training scenes themselves would have used detections from images the model had already fit.
- 2026-10-26, verdict data: the pass or fail uses all six cameras (more boxes, more scenes that reach 20 boxes). The front camera alone is reported next to it so the numbers can be compared with the earlier ones, and if the two disagree the report says so.
- 2026-10-26, counting rule, set before any held-out result was seen (found by an independent Codex review of the scoring code): a prediction that finds a real box that is too hidden or too small to be counted (visibility under 2 or under 32 x 32 px) is set aside, neither a hit nor a false alarm. Before, such a find counted as a false alarm, which pushed precision down for correct detections. The rule applies equally to the fine-tuned and the zero-shot detector. Also from that review: the scorer refuses a model whose record does not say it left out exactly that scene, was a smoke run or used other settings; a thin passing scene whose 90% range dips below a limit is flagged as a caveat even if the pooled range does not; and the tool's exit status needs every measured CPU speed to pass as well. The outside-nuScenes sanity check stays manual.

## Results (2026-10-26): FAIL, so the zero-shot detector stays
Run `detector-ft-v1`: 10 models, one per held-out scene, 12 epochs each, scored with `python -m tools.eval_finetune` on the code in main after PR 68 (the independent-review fixes). Each scene was scored only by the model that left it out. The verdict uses all six cameras, as agreed.

**Barriers: fail.** Only 3 scenes have 20 or more clearly visible barriers (scene-0061, scene-0553, scene-1077) and none of them passes. The fine-tuned models almost never find a held-out barrier: 2 of 1511 found at the cutoffs chosen from the other scenes (0.90, because no cutoff reached 70% precision on them). Even at the lowest cutoff (0.30) they find 20 of 1,511 (recall 1%) at 18% precision. This is not a scoring bug: barriers were in the training data of every model (700 to 1,800 boxes) and cones, trained the same way, work. Barriers seen in nine scenes do not carry over to the tenth.

**Cones: pass on the all-camera numbers, with weak support.** Pooled over the 4 scenes with 20 or more cones: precision 74% (90% range 71% to 77%), recall 58%. But only one scene (scene-0061) reaches both limits on its own, which is the minimum the plan asks for. Scene-0103 and scene-0655 find most cones but are only 60% and 65% precise, and scene-0757 is 80% precise but finds 32%. On the front camera alone the cone check fails (precision 60%, recall 41%, no scene passes); the plan says to report when the two views disagree.

| Cones, scene | Boxes | Cutoff | Precision | Recall | Reaches both limits |
|---|---|---|---|---|---|
| scene-0061 | 493 | 0.45 | 82% | 56% | yes |
| scene-0103 | 42 | 0.35 | 60% | 76% | no |
| scene-0655 | 199 | 0.35 | 65% | 76% | no |
| scene-0757 | 129 | 0.40 | 80% | 32% | no |

| Barriers, scene | Boxes | Cutoff | Precision | Recall | Reaches both limits |
|---|---|---|---|---|---|
| scene-0061 | 975 | 0.90 | 100% | 0% | no |
| scene-0553 | 492 | 0.90 | n/a | 0% | no |
| scene-1077 | 44 | 0.90 | n/a | 0% | no |

**Old classes (all cameras): all six pass, and all improved.** Precision and recall at cutoff 0.5, zero-shot to fine-tuned.

| Class | Boxes | Precision | Recall | Check |
|---|---|---|---|---|
| pedestrian | 3402 | 42% to 76% | 39% to 49% | pass |
| cyclist | 182 | 11% to 23% | 13% to 16% | pass |
| motorcycle | 349 | 37% to 52% | 13% to 24% | pass |
| car | 5982 | 45% to 78% | 60% to 66% | pass |
| truck | 876 | 46% to 55% | 39% to 39% | pass |
| bus | 482 | 54% to 63% | 40% to 50% | pass |

Read this gain with care: the zero-shot detector never saw nuScenes, so part of the gain is learning how nuScenes annotators label things (which parked cars count, and so on). It says the fine-tune did not damage the old classes. It does not say the detector is better in general. On the front camera alone the cyclist check fails (recall fell 5 points and precision 6 points, on 57 boxes), so the all-camera pass for cyclists is the weaker evidence.

**Speed: pass.** CPU p95 per image: 24 threads 0.18 s, 4 threads 0.20 s, 2 threads 0.29 s (limit 2 s). **Outside-nuScenes sanity check: not done**, because it is only worth doing for a model that would ship.

**What the plan says now:** any failed item means the zero-shot detector stays, the numbers are recorded, and the next step is more data. The result is not reinterpreted to ship cones alone: that would be a new decision made after seeing the outcome. If cones alone are wanted, the clean way is a new written limit and a fresh test on scenes not used here.

**Next step options (owner decides):** (1) more nuScenes scenes, free under the non-commercial terms (the full release has 700 scenes; barriers need several more scenes with road work), then repeat this same test; (2) a different source of barrier labels; (3) leave work-zone objects for later and continue with the next roadmap row (merged tiles and severity, done the same day, ADR 0016). Recommendation: (1), starting with a small slice of the full release, because the same code runs unchanged on more scenes.

Limits of this result: 10 scenes from two cities, one split protocol, and the cutoffs and limits were fixed before any result was seen. The raw report is local only and contains no images; the 10 models stay on the owner's machine under the nuScenes terms.

## Amendment 2026-10-30: more drives, and a fairer way to split them

Written before any model of this second test was trained. The pass marks in items 1 to 4 above do not change, and nobody edits them after the results come in.

**What happened last time.** The detector is a program that looks at a dashcam photo and draws boxes around things. It was taught on everyday objects, so it cannot name traffic cones or road barriers, the things that mark construction zones. We tried teaching it with the 10 drives in nuScenes mini. Barriers showed up in only 3 of those drives, so there was too little to learn from, and it flunked: on drives it had never seen, it found 2 of 1,511 barriers.

**What we are doing now.** The same exam with a bigger lesson. We downloaded part 1 of the full nuScenes release: 85 more drives (59 in Singapore One North, 26 in Boston Seaport), all six cameras. The photos and the trained models stay on the owner's computer, because of the nuScenes license. The mini drives are not used (only scene-0061 is also in part 1). To keep memory small, `tools/trim_nuscenes.py` cuts the full label tables down to these 85 drives, so loading takes about 1 GB of memory instead of about 7.

**Which drives, and why this rule.** Picking drives by hand would invite cherry-picking. So a fixed rule (`tools/plan_detector_scenes.py`) picks them using only the labels, never any results:
- Keep a drive if it has at least 20 barriers or at least 20 traffic cones that are visible enough to count. "Visible enough" means at least 40% of the object can be seen, the same cutoff training and scoring already use.
- Add the first 10 drives, in alphabetical order, that have neither. They check that the detector does not see cones and barriers that are not there.

That gives 66 drives: 34 with 20 or more barriers, 52 with 20 or more cones, and 10 plain road. The counts are 3D labels, used only to rank drives; they are not test scores. The full list is `configs/detector_scenes.yaml`.

**How the exam works.** Think of studying for a test where you are only graded on questions you have never seen.
1. Split the 66 drives into 5 groups (folds).
2. Train a model on 4 groups, then quiz it on the 5th.
3. Do that 5 times, so every drive is a quiz question exactly once, always graded by a model that never saw it.

We split by drive, never by photo. Photos half a second apart are nearly identical, so splitting by photo would be like finding the exam question in your homework. To keep the groups fair, drives are ranked richest first (most barriers plus cones) and dealt out like cards, so the richest drives do not all end up in one group.

| Fold | Drives | Boston | Singapore | Barrier drives | Cone drives | Plain road |
|---|---|---|---|---|---|---|
| 0 | 14 | 4 | 10 | 7 | 11 | 2 |
| 1 | 13 | 4 | 9 | 6 | 11 | 2 |
| 2 | 13 | 5 | 8 | 7 | 9 | 2 |
| 3 | 13 | 5 | 8 | 6 | 10 | 2 |
| 4 | 13 | 4 | 9 | 8 | 11 | 2 |

**Why 5 groups and not one drive at a time.** Quizzing one drive per model would need 66 models, each learning from about 65 drives: roughly 160 hours on the GPU. Five groups need about 10 hours: the first epoch of the real run measured 2.6 training steps per second, which is about 10 minutes per epoch, so about 2 hours for each group's 12 epochs over roughly 12,400 photos. The 160 hours is scaled from that speed. (The first draft of this plan said 3 hours; that was a guess from the mini run.)

**The passing marks (unchanged).**
1. **Cones and barriers.** Two scores, each worked out from the model's boxes:
   - precision = correct boxes / all boxes it drew. It must be at least 70%.
   - recall = real objects it found / all real objects. It must be at least 40%.

   These are counted only over drives with at least 20 visible examples of that object. Precision is the stricter mark on purpose: a missed cone leaves us where we are today, but a made-up one raises a hazard score for no reason. Barriers must also pass by themselves on at least two held-out drives.
2. **No forgetting.** For the six old kinds of object (people, cars, bikes and so on), recall may drop at most 3 points and precision at most 5 points compared with the original detector.
3. **Speed.** On an ordinary CPU, the slowest 5% of photos (p95) take at most 2 seconds, at 24, 4 and 2 threads.
4. **Sanity check outside nuScenes.** On the 20 local test images and the Stellenbosch photos, the model must not invent objects on empty road. These are counted and shown to the owner, not scored.

If any mark fails, the original detector stays, and the numbers are recorded in the roadmap.

**What this test cannot tell us.** It covers only two city areas, about 70% of the drives are Singapore, and none are from Queenstown or Holland Village. So a pass means "works on these drives", not "works everywhere". A per-city breakdown is not built yet; if it is added, it changes none of the marks.

## Results 2026-10-31: the automatic checks pass; the outside-nuScenes check is still manual

Run `detector-ft-v2`: 5 models (12 epochs each, about 1.5 hours per model), one per fold of the grouped plan above, trained on nuScenes trainval part 1 (66 scenes). Each scene was scored only by the model that left its fold out, with `python -m tools.eval_finetune --plan configs/detector_scenes.yaml --run-dir runs/detector-ft-v2 --version v1.0-part1` on commit `7bf2e17` (clean tree). The marks were not changed. The scores file is `runs/detector-ft-v2/scores.json` (not committed).

**Cones and barriers (all six cameras, pooled over the scenes that qualify).**

| Class | Precision | Recall | Scenes that qualify | Scenes that pass both marks |
|---|---|---|---|---|
| barrier | 72% (90% range 72-73) | 55% (54-55) | 35 | 14 |
| traffic cone | 73% (72-74) | 66% (65-67) | 50 | 27 |

The front camera alone gives barrier 72% / 55% (24 scenes qualify, 10 pass) and cone 74% / 55% (18 qualify, 12 pass). Both classes pass the pooled marks (70% precision, 40% recall) on both camera sets, and barriers pass by themselves on well over two held-out scenes.

**Per fold (all cameras, F1 = 2 x precision x recall / (precision + recall)).** This is not a mark; it shows how much the answer depends on which scenes are held out.

| Fold | Barrier | Cone |
|---|---|---|
| 0 | 0.62 | 0.67 |
| 1 | 0.68 | 0.61 |
| 2 | 0.47 | 0.77 |
| 3 | 0.71 | 0.64 |
| 4 | 0.51 | 0.73 |

Barriers swing from 0.47 to 0.71. Fold 2 is weakest (barrier recall 36%) and holds the fewest barrier labels (1,709 against 3,246 in fold 1), so its score is the noisiest. Cones are steadier (0.61 to 0.77).

**No forgetting.** All six old classes pass at score 0.5 on both camera sets. Pooled, all cameras, zero-shot to fine-tuned: pedestrian precision 48% to 76%, recall 43% to 58%; car 44% to 80% and 62% to 68%; cyclist 32% to 62% and 25% to 41%; motorcycle 49% to 72% and 25% to 45%; truck 56% to 62% and 35% to 51%; bus 32% to 68% and recall 47% to 47%. Part of the precision gain is learning how nuScenes labels things.

**Speed.** p95 per photo on CPU: 0.25 s at 24 threads, 0.44 s at 4 threads, 0.54 s at 2 threads (limit 2 s).

**Verdict.** The tool reports `passed_all_checks_but_speed_and_sanity = true`, and the speed check also passes. Not done: the sanity check outside nuScenes (20 local images and the Stellenbosch photos), which is manual.

**Limits.** Part 1 has no night scenes, so the result says nothing about night driving. It holds two city areas (59 Singapore One North scenes and 26 Boston Seaport scenes in part 1; 66 are used). Scenes are not equal in size, so per-fold scores are noisy and the pooled numbers are the ones to quote.

### Sanity check outside the scored scenes (2026-10-31)

Run with all 5 fold models at score 0.5 on 37 local images (none committed): 27 nuScenes front frames from the 9 mini scenes that are not in the 66-scene plan (3 per scene, 9 of them night), 8 RDD2022 images (2 each from Japan, Czech, Norway, India) and the 2 Stellenbosch photos. Counted and looked at by eye; not scored. The old 20-image set no longer exists on disk, so this is a new set.

- **RDD2022 and Stellenbosch (10 images, no barriers or cones in them):** 0 barrier or cone boxes from any of the 5 models.
- **nuScenes night (9 frames):** 0 barrier or cone boxes.
- **nuScenes day (18 frames):** 4 frames got a barrier or cone box. In 3 the boxes sit on real cones (checked by eye; in one frame the 5 models drew 6 to 10 cones, in another 1 to 3 small distant ones). In 1 frame (scene-0757, 2 of 5 models, scores 0.65 and 0.84) a "barrier" box sits on the back of a dump truck, so that one is a false box.
- **Old classes (boxes at score 0.5, not checked against ground truth):** the zero-shot detector drew 167 boxes on the 18 day frames, the 5 fine-tuned models 110 to 126 (without barriers and cones); on the 9 night frames 48 against 13 to 17; on the 10 other images 30 against 14 to 16. The fine-tuned models draw fewer boxes, which fits their higher precision in the scored test, but I did not check which of the dropped boxes were real. One Boston frame still has a tall 0.61 "car" box on a building edge.

So the detector did not invent barriers or cones on empty road in this set. The set is small (37 images), the model sees one false barrier on a truck, and the night frames contained no cones or barriers to find, so this says nothing about recall at night.

## Final model and fusion wiring (2026-11-01)

**Model.** One model on all 66 scenes (run `detector-final-v1`, same settings as `detector-ft-v2`: 12 epochs, 15,720 images, 15,064 barrier and 11,635 cone boxes; last-epoch loss 0.378; 6,546 s). SHA-256 `5e084aed6b3f3050ce0d98c1c25550321028af766f65fb6bb9ce06e2392b3d3d`. The file stays outside the repo (nuScenes terms). It has no held-out scenes, so it has no score of its own: the scores above belong to the 5 fold models, and this one is trusted to behave like them because it has the same recipe and 25% more scenes per model.

**Cutoffs.** From the pooled held-out sweep of `detector-ft-v2`, the lowest cutoff with precision of at least 0.70 on the front camera: barrier 0.55, traffic cone 0.65 (all cameras would give 0.55 and 0.50). The same held-out data chose the cutoffs and reported the precision, so that precision is slightly optimistic. Old classes keep 0.5.

**Wiring.** `perception.finetuned_checkpoint` (env `DETECTOR_CHECKPOINT`) plus `perception.finetuned_sha256` switch fusion to the 8-class detector. The default is null, so the zero-shot detector stays the default and nothing changes without the file. A wrong hash or a missing file raises `DetectorUnavailable`; it never falls back to zero-shot silently.

**Check through the real pipeline.** The same 37 local images as above, through `perception.infer.detect()` with the final model: 0 barrier or cone boxes on the 10 RDD2022 and Stellenbosch images and the 9 night frames. On the 18 day frames, cones appeared in scenes 0103 and 0655 (the scenes where the fold models also found real cones); no barrier was drawn on the dump truck in scene-0757, so the one false barrier from the fold models did not repeat. This is a look at 37 images, not a score.

