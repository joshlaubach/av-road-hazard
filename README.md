Purpose: entry point for av-road-hazard, a study of how road-damage and object models trained on one kind of photo hold up on self-driving-car camera frames, with a rule-based urgency score and a small demo app.

# Road hazard detection under dataset shift

You give this project one photo from a car's front camera. It reports the objects in the photo, any road damage (cracks and potholes), and a 0 to 100 urgency score computed by fixed, written-down rules. Its real subject is **dataset shift**: a model trained on one kind of photo often does much worse on another kind, and this project measures by how much.

This is a research and portfolio project. It is not a safety system, it has not been validated for driving, and its score is not the chance of a crash.

![A two-lane diagram. Lane A: a photo goes to an object detector, a road finder and a damage classifier, fixed fusion rules combine them into a hazard record with a 0 to 100 hazard score. Lane B: saved records are embedded, found in a database, turned into an answer by a language model, and checked so the answer only cites photos that were found.](docs/images/pipeline.svg)

## At a glance

- **Question.** Two kinds of model were trained on other data: a road-damage classifier (on close-up road photos, RDD2022) and an object detector (on everyday photos, COCO). Do they still work on frames from a self-driving car's camera (nuScenes)? And can fixed rules combine their outputs into an urgency ranking that a person can check by hand?
- **Method.** A pretrained detector finds objects. A segmentation model marks the road. The road is cut into tiles for the damage classifier. A deterministic formula combines everything. Every number in the results table is generated from `eval/results.json`.
- **Main results.**
  - In its own dataset the classifier works. On a sealed RDD2022 test set of 4,745 photos, scored once, precision is 83% to 95% and recall 57% to 76%, depending on the damage type.
  - On nuScenes frames it mostly raises false alarms: 53 alerts on 404 frames from 10 scenes (one training run), and one reviewer judged only 7 of 52 flagged tiles to be real cracks.
  - The road mask works as a filter. Only 1 of 2,483 clearly-not-road tiles was flagged.
- **Negative results.**
  - Damage pasted into frames is found 60% of the time when it looks large and 5% when it looks small. That is below the project's own 70% bar.
  - Teaching the detector traffic cones and barriers failed its test on the small nuScenes set.
  - The detector finds only 39% of pedestrians and 13% of cyclists.
- **Try it.** `pip install -r requirements-dev.lock && pip install --no-deps -e . && python -m pytest` runs the test suite with no models or data. More is under [Try it](#try-it).

## The problem: dataset shift

RDD2022 photos are taken close to the road, and the damage fills a good part of the picture. A nuScenes front-camera frame is a wide view of a city street. Damage is small and far away, and painted lane markings, crosswalks, shadows and night lighting look like cracks. Nothing in the classifier's training told it what those look like.

No public dataset labels both objects and road damage in the same driving frames, so no single test can grade the whole pipeline. The evaluation is split into pieces, each with a stated limit:

| Question | How it is measured | Limit |
|---|---|---|
| Does the classifier work in its own domain? | Sealed RDD2022 test split, scored once under a protocol committed first | Same kind of photo as training |
| How many false alarms on driving frames? | Alerts on all 404 nuScenes front-camera frames, plus one person's review of flagged tiles | 10 scenes; one reviewer; review files missing |
| Is damage found when it is really there? | Real RDD2022 damage pasted onto nuScenes frames | Pasted damage is easier than real damage |
| Does it work on real dashcam photos? | 14 Stellenbosch photos, checked by hand | Small, hand-run, not reproducible from this repo |

## How it works

Four steps. Steps 1 to 3 each use a neural network, which is a program that learned from many labeled examples. Step 4 is a short list of fixed rules. New terms are in **bold** the first time and listed in [docs/GLOSSARY.md](docs/GLOSSARY.md).

### 1. Objects: a detector draws boxes

A **detector** draws **boxes** around things in a photo. Each box gets a label ("car") and a **score** from 0 to 1, and boxes scoring under 0.5 are dropped. We use Faster R-CNN weights trained on the everyday-photo dataset COCO, as they come, which is called **zero-shot** ([ADR 0014](docs/adr/0014-object-detector.md)). COCO has no traffic cones or barriers.

> **The math.** Two boxes are compared by how much they overlap, the **intersection over union**:
> $$\mathrm{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|}\in[0,1].$$
> A detection counts as correct when its label matches a true box and $\mathrm{IoU}\ge0.5$.

### 2. Road: a segmentation model marks the road

**Segmentation** gives every pixel a label. A model trained on the comma10k dataset makes a **road mask**: white for road and black for everything else ([ADR 0013](docs/adr/0013-road-mask-model.md)). Without it, a stain on a wall or a car roof could be called a pothole.

### 3. Damage: road-masked tiles and a classifier

Damage is tiny compared with the whole view, so the photo is cut into overlapping 384-pixel **tiles** ([ADR 0002](docs/adr/0002-road-masked-tiling.md)). A tile is skipped if it is less than 40% road or more than 30% covered by a detected object. Each remaining tile goes to an EfficientNet-B4 **classifier**, which started from ImageNet weights and was fine-tuned on RDD2022. It gives one score per damage type, and a tile is flagged when the score reaches its cutoff:

| Code | Damage | Flag when the score is at least |
|---|---|---|
| D00 | longitudinal crack (along the road) | 0.90 |
| D10 | transverse crack (across the road) | 0.75 |
| D20 | alligator crack (a web of cracks) | 0.65 |
| D40 | pothole | 0.75 |

The scores rank tiles. They are not calibrated probabilities. Flagged tiles of the same type that touch are merged into one box, which keeps the strongest tile's score ([ADR 0016](docs/adr/0016-defect-merge-and-severity.md)).

> **The math.** With $TP$ correct flags, $FP$ false alarms and $FN$ misses,
> $$\text{precision}=\frac{TP}{TP+FP},\qquad \text{recall}=\frac{TP}{TP+FN}.$$
> Raising a cutoff raises precision and lowers recall. Here a miss is worse than a false alarm, so a new model is accepted only if no damage type loses more than 3 points of recall (the **recall guard**).

**Hard negatives.** The first model flagged many ordinary road tiles. We added 68 of them to training with the label "no damage", repeated 10 times. On the same 404 nuScenes frames, alerts went from 80 (first model) to 53 (this model), and the recall guard passed. A first try with 20 repeats gave 46 alerts but lost 6.6 points of transverse-crack recall, so it failed the guard and was not used. Read 80 to 53 as an observed difference, not a proven effect: each setting was trained once, the kept model was picked using these same frames, and the frames come from only 10 driving scenes, so neighboring frames are near copies.

### 4. Fusion: fixed rules that combine the answers

**Fusion** applies fixed rules. It learns nothing, and the same input always gives the same output. For each damage box $k$:

1. **Is it on the road?** It is if at least half of the box lies on the road mask. If there is no mask, the answer is "unknown" and the box counts as on the road, so a possible hazard is never hidden. A tile that is 40% to 50% road can pass the tile filter in step 3 and be flagged, but its box then counts as off the road and scores 0. Of the chosen model's 53 nuScenes alerts, 4 came from tiles 40% to 60% road, so at most those 4 are affected.
2. **Which objects are close?** Distance is measured in object heights, so a far person (small box) and a near person (big box) are treated fairly.
3. **How urgent is it?** Each object type has a **vulnerability** $v$: a person is 1.0, a cone 0.5 and a car 0.3. Each damage type has a **severity weight** $w$: 0.3 for a single crack, 0.6 for an alligator crack and 1.0 for a pothole. These numbers are judgment calls, not measurements.

> **The math.** For object $j$ (box height $h_j$ pixels, detector score $c_j$) and damage box $k$ (classifier score $c_k$):
> $$d_{jk}=\frac{\text{pixel gap between object bottom-center and damage box}}{\max(h_j,16)},\qquad \pi_k=\max_j\,v_j\,c_j\,e^{-d_{jk}},$$
> $$s_k=m_k\,w_k\,c_k\,\Bigl(\tfrac12+\tfrac12\pi_k\Bigr),\qquad H=\min\Bigl(1,\ \max_k s_k\Bigr),$$
> where $m_k=0$ if the box is confidently off the road and 1 otherwise, and $H=0$ when no damage is found. Taking the **maximum** means one dangerous pothole outranks ten harmless cracks, and a crowd cannot inflate the score.
>
> **Worked example.** A pothole on the road ($m_k=1$, $w_k=1.0$) with score $c_k=0.8$ and nobody near: $\pi_k=0$, so $s_k=0.8\cdot0.5=0.40$. Put a pedestrian ($v=1$, $c=0.9$) half a body height away: $\pi_k=0.9\,e^{-0.5}\approx0.55$, so $s_k=0.8\,(0.5+0.27)\approx0.62$. The page shows $\mathrm{round}(100H)$: 40 alone, 62 with the person.

**What the score is.** The hazard score is an experimental, uncalibrated ranking of urgency. It is not the probability of a crash, a measured risk or a safety rating. A score of 0 means the model found no damage on the road, not that the road is safe: the model misses most small and distant damage. Without a nearby object the score cannot exceed 50. Because the detector misses most pedestrians, a pothole next to an unseen person can score about half of what it should.

### 5. Search and grounded answers

Each analyzed photo becomes a record that can be searched ([ADR 0017](docs/adr/0017-search-core.md) to [ADR 0019](docs/adr/0019-search-api.md)). OpenCLIP turns photos and text into **embeddings** (lists of numbers that are close for similar things). Qdrant finds the nearest ones by photo, by description, or by both combined with reciprocal rank fusion. A language model then answers from the retrieved records only and must cite photo ids. Code rejects any cited id that search did not return. This makes the answer **grounded** in what search found, but grounded is not the same as true: answers were graded against the records, not the photos. Each visitor's uploads stay in a private session.

## Results

All numbers come from `eval/results.json` through `python -m tools.build_results`, and a test fails if this table and the file disagree. Counts carry a **90% range** (a Wilson interval) where one is meaningful. Rows marked *pasted-patch* come from a test that pastes real damage onto driving frames, which is easier than finding real damage.

<!-- results:start -->
| Measure | Result | In `eval/results.json` |
|---|---|---|
| Tile classifier on RDD2022 validation tiles, precision / recall per class | D00 95% / 57% · D10 85% / 61% · D20 88% / 72% · D40 92% / 57% | `classifier.validation` |
| Tile classifier on the RDD2022 test split (4,745 images never used for training or choosing; run once), precision / recall per class | pooled: D00 95% / 58% · D10 83% / 59% · D20 89% / 76% · D40 91% / 57%; all tiles: D00 80% / 58% · D10 66% / 59% · D20 84% / 76% · D40 81% / 57% (precision / recall; pooled is comparable to the validation row) | `classifier.test_split` |
| False alarms on 404 nuScenes driving frames (alerts per frame) | baseline 0.198 (80 alerts) · hn1-repeat20 0.114 (46 alerts) · hn2-repeat10 0.131 (53 alerts, chosen). One training run each, and the chosen run was picked using these same frames, so no range is given | `classifier.nuscenes` |
| Flagged nuScenes tiles that one reviewer called a real crack | baseline 6 of 79 (8%), chosen 7 of 52 (13%). The review files are missing, so these counts cannot be re-checked | `classifier.nuscenes.*.buckets` |
| Clean road tiles still flagged: tiles the baseline wrongly flagged, from training photos, kept out of the hard-negative training | baseline 23 of 23 (all, by how they were picked), chosen 13 of 23 | `classifier.probe` |
| Non-road tiles flagged (nuScenes, shipped thresholds) | 1 of 2,483 tiles with under 5% road (0.04%, 90% range 0.01% to 0.18%); 5 of 1,701 tiles with 5% to 40% road, which the pipeline skips (0.29%, 90% range 0.14% to 0.60%) | `classifier.non_road_false_positives` |
| Pasted-patch test: damage found on the road | 54 of 170 (32%, 90% range 26% to 38%); by patch width under 64 / 64 to 128 / 128 px and up: 5% / 30% / 60% | `synthetic_fusion.on_road` |
| Pasted-patch test: off-road patches reported as defects | 0 of 45 | `synthetic_fusion.off_road` |
| Pasted-patch test: `in_road` agrees with the hand-drawn road | 52 of 54 (96%, 90% range 89% to 99%) | `synthetic_fusion.in_road` |
| Pasted-patch test: objects near a defect | 71% of the true neighbors found, 88% of those reported correct | `synthetic_fusion.near_objects` |
| Pasted-patch test verdict | FAIL: detection rate, large patches: 0.60 is below the minimum 0.70 | `synthetic_fusion.verdict` |
| Pasted-patch test: found rate by how wide the defect looks | defects 128 px wide or more in the frame are found 60% of the time, 64 to 128 px 30%, under 64 px 5%. Illustration only, not a measured distance: by the pinhole-camera model a 0.5 m wide defect looks 128 px wide about 4.95 m ahead and 64 px wide about 9.89 m ahead | `effective_range` |
| Zero-shot COCO detector on nuScenes (six cameras, cutoff 0.5), precision / recall | pedestrian 42% / 39% · cyclist 11% / 13% · motorcycle 37% / 13% · car 45% / 60% · truck 46% / 39% · bus 54% / 40% | `detector.fine_tune.old_classes` |
| Fine-tune for cones and barriers, held-out nuScenes scenes | cones: precision 74%, recall 58% over 4 scenes, but only 1 scene reaches both limits alone; barriers: 2 of 1511 found. FAIL: the zero-shot detector stays | `detector.fine_tune` |
| Real dashboard photos (14 dashboard photos, Stellenbosch pothole dataset, South Africa) | 10 of 44 marked potholes found; 15 other boxes (not necessarily mistakes). Run by hand, not reproducible from this repo | `real_photo_check` |
| Retrieval (RAG) | Recall at 5 on 404 nuScenes frames and 21 queries made from the annotations, with 90% ranges: description 0.41 (0.26 to 0.56), photo 0.43 (0.27 to 0.59), both fused 0.54 (0.39 to 0.70), random order 0.18 (0.14 to 0.22). Recall at 5 is the relevant frames in the top 5 divided by the smaller of 5 and the number of relevant frames (1.0 is perfect) | `retrieval` |
| Written answers (RAG) | 36 questions, top 5 photos given. Answerable questions where the answer cited exactly the right photos: claude-haiku-5-5 alone: 22 of 23; claude-sonnet-5-5 alone: 20 of 23; claude-haiku-5-5 then claude-sonnet-5-5: 22 of 23; qwen2.5:14b (local): 23 of 23. Questions no photo answers where the answer still cited a photo (any citation counts, including a refusal that lists the photos it checked): claude-haiku-5-5 alone: 9 of 13; claude-sonnet-5-5 alone: 11 of 13; claude-haiku-5-5 then claude-sonnet-5-5: 9 of 13; qwen2.5:14b (local): 6 of 13. Answers that cited a photo id search did not return: claude-haiku-5-5 alone: 0; claude-sonnet-5-5 alone: 0; claude-haiku-5-5 then claude-sonnet-5-5: 0; qwen2.5:14b (local): 3. Cost per question: claude-haiku-5-5 alone: $0.00017; claude-sonnet-5-5 alone: $0.00338; claude-haiku-5-5 then claude-sonnet-5-5: $0.00017; qwen2.5:14b (local): $0.00000. The cascade passed a question to the larger model 0 times. Graded against the records given to the model, not the photos: a valid citation does not show that the answer is true | `answers` |
<!-- results:end -->

How to read these numbers:

- **The alert counts are observations, not proven effects.** One training run per setting, a model chosen on the frames it is scored on, and 404 frames from 10 scenes leave too little independent data for a range. One person sorted the flagged tiles, and the review files are missing.
- **The 90% ranges assume independent tiles, patches or questions.** Tiles from one photo and photos from one scene are alike, so the real uncertainty is wider than shown.
- **The pasted patches come from the RDD2022 test split**, so the sealed test's photos had already been used once, in this test, before the sealed test was scored. Per the protocol in [docs/EVALUATION.md](docs/EVALUATION.md), they were not used for training or for choosing the checkpoint or thresholds. The meters in the size row are a pinhole-camera illustration for an assumed 0.5 m defect, not a measured range.
- **Search.** Combining photo and description search scores highest (0.54 against 0.43 and 0.41), but the ranges overlap, so it does not clearly beat either one alone.
- **Answers.** A citation check proves where an answer came from, not that it is right. Of the 13 questions that no photo answers, 6 to 11 still got a cited photo (qwen2.5:14b 6, the three Claude setups 9 to 11). That is not a count of wrong claims: any citation counts, including a refusal that lists the photos it checked, and the answer text was not saved. The local qwen2.5:14b model also cited a photo id that search never returned in 3 answers. The answer test used qwen2.5:14b; the app's default local model, llama3.2, was not graded.
- **What has been reproduced.** In an AI-run acceptance audit in December 2026, on the owner's machine at commit `b8a684a`, re-running the evaluation tools gave exactly the recorded classifier validation, nuScenes alert, probe, non-road, pasted-patch and retrieval numbers, and the front-camera detector numbers in `detector.zero_shot` (not shown in the table). Exact agreement is expected only on the same machine and library versions, and the run logs are not committed. These were not re-run, each for its own reason:
  - the sealed test, which by design is scored only once;
  - the answer test, which calls a paid API;
  - the six-camera detector row and the cone and barrier fine-tune (`detector.fine_tune`), which the audit did not re-run;
  - the reviewer counts and the dashcam check, which cannot be rerun from this repo.

  The table's rows were produced at different commits and on different dates, each recorded in `eval/results.json`. Seven of the 8 commits recorded there, and the commit that trained the shipped classifier, are not in this repository's main history. The classifier's training settings live in its checkpoint file, not in git. Retraining it exactly from a fresh clone is therefore not possible.

A second check of search, on 40 road-damage photos, was run by hand and is described in [docs/EVALUATION.md](docs/EVALUATION.md).

## What did not work

- **Teaching the detector cones and barriers.** Ten models, each holding out one nuScenes mini scene, failed the limits set in advance: cones were found, barriers almost never ([ADR 0015](docs/adr/0015-detector-finetune.md)). A second round on 66 scenes from the larger nuScenes set is recorded in ADR 0015 as passing its checks, but those numbers are not in `eval/results.json` and were not re-checked. The owner shipped that 8-class detector switched off by default. Its weights stay on the owner's machine under the nuScenes terms.
- **The pasted-patch test failed one of its four checks.** Large patches were found 60% of the time, against a minimum of 70%.
- **Real dashcam photos.** On 14 photos from a South African pothole dataset, the pipeline found 10 of 44 marked potholes. This was checked by hand.
- **A second fine-tune on hand-labeled nuScenes tiles** was never completed. Its trial run failed the D10 recall guard set before the run, and the full cross-validation was not run (commit `9359c1e`). The owner's notes, which are not committed, add that a control run with no new tiles also failed that guard, so the guard could not tell the new tiles' effect from the drift of extra training. The tool is in [archive/](archive/README.md).

## Limits

- **Small, clustered data.** nuScenes mini has 10 scenes (404 front-camera frames). Night driving and one Singapore district are the same scenes, so "night" cannot be told apart from "that place".
- **Painted markings** (crosswalks, lane dashes, arrows) are the most common false alarm. They read as transverse cracks.
- **Real-world recall is unknown.** The only real-photo check is the hand-run 10 of 44.
- **Severity comes from the damage type only.** It ignores size and depth.
- **Photos, not video.** There is no tracking over time and no live camera input.
- **Demo photos.** Of the 40 RDD2022 photos in the demo, 18 were in the classifier's training set and 2 in its validation set.
- **Labels.** The original `defect-detector` repo mapped the damage codes to the wrong names. The mapping above follows the RDD2022 paper and annotation files, and `tests/defects/test_label_mapping.py` pins it.

## Data, licenses and credits

- **nuScenes.** This project uses the nuScenes dataset by Motional ([nuscenes.org](https://www.nuscenes.org)) under CC BY-NC-SA 4.0 and the nuScenes Terms of Use. It is used for evaluation and for two local fine-tuning experiments. The numbers above that come from nuScenes fall under the same terms. No nuScenes images and no nuScenes-trained weights leave the owner's machine. This project is not affiliated with or endorsed by Motional.
- **RDD2022.** The classifier was trained and tested on all five RDD2022 countries, including the US subset, which is Google Street View imagery. For the shipped model's fold, US photos were 2,895 of 19,358 training photos, 349 of 2,151 validation photos and 742 of 4,745 sealed-test photos (counted from the local `splits.json`, whose SHA-256 is recorded in `eval/test_split_protocol.json`). US photos are excluded only from the demo photo set and from the pasted-patch test. Google's terms for those photos have not been checked, so the classifier weights are kept private. RDD2022's own sources disagree on its license, so the strictest reading is used: non-commercial, with attribution and share-alike.
- **Stellenbosch pothole photos** (Nienaber, Kroon and Booysen, Stellenbosch University): CC0 according to the Kaggle and Dataset Ninja listings, which is not verified at the authors' page. The owner states that the authors allow non-commercial use, so the photos are used for non-commercial purposes only.
- **Models.** The COCO detector (torchvision), the comma10k road model, OpenCLIP, and ImageNet pretraining via timm. The app's `/credits` page lists each one.

Several licenses are unverified, the owner's open decisions are listed, and none of this is legal advice. Details are in [docs/DATA_AND_LICENSES.md](docs/DATA_AND_LICENSES.md).

## How this was built

AI coding assistants (Claude Code and Codex) wrote code, tests and documentation for this project from written briefs, and reviewed each other's pull requests. The rules they worked under are in [AGENTS.md](AGENTS.md) and [CLAUDE.md](CLAUDE.md). Their briefs, prompt history and review reports are kept in [docs/archive/](docs/archive/README.md). In December 2026, Claude Code audited the project's claims and made the corrections the owner approved; that audit is not the independent review that [docs/RELEASE_REVIEW.md](docs/RELEASE_REVIEW.md) requires. Commit messages do not always name the assistant that wrote a change, so this section is the record of AI assistance. Decisions recorded as the owner's are marked as such where they appear, for example in [docs/DATA_AND_LICENSES.md](docs/DATA_AND_LICENSES.md), [docs/ROADMAP.md](docs/ROADMAP.md) and [ADR 0015](docs/adr/0015-detector-finetune.md).

## Try it

Run the tests and the API in **demo mode**, which needs no models or data. Demo mode returns fixed sample answers instead of running any model, and the web app labels it with a banner:

```
pip install -r requirements-dev.lock && pip install --no-deps -e .
python -m pytest
uvicorn api.main:app --port 8000      # then open http://localhost:8000/docs
cd web && npm ci && npm run dev       # needs Node 22 or newer; open http://localhost:3000
```

To run the real models, the weights must be on disk first. Set `USE_STUBS=0` and `DEFECT_CHECKPOINT`, then run `python -m tools.smoke_analyze`, or use Docker (`docker/compose.real.yml` describes the mounts):

```
docker compose -f docker/docker-compose.yml -f docker/compose.real.yml up -d --build api
```

A hosted demo (a Hugging Face Space with Qdrant Cloud) exists. It stays private until someone who did not build it completes the release review in [docs/RELEASE_REVIEW.md](docs/RELEASE_REVIEW.md) ([docs/DEPLOY.md](docs/DEPLOY.md) explains the setup). All commands are in [AGENTS.md](AGENTS.md) section 4.

## More documentation

| Document | What it is |
|---|---|
| [docs/EVALUATION.md](docs/EVALUATION.md) | How each evaluation works, its metrics and caveats |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Data flow, the `HazardRecord` format, the API |
| [docs/DATA_AND_LICENSES.md](docs/DATA_AND_LICENSES.md) | Datasets, models, licenses, open owner decisions |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Every finished task with its result, and what is open |
| [docs/adr/](docs/adr/0000-template.md) | Decision records: why each choice was made |
| [docs/GLOSSARY.md](docs/GLOSSARY.md) | Every term in one place |
| [AGENTS.md](AGENTS.md), [CLAUDE.md](CLAUDE.md), [CONTRIBUTING.md](CONTRIBUTING.md) | Rules for contributors and coding agents |
| [docs/archive/](docs/archive/README.md), [archive/](archive/README.md) | Retired planning records and experiment tools |

## License

MIT, recorded as the default rather than a final owner decision. Datasets and models have their own terms: see [docs/DATA_AND_LICENSES.md](docs/DATA_AND_LICENSES.md).
