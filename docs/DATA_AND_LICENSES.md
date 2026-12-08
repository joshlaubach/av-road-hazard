Purpose: datasets used or considered for av-road-hazard, their license status, and what may ship where.

# Data and licenses

## NOTICE

Third-party datasets (nuScenes, RDD2022, MVTec AD) have their own terms and are not covered by this repo's MIT license. Datasets and weights are never committed.

## Dataset table

| Dataset | Use | License status | Local | Hosted | Repo |
|---|---|---|---|---|---|
| nuScenes (v1.0-mini first, then v1.0-full) | Detector training, evaluation, retrieval queries | Terms of Use read by the owner on 2026-10-26: CC BY-NC-SA 4.0 plus extra terms (non-commercial, attribution, share-alike). Data derived from the datasets, including tables and charts, is under the same terms. Whether a portfolio project counts as non-commercial, and how the terms apply to a model trained on the data, are not settled | Yes | No images (project policy). Derived numbers and charts are allowed under the same terms, with attribution and no suggestion that Motional endorses the project | No |
| RDD2022 | Defect classifier training, validation and the sealed test (all five countries, including the US subset); synthetic paste patches (non-US); hosted corpus samples (non-US) | Sources disagree (checked 2026-10-26): the figshare page names no licence, the GitHub README says CC BY-SA 4.0, the paper names none. Working rule is the most restrictive reading: non-commercial, attribution, share-alike for derivatives. Author approval not confirmed; owner assumption (2026-11-03). No author replies are stored in the repo | Yes | Used on the owner's assumption (not a verified licence): non-US samples only, with attribution, non-commercial. The owner's own photos are the default | No images (the repo is MIT; share-alike would not fit) |
| Stellenbosch pothole images (Road Pothole Images for Pothole Detection, Stellenbosch University, 2015; S. Nienaber, R. S. Kroon, M. J. Booysen) | 20 photos in the hosted demo corpus; test fixtures; display images for the web examples | CC0 1.0 per the Kaggle and Dataset Ninja listings. NOT verified at the authors' own page. Owner's statement (2026-12-07): the authors allow non-commercial use; no written reply is stored | Yes (full-size photos made by `tools/prepare_stellenbosch.py` into `data/stellenbosch/`) | Yes: the 20 photos in the demo corpus (`configs/corpus_manifest.json`), credited on the page | Yes: 20 shrunk fixtures under `tests/fixtures/stellenbosch/` (source and changes in `SOURCE.json`) and `web/public/examples/stellenbosch-*/display.jpg` |
| MVTec AD | Dropped from v1 | Not assessed; about 5 GB | No | No | No |
| comma10k U-Net weights and comma10k training data | Road mask model (ADR 0013) | Verified: smp code MIT; weights MIT (HF model card); comma10k data MIT (GitHub README). UNVERIFIED: encoder ImageNet pre-training provenance; timm licence (Apache-2.0, from memory); third-party image rights beyond the MIT statement. Counsel review open | Weights fetched by `tools/fetch_road_model.py` into `<checkpoint dir>/road_mask/comma10k_unet`; no images | No images or weights hosted by this repo | No: weights and images never committed; SHA-256 pinned in `defects/road_crop.py` |
| torchvision COCO detector weights (Faster R-CNN ResNet50 FPN v2, MobileNetV3 FPN) | Object detector (ADR 0014) | BSD-3 torchvision code; weights trained on COCO. Terms of the COCO training data not verified by counsel | Weights fetched by `tools/fetch_detector.py` into `<checkpoint dir>/detector`; no images | No images or weights hosted by this repo | No: weights and images never committed; SHA-256 pinned in `perception/detector.py` |
| OpenCLIP ViT-B-32 weights (`laion2b_s34b_b79k`) | Photo and text embeddings for search (ADR 0017) | `open_clip_torch` code MIT (package metadata, checked 2026-12-07). The weights were trained on LAION-2B; the terms of the weights and of LAION-2B are not verified | Fetched by `open_clip_torch` on first use; no revision pin and no file hash | Fetched at start on the Space | No |
| ImageNet-pretrained EfficientNet-B4 (`timm`) | Starting weights of the damage classifier | `timm` code Apache-2.0 (package metadata, checked 2026-12-07). The terms that ImageNet places on weights trained from it are not verified | Fetched by `timm` when training | Only inside the private classifier | No |

## Per-dataset facts and policy

- **nuScenes.** Terms of Use (last updated 2021-11-16) read by the owner on 2026-10-26. The datasets are CC BY-NC-SA 4.0 plus the Dataset Terms, which win on conflict. In short: non-commercial only; attribution; share-alike for adapted material; "any data derived from the Datasets, which may appear in any format such as tables and charts" is subject to the same terms; no implying that Motional sponsors or endorses the project, and no use of its name or logo; the user is responsible for privacy and other law when publishing; an indemnification clause. "Commercial" covers any activity with the expectation of generating revenue now or in the future, in academia or industry. The terms say nothing about models trained on the data; "derived data" is broad, so weights fine-tuned on nuScenes should be treated as under the same terms. Policy: nuScenes images stay local (a project choice, stricter than the terms; also privacy); no weights or derived datasets are committed to the repo; the README states that the project uses nuScenes and is not affiliated with Motional. No written confirmation from Motional is on file, so the questions below stay open. Until 2026-12-07, ADR 0015 said that Motional had confirmed them; that sentence was corrected. Still UNVERIFIED: whether using the project in a job search is non-commercial, and whether a public demo may serve a model fine-tuned on nuScenes. The terms invite questions at nuScenes@motional.com. Owner's statement (2026-12-07): Motional allows its images to be used for non-commercial purposes. No written reply is stored, so the two questions above stay open. <!-- F:L-01 -->
- **RDD2022.** Checked 2026-10-26: the [figshare record](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547) page names no licence (an earlier API lookup showed CC BY 4.0, which the page does not confirm); the [GitHub README](https://github.com/sekilab/RoadDamageDetector) says CC BY-SA 4.0 in its general licence section; the [paper](https://arxiv.org/pdf/2209.08538) names none and points to GitHub. The Mendeley record that says CC BY-NC 3.0 is for RDD2020, not RDD2022. Policy: use the most restrictive reading (non-commercial, attribution, share-alike for derivatives). Author approval is NOT confirmed. On 2026-10-27 the owner made a statement that the RDD2022 authors and the Stellenbosch authors had approved non-commercial use, but no replies are stored in the repo and nothing confirms it; the accurate record is the 2026-11-03 update below (an owner assumption, not a confirmed approval). The project is non-commercial. Keep any author replies if they arrive in writing. Non-US samples may be shown with attribution; the rule below still applies. The demo stays non-commercial and credits the authors. The US subset is Google Street View imagery, and Google's terms were not checked. It was used to train, validate and test the damage classifier. In the shipped model's fold (fold 0 of `splits.json`, the local file whose SHA-256 is recorded in `eval/test_split_protocol.json`; recounted 2026-12-07 from image names starting with `United_States`) the US subset makes up 2,895 of 19,358 training images, 349 of 2,151 validation images and 819 of 5,378 held-out images. It also makes up 742 of the 4,745 sealed-test images. It is kept out of the hosted demo photos and the paste-test patches, and nothing else. Until 2026-12-07 this file and the README said the US subset was never used; that was wrong and is corrected here. The comment "United_States is never used" in `configs/eval_fusion.yaml` covers only the paste-test patches. That file is left byte-for-byte unchanged because its SHA-256 is recorded in `eval/results.json`. The classifier weights are derived from these images, so they stay private. Before any public use of the classifier, the owner must choose one of three options: retrain without the US subset, check Google's terms, or keep the classifier private. No RDD2022 images are committed to this repo. Update 2026-11-03: the owner will not wait for replies and will assume that the RDD2022 and Stellenbosch authors approve all non-commercial use unless they say otherwise. This is the owner's assumption, not a verified licence: nothing here was confirmed by the authors, and the sources above still disagree. It covers non-commercial use only; attribution and the share-alike reading still apply, and the US subset still stays out. If an author objects, remove their images from the hosted demo. Still UNVERIFIED: the replies (none stored here), and the US-subset terms (Google) were not checked. <!-- F:L-02 -->
- **MVTec AD.** Dropped from v1. It was the only reason for Kaggle in defect-detector (about 5 GB). <!-- F:L-04 -->
- **comma10k U-Net weights and comma10k training data.** Used for the road mask ([ADR 0013](adr/0013-road-mask-model.md)). Source: Hugging Face `commaai/comma10k-segnet` at revision `b642c614eb0737fe7befa229f47fbd0245033038` (files `config.json` and `model.safetensors`, 38,502,740 bytes), SHA-256 pinned in `defects/road_crop.py`. Loaded with safetensors only, never pickle.
- **torchvision COCO detector weights.** Used for the object detector ([ADR 0014](adr/0014-object-detector.md)), zero-shot. Source: `download.pytorch.org`, SHA-256 of the published `.pth` and of the converted safetensors file pinned in `perception/detector.py`. Loaded from safetensors only.
  - Verified: smp code MIT (package metadata); weights MIT (Hugging Face model card header `license: mit`); comma10k training data MIT (its GitHub README: "MIT license, no academic only restrictions").
  - UNVERIFIED: provenance and licence of the encoder's ImageNet pre-training (the model card does not say); the timm licence (Apache-2.0, from memory); whether comma10k images carry third-party rights beyond the MIT statement.
  - This repo hosts no images and no weights. Weights are fetched locally by `tools/fetch_road_model.py` and never committed.
  - Legal review of this licence chain is open (see [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md)).

## Hosted corpus

Alternative datasets for the hosted corpus were searched and none had a verifiable license. Options left: the maintainer's own photos (no license risk), plus non-US RDD2022 samples (non-commercial, with attribution; author approval not confirmed; owner assumption (2026-11-03)). Decision on the licence side, 2026-11-03: the owner proceeds without waiting for replies, on the assumption stated under RDD2022 above, so non-US RDD2022 samples may be used in the non-commercial demo with attribution. Corpus decided 2026-11-03 (open question 10): both: the 40 non-US RDD2022 demo images (Czech Republic, India, Japan, Norway) plus the 20 Stellenbosch photos, with each author credited on the page, the demo stated as non-commercial, and the corpus kept as a data file so one source can be removed without a code change; the owner's own photos are optional. See [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md). <!-- F:L-06 -->

## Hosted model weights

Decision, 2026-11-03 (owner): the hosted demo uses the public COCO detector (not the nuScenes fine-tuned 8-class one), the public comma10k road model and the public OpenCLIP weights, fetched at start from their original sources. The detector and road model are checked against a pinned SHA-256 (`tools/fetch_detector.py`, `tools/fetch_road_model.py`); OpenCLIP is fetched by `open_clip_torch` 3.3.0 (`rag/embed.py`) and has no file hash or revision pin of its own. Only the tile classifier, trained here on RDD2022, is hosted by the owner, in a private Hugging Face model repo, fetched with `tools/fetch_classifier.py` against the hashes in `configs/hosted_classifier.json`. No nuScenes-derived weights are hosted. The owner accepts open items D1 (COCO terms), R1 (road-model licence chain) and R2 (encoder pre-training provenance) as assumptions for this non-commercial demo; they are not verified, and counsel should look before any wider use. The classifier falls under the same non-commercial assumption as the RDD2022 images. It was also trained on the US subset, whose Google terms are unchecked (see RDD2022 above), so its model repo must stay private. Whether a portfolio project counts as non-commercial, and whether a model fine-tuned on nuScenes may be served, are not confirmed: no written reply from Motional is on file. ADR 0015 said otherwise until 2026-12-07 and was corrected. The fine-tuned detector stays out of the hosted demo.

## What each license covers

- **Code.** The MIT license of this repo covers only the code written here. It grants nothing for datasets or weights.
- **Datasets.** Each dataset keeps its own terms (tables above). No dataset images are committed apart from credited Stellenbosch photos: the 20 test fixtures and the 2 web example images. The old README banner `docs/images/hero.png`, which also used one, was removed on 2026-12-07 (owner decision) and stays in git history.
- **Trained weights.** A model trained on a dataset is treated as carrying that dataset's terms:
  - nuScenes: "derived data".
  - RDD2022: the strictest reading.
  - The US subset: Google's terms, unchecked.
  - Upstream pretraining (ImageNet, COCO, LAION-2B): not verified.

  No weights are committed, and the damage classifier stays private.
- **Derived outputs.** This covers numbers, tables, charts and screenshots.
  - nuScenes-derived numbers and charts carry the nuScenes terms: non-commercial, attribution, share-alike, and no suggestion of endorsement.
  - A screenshot that shows a dataset photo carries that photo's terms.
  - A personal website or a job search is not automatically non-commercial. The nuScenes terms count activity "with the expectation of generating revenue now or in the future".

## Open owner decisions

1. Motional: the owner states (2026-12-07) that Motional allows non-commercial use of its images; no written reply is stored. Still open: whether a career website or a public demo counts as non-commercial under the nuScenes terms, which count activity "with the expectation of generating revenue now or in the future". Until the owner records an answer, treat it as no.
2. The US subset, before any public use of the classifier: retrain without it, check Google's terms, or keep the classifier private.
3. RDD2022: store any author reply. Stellenbosch: the owner states (2026-12-07) that the authors allow non-commercial use; store the reply if it is in writing.
4. OpenCLIP: pin a revision and a file hash before a public release.
5. Whether to publish nuScenes-derived results and figures on a personal website.

## Hosted demo data model

Upload-your-own-image analysis. The hosted RAG searches the hosted corpus (open: non-US RDD2022 samples, the owner's own photos, or both) and session uploads. nuScenes-derived numbers, text and charts may be shown under the nuScenes terms (non-commercial, attribution); nuScenes images are not shown. <!-- F:L-07 -->

## Manifests

`data/MANIFEST.json` and `checkpoints/MANIFEST.json` record dataset versions and checkpoint hashes (SHA-256). They are tracked in git (via negation rules in `.gitignore`) while the files themselves are not. Download scripts verify hashes. The exact JSON shape is defined in Sprint 0. <!-- F:L-08 -->

## Uploaded images (hosted demo)

Validate type and size, decode safely, strip EXIF GPS, rate limit. <!-- F:L-09 -->

## Disk sizes

See [ENVIRONMENT.md](ENVIRONMENT.md): RDD2022 about 13.3 GB download / about 15 GB extracted; MVTec AD about 5 GB; nuScenes full hundreds of GB (UNVERIFIED).

## Verification status summary

| License | Status |
|---|---|
| nuScenes | Terms read 2026-10-26 (CC BY-NC-SA 4.0 plus extra terms); whether a portfolio counts as non-commercial and the treatment of fine-tuned weights are unverified; no written reply from Motional on file; owner's statement (2026-12-07): Motional allows non-commercial use of its images |
| RDD2022 | Partly verified: sources disagree; working rule is non-commercial, attribution, share-alike; the US subset (Google Street View, terms unchecked) was used for classifier training, validation and the sealed test, and is excluded only from the demo photos and paste patches; author approval not confirmed; owner assumption (2026-11-03): the owner proceeds on the assumption that the authors approve all non-commercial use unless they say otherwise (no replies stored; the owner's 2026-10-27 statement of approval is unconfirmed) |
| Stellenbosch pothole images | CC0 1.0 per the Kaggle and Dataset Ninja listings. NOT verified at the authors' own page. Owner's statement (2026-12-07): the authors allow non-commercial use; no written reply is stored; used for non-commercial purposes only |
| comma10k U-Net weights and data | Code, weights and data MIT (verified); encoder pre-training and timm unverified; counsel review open |
| torchvision COCO detector weights | BSD-3 code; COCO training-data terms not verified by counsel (OPEN_QUESTIONS D1) |
| OpenCLIP ViT-B-32 weights | open_clip code MIT; weights and LAION-2B terms unverified; no revision pin |
| ImageNet-pretrained EfficientNet-B4 | timm code Apache-2.0; ImageNet terms for derived weights unverified |
| Repo license (MIT) | Recommendation, not a decision |

## Manifest entry format (L-08, format only; code arrives with workstream G)

`data/MANIFEST.json` and `checkpoints/MANIFEST.json` are `{"schema_version": 1, "entries": [...]}`. Each entry: `path` (relative to the manifest's directory), `sha256`, `size_bytes`, `source` (dataset name, URL, or training run id), `version` (dataset version or git SHA of the producing code), `license` (or the literal `unverified`), and optional `retrieved` (ISO date). Download scripts write entries and verify hashes. <!-- F:L-08 -->
