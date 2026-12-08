Purpose: retired experiment tools, kept for reference; not part of the app or of the eval/results.json chain.

# Archive: retired experiment tools

These five tools ran finished experiments or one-time checks. They are not used by the app, the training chain or `tools/build_results.py`. They are excluded from linting, type checks and the test suite (`extend-exclude` in `pyproject.toml`, the mypy `files` list, and `testpaths`). They and their tests passed at commit `b8a684a`; to run one, check out that commit. The configs and tests that belonged to them are in `configs/` and `tests/` here.

| Tool | What it did | Where its outcome is recorded |
|------|-------------|-------------------------------|
| `tools/finetune_nuscenes.py` | Fine-tunes a copy of the chosen tile classifier on hand-labeled nuScenes tiles | commit 9359c1e: the trial run failed the D10 recall guard; the full cross-validation was not run |
| `tools/uncertain_tiles.py` | Picks the tiles the classifier is least sure about, as a blind batch for hand labeling | made the hand-labeled batch used by finetune_nuscenes |
| `tools/review_nuscenes.py` | Inspects a tile checkpoint's near-threshold scores on local nuScenes CAM_FRONT images | qualitative review of near-threshold nuScenes tiles (contact sheets kept locally) |
| `tools/label_check.py` | Per-code statistics and sample overlays for RDD2022 annotations | the RDD2022 label mapping (S-11), now pinned by tests/defects/test_label_mapping.py |
| `tools/box_sizes.py` | Reports how big defects are, in pixels, in each country (read-only) | exploratory per-country defect-size statistics |
