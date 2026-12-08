Purpose: known failure modes of av-road-hazard, their causes and the known fixes.

# Runbook

The pipeline, search, answers, website and Docker images are implemented (see [ROADMAP.md](ROADMAP.md)). The older entries below were written before that, from the source repos' experience and the environment facts; where a fix still says "to be completed when implemented", no tested fix has been written down.

## CUDA mismatch

Cause: PyTorch wheel, container base image, and driver do not match. 50-series GPUs (RTX 5080) need CUDA 12.8 and PyTorch CUDA 12.8 wheels; the Docker base image should be on the CUDA 12.8 line (e.g. `nvidia/cuda:12.8.x-cudnn-runtime-ubuntu22.04`, exact tag UNVERIFIED). Fix: to be completed when implemented.

## Qdrant down

Cause: container not running (local) or wrong `QDRANT_URL` / `QDRANT_API_KEY` (cloud). `/health` reports Qdrant connectivity. Fix: to be completed when implemented.

## Ollama model not pulled

Cause: the model named in `OLLAMA_MODEL` (default `llama3.2`) is not present on the Ollama host (`OLLAMA_HOST`, default `http://localhost:11434`). The source tool degrades gracefully: reports show "Report unavailable: <error>" while classification still completes. Fix: to be completed when implemented.

## Out of memory (OOM)

Cause: an 11B vision model needs roughly 8-12 GB VRAM at 4-bit (UNVERIFIED), competing with detector and classifier on a 16 GB GPU; or batching tiles too large. Mitigations known from the plan: run the LLM only when needed, skip LLM generation during bulk indexing. Fix: to be completed when implemented.

## Docker GPU not visible on macOS

Cause: Docker on macOS cannot use the Apple GPU or an NVIDIA GPU; containers run CPU-only. Run natively to use PyTorch MPS, or train on the NVIDIA machine. Not a bug.

## Hosted Space stops at start with "set USE_STUBS"

Cause: `USE_STUBS` is not set to `0` or `1`. Since 2026-12-07 `docker/space/start.sh` refuses to start without an explicit choice, so a Space can never serve demo answers where real ones were expected. Fix: set `USE_STUBS=0` for the real models (with the classifier settings in [DEPLOY.md](DEPLOY.md)) or `USE_STUBS=1` for demo mode, where the site shows a demo-mode banner.

## Road-mask model weights missing or failing verification

Cause: the comma10k U-Net weights were not fetched into `<checkpoint dir>/road_mask/comma10k_unet`, or a file (`config.json` or `model.safetensors`) has a SHA-256 that differs from the value pinned in `defects/road_crop.py`. Fix: run `python -m tools.fetch_road_model`. Never edit the pinned hashes to make a mismatch pass. Never replace the file by hand. The model loads from safetensors only, never pickle. See [ADR 0013](adr/0013-road-mask-model.md).

## Object detector unavailable (503 from /analyze)

Cause: with stubs off, the COCO detector weights were not fetched into `<checkpoint dir>/detector`, a file has a SHA-256 that differs from the value pinned in `perception/detector.py`, or the `ml` packages are missing. The API answers 503 `object detector unavailable`; the reason is in the log (`object detector unavailable: ...`). Fix: run `python -m tools.fetch_detector --model NAME` (NAME is `perception.model` in `configs/default.yaml`). Never edit the pinned hashes to make a mismatch pass, and never replace the file by hand. The model loads from safetensors only. See [ADR 0014](adr/0014-object-detector.md).

## Other known source-repo behaviors

- Missing EfficientNet checkpoint raises `RuntimeError`.
- `ROIAlign` non-determinism: results reproduce only on the same hardware and library versions.

Debug playbook: ENGINEERING.md section 4.
