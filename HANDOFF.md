# HANDOFF.md — Living LLM Context & Session State

> **Purpose**: Single source of truth for any LLM agent or developer resuming work on `ecommerce-lora-pipeline`. Keep concise, accurate, and updated after meaningful changes.

## Current Snapshot
- **Last Updated**: 2026-12-22
- **GitHub Repository**: `https://github.com/kaho526/ecommerce-lora-pipeline` (Public — **code & docs only**)
- **Execution Target**: Google Colab (`L4 GPU` 22.5 GB VRAM or `A100 GPU` 40/80 GB VRAM) — chosen intentionally so local Mac memory/disk usage stays ~0 MB.
- **Primary Deliverable**: [`ecommerce_lora_pipeline.ipynb`](./ecommerce_lora_pipeline.ipynb) + Traditional Chinese [`README.md`](./README.md).

## Architecture & Pipeline Stages (`ecommerce_lora_pipeline.ipynb`)
1. **Step 0 — GPU Check, Dependencies & HF Auth**: Checks `nvidia-smi`, enables `HF_HUB_ENABLE_HF_TRANSFER=1` & `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, authenticates `HF_TOKEN` (Colab Secrets -> `getpass` fallback), and verifies gated license access to `black-forest-labs/FLUX.1-dev`.
2. **Step 1 — Google Drive Integration**: Mounts `/content/drive` and creates `/MyDrive/AI_Studio/{project_name}/{raw_photos, lora_weights, outputs}` while keeping `raw_photos/` untouched as pristine originals.
3. **Step 2 — Auto-Captioning & Prep**: Fixes EXIF orientation, composites RGBA onto white, resizes 5–15 raw images up to `1024px` (`fit_longest_edge` default for FLUX aspect bucketing), captions via `Salesforce/blip-image-captioning-large` (`{TRIGGER_WORD}, {PRODUCT_CATEGORY}, {blip_desc}`), stages locally on `/content/datasets/{project_name}` + mirrors to Drive `prepared_dataset/`, then purges BLIP from VRAM.
4. **Step 3 — FLUX.1-dev LoRA Training (`ostris/ai-toolkit`)**: Clones `ostris/ai-toolkit` + submodules, dynamically configures `batch_size=2` (A100 >=38GB) or `batch_size=1` (L4 ~24GB) with `quantize: true`, `adamw8bit`, `bf16`, `gradient_checkpointing: true`, `cache_latents_to_disk: true`, Rank `16`, `800` steps (~15–25 mins), saving `.safetensors` directly to Google Drive `lora_weights/`.
5. **Step 4 — Batch Commercial Scene Generation (`diffusers`)**: Loads `FluxPipeline` (`bfloat16`), attaches trained LoRA (`load_lora_weights` *before* `enable_model_cpu_offload()` on L4, or `.to("cuda")` on A100), and renders 10 shots across 4 scenes (*Minimalist Studio*, *Warm Sunlight Wooden Table*, *Marble Luxury Podium*, *Outdoor Lifestyle*) + `generation_manifest.json`.
6. **Step 5 — Client Pitch Helper (`Pillow`)**: Stitches `client_pitch_hero_pair.png` (1x2 split card) and `client_pitch_comparison_grid.png` (4-scene lookbook comparing `BEFORE | Raw Phone Photo` vs `AFTER | AI Studio`).
7. **Step 6 — Optional Colab Gradio Web UI**: Launches an interactive Gradio Studio UI directly on Colab's GPU (`.gradio.live` link) for ad-hoc custom prompt generation at 0 MB local RAM cost.

## Hard Invariants (Do Not Break)
- **Privacy Boundary**: Never track or commit personal/client photos (`*.jpg`, `*.png`, `*.webp`), `.safetensors` weights, or tokens. Local project assets belong in `./projects/{project_name}/` (git-ignored) and Google Drive `/MyDrive/AI_Studio/{project_name}/`.
- **VRAM Ordering**:
  - Always `del blip_model; gc.collect(); torch.cuda.empty_cache()` at the end of Step 2 before launching `ostris/ai-toolkit` in Step 3.
  - Always call `pipe.load_lora_weights(...)` **before** `pipe.enable_model_cpu_offload()` in Step 4 to avoid `accelerate` offload hook device mismatches.
- **Caption Model Stability**: Prefer `Salesforce/blip-image-captioning-large` (native `transformers`) over `trust_remote_code` Florence-2 checkpoints that break across `transformers` minor upgrades in Colab.

## Verification Command
Before committing any change, run:
```bash
python3 scripts/verify.py
```

## Next High-Leverage Ideas / Backlog
- [ ] Optional background-removal + pixel-exact logo composite helper (Step 5B) for products with dense micro-typography (ingredient labels / regulatory text) using `rembg` or OpenCV homography alignment.
- [ ] Multi-aspect social export presets in Step 4 (`1024x1024` Instagram Square, `896x1152` 4:5 Feed, `768x1344` 9:16 Reels/Stories).
- [ ] Automated hyperparameter log exporter appending training run metrics directly to `/MyDrive/AI_Studio/experiment_history.csv`.
