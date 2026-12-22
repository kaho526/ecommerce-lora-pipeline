# HANDOFF.md — Living LLM Context & Session State

> **Purpose**: Single source of truth for any LLM agent or developer resuming work on `ecommerce-lora-pipeline`. Keep concise, accurate, and updated after meaningful changes.

## Current Snapshot
- **Last Updated**: 2026-12-22 (MVP v2 shipped)
- **GitHub Repository**: `https://github.com/kaho526/ecommerce-lora-pipeline` (Public — **code & docs only**)
- **1-Click Google Colab URL**: `https://colab.research.google.com/github/kaho526/ecommerce-lora-pipeline/blob/main/ecommerce_lora_pipeline.ipynb`
- **Persistent Brain & Plan**: [`brain/index.md`](./brain/index.md) | [`brain/plans/01-lora-v2/overview.md`](./brain/plans/01-lora-v2/overview.md) (MVP slice shipped; optional `rembg` & checkpoint contact sheet deferred until first live Colab run)
- **Execution Target**: Google Colab (`L4 GPU` 22.5 GB VRAM or `A100 GPU` 40/80 GB VRAM) — local Mac memory/disk usage stays ~0 MB.
- **Notebook Source of Truth**: [`scripts/build_notebook.py`](./scripts/build_notebook.py) compiles [`ecommerce_lora_pipeline.ipynb`](./ecommerce_lora_pipeline.ipynb) (enforced via `--check` in `scripts/verify.py` and `.git/hooks/pre-commit`).

## Architecture & Pipeline Stages (`ecommerce_lora_pipeline.ipynb`)
1. **Step 0 — GPU Check, CJK Fonts, HEIF & HF Auth**: Checks `nvidia-smi`, installs `fonts-noto-cjk` (via `apt-get` on Colab) + `pillow-heif` + `diffusers` stack, enables `HF_HUB_ENABLE_HF_TRANSFER=1` & `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, authenticates `HF_TOKEN`, and verifies gated access to `black-forest-labs/FLUX.1-dev`.
2. **Step 1 — Google Drive Integration**: Mounts `/content/drive`, registers `pillow_heif` opener (`.heic` / `.heif` supported alongside `.jpg` / `.png` / `.webp`), and creates `/MyDrive/AI_Studio/{project_name}/{raw_photos, lora_weights, outputs}`.
3. **Step 2 — Auto-Captioning & Prep**: Fixes EXIF orientation, composites RGBA onto white, resizes 5–15 raw images up to `1024px` (`fit_longest_edge` default for FLUX aspect bucketing), captions via `Salesforce/blip-image-captioning-large`, stages locally on `/content/datasets/{project_name}` + mirrors to Drive `prepared_dataset/`, then purges BLIP from VRAM.
4. **Step 3 — FLUX.1-dev LoRA Training (`ostris/ai-toolkit`)**: Dynamically configures `batch_size=2` (A100 >=38GB) or `batch_size=1` (L4 ~24GB) with `quantize: true`, `adamw8bit`, `bf16`, `gradient_checkpointing: true`, `cache_latents_to_disk: true`, Rank `16`, `800` steps (~15–25 mins), saving `.safetensors` directly to Google Drive `lora_weights/`.
5. **Step 4 — Batch Commercial Scene Generation (`diffusers`)**: Resolves newest `.safetensors` strictly by `st_mtime` via `resolve_latest_lora()`, supports `ASPECT_PRESETS` (`1:1 Square 1024x1024`, `4:5 IG Feed 896x1152`, `9:16 Reels/Stories 768x1344`), attaches LoRA *before* `enable_model_cpu_offload()` on L4 (or `.to("cuda")` on A100), and renders 10 shots across 4 scenes + `generation_manifest.json`.
5b. **Step 4.2 — Model Showcase (apparel)**: Colab dropdowns `MODEL_PICK` (`MODEL_PRESETS`, 7 presets + Custom), `SETTING_PICK` (`SETTING_PRESETS`), `RENDER_*` pose checkboxes (`POSE_PRESETS`), shared `MODEL_SEED` for a consistent look across poses. Writes to `outputs/model_shots/{model}_{stamp}/` with `model_manifest.json` + `*_pose_strip.png`; never touches `latest_manifest.json`. `verify.py` asserts every dropdown's options equal its registry keys.
6. **Step 5 — Client Pitch Helper & Delivery Bundle (`Pillow` + `ZIP`)**: Resolves CJK fonts (`CJK_FONT_CANDIDATES`: `NotoSansCJK` on Colab, `PingFang` / `Hiragino` on macOS) for crisp Traditional Chinese headers, preserves target aspect ratio (`tile_w x tile_h`), renders `client_pitch_hero_pair.png` + `client_pitch_comparison_grid.png`, and packages `client_delivery_{project_name}.zip`.
7. **Step 6 — Optional Colab Gradio Web UI**: Interactive Gradio Studio UI on Colab's GPU using the same `resolve_latest_lora()` and `ASPECT_PRESETS` registry at 0 MB local RAM cost.
8. **Step 7 — Open-Source Image-to-Video Commercial Clip (`diffusers` I2V)**: Animates locked first-frame renders from Step 4.2 (`model_shots/`, ignoring `*_pose_strip.png`), Step 4.1 (`outputs/`), or a custom Drive image into 3–5s `.mp4` clips in `outputs/video_clips/`. Supports `Wan-AI/Wan2.1-I2V-14B-480P-Diffusers` (`float32` `AutoencoderKLWan` + `CLIPVisionModel`, `bfloat16` transformer, `4k+1` frames @ 16 FPS, `enable_model_cpu_offload()` + VAE tiling) and `Lightricks/LTX-Video` (`8k+1` frames @ 24 FPS, mod-32 spatial bounds).

## Hard Invariants (Do Not Break)
- **Builder Sync**: Edit [`scripts/build_notebook.py`](./scripts/build_notebook.py) and run `python3 scripts/build_notebook.py` rather than hand-editing `ecommerce_lora_pipeline.ipynb`.
- **Privacy Boundary**: Never track or commit personal/client photos (`*.jpg`, `*.png`, `*.webp`, `*.heic`), `.safetensors` weights, `.zip` bundles, or tokens. Local project assets belong in `./projects/{project_name}/` (git-ignored) and Google Drive `/MyDrive/AI_Studio/{project_name}/`.
- **VRAM & Checkpoint Ordering**:
  - Always `del blip_model; gc.collect(); torch.cuda.empty_cache()` at the end of Step 2 before launching `ostris/ai-toolkit` in Step 3.
  - Always call `pipe.load_lora_weights(...)` **before** `pipe.enable_model_cpu_offload()` in Steps 4 and 6.
  - Always resolve default `.safetensors` by modification timestamp (`st_mtime`) rather than preferring an un-suffixed top-level filename.

## Verification Command
Before committing any change, run:
```bash
python3 scripts/build_notebook.py && python3 scripts/verify.py
```

## Remaining Post-MVP Backlog
- [ ] Optional pre-training `rembg` foreground isolation toggle (`ISOLATE_BACKGROUND`) after testing transparent vs opaque products on first live Colab run.
- [ ] Optional Step 3.3 checkpoint contact sheet (`400 / 600 / 800` steps) + `experiment_history.csv` auto-logger.
- [ ] Optional packaging micro-typography / logo alignment helper (`02-label-compositor`).
