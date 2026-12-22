# LOG.md — Engineering Decisions & LoRA Experiment Log

Append-only chronological record of architectural decisions, bug preventions, and LoRA hyperparameter learnings. Read alongside [`HANDOFF.md`](./HANDOFF.md).

---

## 2026-12-22 — Initial Production Pipeline & Context Architecture
- **Decision (Compute Placement)**: Chose **Google Colab (L4 / A100)** + optional **in-Colab Gradio UI** instead of a local macOS web UI. Running `FLUX.1-dev` locally consumes ~24–32 GB+ RAM/VRAM and ~35 GB+ disk; keeping execution on Colab uses 0 MB locally while enabling 1-click launching from GitHub (`Open in Colab` badge) and `Save a copy in Drive`.
- **Decision (Privacy & Asset Split)**: Configured repository (`kaho526/ecommerce-lora-pipeline`) as a **public code-only** side project. Enforced `.gitignore` + `scripts/verify.py` leak audit so all personal/client photos and `.safetensors` weights stay strictly in Google Drive (`/MyDrive/AI_Studio/{project_name}/`) and local git-ignored `./projects/{project_name}/`.
- **Decision (Captioning Model)**: Selected `Salesforce/blip-image-captioning-large` over `Florence-2` with `trust_remote_code=True` because Colab updates `transformers` frequently and native BLIP avoids custom remote modeling code breakage while keeping caption latency under ~15 seconds for 15 images.
- **Decision (LoRA Hyperparameters for 15–25 Min Window)**:
  - `ostris/ai-toolkit` with `quantize: true` (8-bit base), `adamw8bit`, `bf16`, `gradient_checkpointing: true`, `cache_latents_to_disk: true`.
  - Default `800` steps, Rank `16` / Alpha `16`, `lr: 1e-4`, `resolution: [512, 768, 1024]`, intermediate validation sampling disabled by default (`ENABLE_VALIDATION_SAMPLES = False`) to save ~6 minutes and prevent L4 VRAM spikes.
  - Auto-scales `batch_size=2` on A100 (>=38 GB VRAM) and `batch_size=1` on L4 (~22.5 GB VRAM).
- **Decision (Engineering Rigor)**: Adopted `poteto` (`pstack` / `brainmaxxing` / `verification-skill-example`) patterns: `AGENTS.md`, `HANDOFF.md`, `LOG.md`, `.agents/skills/verify-pipeline/SKILL.md`, and `scripts/verify.py`.

## 2026-12-22 — MVP v2 Upgrade (Builder Lever, HEIC, mtime Resolver, CJK Pitch & Delivery ZIP)
- **Decision (Notebook Source of Truth)**: Checked in `scripts/build_notebook.py` with `--check` byte-sync validation wired into `scripts/verify.py` (5-stage suite, `~1.17s` runtime) so future edits modify structured Python rather than 1,200+ lines of raw `.ipynb` JSON.
- **Bug Fix (Checkpoint Resolution)**: Replaced `top_candidate.exists()` heuristic in Steps 4.1 and 6.1 with `resolve_latest_lora()` sorted by `(st_mtime, name)`, preventing older top-level `.safetensors` files from shadowing newer intermediate checkpoints from interrupted or resumed training runs.
- **Bug Fix (Traditional Chinese Pitch Typography)**: Added `fonts-noto-cjk` (`apt-get`) in Step 0.1 and `CJK_FONT_CANDIDATES` (`NotoSansCJK` / `PingFang` / `Hiragino`) in Step 5.1, verified via pixel-inequality unit test on distinct Chinese strings to prevent missing-glyph tofu boxes.
- **Feature (E-Commerce MVP Ergonomics)**: Added `pillow-heif` for native iPhone `.HEIC` / `.HEIF` uploads, `ASPECT_PRESETS` (`1024x1024` 1:1, `896x1152` 4:5, `768x1344` 9:16 — all multiples of 16), aspect-preserving pitch board tiles, and `client_delivery_{project_name}.zip` packaging (`FORBIDDEN_EXTENSIONS` updated to block `.zip` from Git commits).
- **Scope Deferral**: Deferred optional `rembg` pre-training background stripping and multi-checkpoint sweep cells until after the first real product run in Google Colab to keep MVP startup dependencies fast and avoid stripping refractions from transparent glass bottles prematurely.

## 2026-12-22 — Step 4.2 Model Showcase (apparel)
- **Feature**: Added Step 4.2 so apparel LoRAs can be worn by a picked model. Upgraded default `MODEL_PRESETS` to youthful high-fashion K-editorial female/male archetypes (ash-blonde glass-skin editorial chic, Seoul luxury menswear look, etc.) and `SETTING_PRESETS` to architectural brand-campaign sets (travertine flagship showroom, luminous frosted-glass halo studio, micro-cement gallery, Dosan boutique courtyard).
- **Decision (Consistency)**: One shared `MODEL_SEED` across poses gives a similar-looking person per run. True same-face identity (PuLID / IP-Adapter for FLUX) is deferred; it adds ~10 GB of weights and L4 VRAM pressure.
- **Lesson encoded**: Colab `#@param` dropdown lists are free text and silently drift from the dict they index. `verify.py` now asserts dropdown options == registry keys and that every pose has a `RENDER_*` checkbox (negative test with a casing typo fails as expected).

## 2026-12-22 — Step 7 Open-Source Image-to-Video (Wan 2.1 I2V 14B & LTX-Video 2B)
- **Feature**: Added Step 7 (`step7-video`) to animate locked first-frame renders from Step 4.2 (model lookbooks) or Step 4.1 (still-life scenes) into `.mp4` commercial Reels/Lookbook clips saved directly to Google Drive `outputs/video_clips/`.
- **Decision (Dual Open-Source Engines & Precision Invariants)**: Paired `Wan-AI/Wan2.1-I2V-14B-480P-Diffusers` (best human facial stability and garment drape; requires explicit `torch.float32` on `AutoencoderKLWan` and `CLIPVisionModel` plus `enable_model_cpu_offload()` + `vae.enable_tiling()` to avoid black frames and L4 OOM) with `Lightricks/LTX-Video` (fast 1–2 min preview on Colab L4).
- **Verification**: Encoded Step 7 dropdown-registry checks, Wan `4k+1` / LTX `8k+1` frame-count assertions, mod-16/mod-32 aspect-preserving resolution tests, `pose_strip` exclusion in `resolve_first_frame_image()`, `float32` Wan VAE invariant, and `.mp4`/`.mov` Git leak guards into `scripts/verify.py`.

---

## LoRA Experiment Benchmark Template (Copy per Tuning Insight)

> Record generalized hyperparameter lessons here (never include private client names or photos in this public file).

| Date | Product Archetype | Photos | GPU | Steps / Rank / LR | Best `lora_scale` | Key Takeaway |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `YYYY-MM-DD` | *e.g. Frosted glass serum bottle* | `10` | `Colab L4` | `800 / r16 / 1e-4` | `0.95` | *e.g. `fit_longest_edge` preserved tall dropper proportions better than square crop.* |
