# Plan 01-lora-v2 overview

> **MVP Status (2026-12-22)**: Shipped `PR-1` (`build-lever`), the `.HEIC` portion of `PR-2`, the `resolve_latest_lora` `st_mtime` fix of `PR-3`, and all of `PR-4` (`fonts-noto-cjk` + `1:1 / 4:5 / 9:16` presets + aspect-preserving pitch boards + `client_delivery_{project_name}.zip`) as a unified MVP release on `main`. Optional `rembg` foreground stripping (`PR-2b`) and Step 3.3 checkpoint sweep contact sheet (`PR-3b`) remain available as follow-ups after the first live Colab run.

## What changes

Upgrade `ecommerce_lora_pipeline.ipynb` from an initial prototype notebook into a maintainable, client-delivery pipeline across four stacked pull requests.

1. Move notebook generation into a tracked Python builder (`scripts/build_notebook.py`) verified for byte-level sync so future diffs edit Python instead of 1,158 lines of escaped JSON.
2. Harden raw smartphone inputs with iPhone `.HEIC` / `.HEIF` decoding (`pillow-heif`) and optional foreground isolation (`rembg`) so cluttered desk backgrounds do not bake into `TOK_PRODUCT`.
3. Fix the stale top-level `.safetensors` selection defect, log training runs to `experiment_history.csv`, and add a checkpoint contact sheet (`step 400 / 600 / 800`) to catch overfitting before batch generation.
4. Add Traditional Chinese CJK font rendering (`NotoSansCJK` / `PingFang`), multi-aspect e-commerce presets (`1:1`, `4:5`, `9:16`), aspect-preserving pitch grids, and a client delivery `.zip` bundle.

## Landing order and dependency graph

Landing order is `PR-1` -> `PR-2` -> `PR-3` -> `PR-4`.

```text
main
 └── PR-1 (build-lever: tracked notebook builder + sync check)
      └── PR-2 (input-hardening: HEIC decoding + optional rembg isolation) [review-gated]
           └── PR-3 (checkpoint-sweep: mtime fix + CSV log + step contact sheet) [review-gated]
                └── PR-4 (commercial-delivery: CJK fonts + 1:1/4:5/9:16 + client ZIP) [review-gated]
```

- `PR-1` branches directly from `main`. Touches `scripts/build_notebook.py`, `scripts/verify.py`, `HANDOFF.md`, `LOG.md`.
- `PR-2` waits for `PR-1`. Touches `scripts/build_notebook.py`, `ecommerce_lora_pipeline.ipynb`, `scripts/verify.py`, `README.md`.
- `PR-3` waits for `PR-2` (shares generated `ecommerce_lora_pipeline.ipynb`). Touches `scripts/build_notebook.py`, `ecommerce_lora_pipeline.ipynb`, `scripts/verify.py`, `LOG.md`.
- `PR-4` waits for `PR-3` (shares generated `ecommerce_lora_pipeline.ipynb` and Step 5 layout). Touches `scripts/build_notebook.py`, `ecommerce_lora_pipeline.ipynb`, `scripts/verify.py`, `README.md`, `HANDOFF.md`.

Measured trunk baseline before `PR-1` is `0.976s` for `python3 scripts/verify.py` on macOS local workspace.

---

## PR-1: Tracked notebook builder and byte-sync guard (`build-lever`)

- [ ] Depends on `main` (no prior PRs).
- [ ] Files edited: `scripts/build_notebook.py`, `scripts/verify.py`, `HANDOFF.md`, `LOG.md`.
- [ ] One change built: commit deterministic `scripts/build_notebook.py` (with `--check` dry-run mode) and call sync verification inside `scripts/verify.py` so manual `.ipynb` drift fails pre-commit.
- [ ] Result observed: running `python3 scripts/build_notebook.py` regenerates `ecommerce_lora_pipeline.ipynb` cleanly with zero uncommitted diff.
- [ ] Verification (unit): `python3 scripts/build_notebook.py --check` returns exit code `0` on clean tree and returns non-zero when a temporary whitespace mutation is injected into an `.ipynb` cell in `/tmp`.
- [ ] Verification (live): run `python3 scripts/build_notebook.py && python3 scripts/verify.py && git diff --exit-code ecommerce_lora_pipeline.ipynb`. Pass predicate is exit code `0` across all three commands and zero stdout from `git diff`.
- [ ] Verification (perf): metric is wall-clock execution time of `python3 scripts/verify.py` (including sync check), measured via `time.perf_counter()`. Trunk baseline is `0.976s`. Fail threshold is `> 2.000s`.

---

## PR-2: iPhone HEIC decoding and optional pre-training background isolation (`input-hardening`)

*Review-gated before merge (modifies Step 2.1 Colab form interaction).*

- [ ] Depends on `PR-1`.
- [ ] Files edited: `scripts/build_notebook.py`, `ecommerce_lora_pipeline.ipynb`, `scripts/verify.py`, `README.md`.
- [ ] One change built: add `pillow-heif` (`register_heif_opener()`) plus `.heic` / `.heif` extensions to `VALID_IMAGE_EXTS`, and add `ISOLATE_BACKGROUND` (`#@param {type:"boolean"}`, default `False`) using `rembg` onto studio white `#FFFFFF` with explicit ONNX session cleanup before Step 3.
- [ ] Result observed: iPhone `.HEIC` uploads in `raw_photos/` are counted and converted without manual conversion, and toggling `ISOLATE_BACKGROUND = True` strips background clutter into `LOCAL_DATASET_DIR` while leaving `raw_photos/` untouched.
- [ ] Verification (unit): `scripts/verify.py` asserts `{".heic", ".heif"}.issubset(VALID_IMAGE_EXTS)`, tests `preprocess_product_image()` on EXIF-rotated (`Orientation=6`) and RGBA inputs, tests foreground compositing with a mocked alpha cutter function, and checks VRAM/session cleanup order in `step2-caption`.
- [ ] Verification (live): execute Step 2 preprocessing logic in `/tmp` on 5 synthetic smartphone images (portrait EXIF-rotated JPEG, RGBA PNG, cluttered background RGB PNG) with `CAPTION_STYLE = "trigger + category_only"`. Pass predicate is 5 output `.png` files (`<= 1024px` longest edge, RGB mode) and 5 `.txt` files prefixed with `TOK_PRODUCT`, while SHA-256 hashes of `/tmp/raw_photos/*` remain unchanged.
- [ ] Verification (perf): metric is local `python3 scripts/verify.py` runtime via `time.perf_counter()`. Trunk baseline is `0.976s`. Fail threshold is `> 2.500s` locally (unproven on Colab GPU until live Colab run, where 10-photo prep fail threshold is `> 60.0s` on L4).

---

## PR-3: Timestamp-safe checkpoint resolver, CSV run logger, and overfit contact sheet (`checkpoint-sweep`)

*Review-gated before merge (adds Step 3.3 Colab cell interaction).*

- [ ] Depends on `PR-2`.
- [ ] Files edited: `scripts/build_notebook.py`, `ecommerce_lora_pipeline.ipynb`, `scripts/verify.py`, `LOG.md`.
- [ ] One change built: replace stale `top_candidate.exists()` check in Steps 4.1 and 6.1 with `resolve_latest_lora(lora_dir, custom_path)` sorted strictly by `st_mtime`, append completed Step 3.2 run metrics to `/MyDrive/AI_Studio/experiment_history.csv`, and add optional Cell `3.3` rendering one fixed-seed prompt across up to 3 saved step checkpoints into `checkpoint_sweep_grid.png`.
- [ ] Result observed: interrupted or resumed runs always load the newest `.safetensors` checkpoint, training timings accumulate in Drive CSV, and operators can inspect step 400 vs 600 vs 800 side by side before running the 10-shot batch.
- [ ] Verification (unit): `scripts/verify.py` creates an older `proj_flux_lora.safetensors` and a 50ms-newer `proj_flux_lora/proj_flux_lora_000000600.safetensors` in `/tmp` and asserts `resolve_latest_lora()` returns `proj_flux_lora_000000600.safetensors`.
- [ ] Verification (live): execute CSV logger and contact-sheet stitcher in `/tmp` with 3 synthetic checkpoint renders (`400`, `600`, `800` steps). Pass predicate is `experiment_history.csv` parses via `csv.DictReader` with expected columns (`timestamp`, `project`, `gpu`, `steps`, `rank`, `lr`, `elapsed_min`, `weights_path`) and `checkpoint_sweep_grid.png` opens via `PIL.Image.verify()` with width `> 1800px`.
- [ ] Verification (perf): metric is local `python3 scripts/verify.py` runtime via `time.perf_counter()`. Trunk baseline is `0.976s`. Fail threshold is `> 2.500s` locally (Colab L4 3-checkpoint 20-step sweep fail threshold is `> 180.0s`).

---

## PR-4: Traditional Chinese pitch typography, multi-aspect presets, and client ZIP bundle (`commercial-delivery`)

*Review-gated before merge (modifies Step 4.1, 5.1, and 6.1 Colab form controls).*

- [ ] Depends on `PR-3`.
- [ ] Files edited: `scripts/build_notebook.py`, `ecommerce_lora_pipeline.ipynb`, `scripts/verify.py`, `README.md`, `HANDOFF.md`.
- [ ] One change built: install `fonts-noto-cjk` in Step 0.1 and resolve CJK fonts (`NotoSansCJK-Bold.ttc`, `NotoSansCJKtc-Bold.otf`, macOS `PingFang.ttc` / `Hiragino Sans GB.ttc`) first in `load_font()`; replace separate width/height dropdowns with `ASPECT_PRESET` (`1:1 Square 1024x1024`, `4:5 Portrait 896x1152`, `9:16 Vertical 768x1344`); make Step 5 pitch tiles match the generated aspect ratio; and bundle renders + pitch boards + manifest into `client_delivery_{PROJECT_NAME}.zip`.
- [ ] Result observed: Traditional Chinese brand headers render crisp characters on pitch cards, outputs match Shopee/IG/Reels dimensions natively without stretched or square-clipped products, and clients receive one `.zip` file.
- [ ] Verification (unit): `scripts/verify.py` renders `"極簡護膚品牌提案"` and `"奢華大理石木桌光"` with Step 5 `load_font()` and asserts their pixel byte buffers differ (eliminating the proven missing-glyph tofu collapse), and asserts every `ASPECT_PRESET` dimension is divisible by `16`.
- [ ] Verification (live): execute Step 5.1 in `/tmp` using `4:5` (`896x1152`) synthetic batch images and `PITCH_BRAND_TITLE = "極簡護膚品牌 AI 商業棚拍提案"`. Pass predicate is `client_pitch_hero_pair.png` aspect ratio reflects `4:5` tiles, `client_delivery_verify_smoke_test.zip` exists, contains all batch images plus both pitch boards, and `zipfile.ZipFile.testzip()` returns `None`.
- [ ] Verification (perf): metric is full `python3 scripts/verify.py` runtime via `time.perf_counter()`. Trunk baseline is `0.976s`. Fail threshold is `> 3.000s`.
