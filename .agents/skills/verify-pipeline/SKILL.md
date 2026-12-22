---
name: verify-pipeline
description: Project-local verification skill (inspired by poteto/verification-skill-example) for ecommerce-lora-pipeline. Run whenever scripts/build_notebook.py, ecommerce_lora_pipeline.ipynb, scripts, or Git-tracked files are modified to verify builder byte-sync, notebook AST syntax, VRAM/offload/mtime invariants, CJK typography, Pillow 4:5 pitch-grid & ZIP delivery rendering, and strict public-repo privacy guards.
---

# Verify E-Commerce LoRA Pipeline

Always prove changes work before finishing a task or committing to GitHub.

## Verification Checklist

1. **Rebuild notebook from source of truth and run automated verifier**:
   ```bash
   python3 scripts/build_notebook.py && python3 scripts/verify.py
   ```
2. **Confirm all 5 checks pass**:
   - **Docs & Builder Sync Check (`[1/5]`)**: Required docs exist and `scripts/build_notebook.py --check` confirms `ecommerce_lora_pipeline.ipynb` is byte-identical to generator output (plus drift guard check).
   - **Notebook Schema, AST & Invariants Check (`[2/5]`)**: Valid `nbformat` v4.5 JSON and Python AST across all code cells, `.heic`/`.heif` support, BLIP VRAM cleanup (`empty_cache()`), `load_lora_weights` before `enable_model_cpu_offload()`, and `ASPECT_PRESETS` multiples of `16`.
   - **Unit Tests (`[3/5]`)**: `resolve_latest_lora` picks newest `.safetensors` by `st_mtime` over stale top-level files, and `load_font` renders distinct Traditional Chinese pixel buffers (no missing-glyph tofu boxes).
   - **Functional Pillow & ZIP Delivery Smoke Test (`[4/5]`)**: Executes Step 5 in `/tmp` on `4:5` (`896x1152`) renders with a Traditional Chinese title, verifying aspect-preserving portrait tiles and valid `client_delivery_*.zip` archive entries.
   - **Privacy & Secret Leak Audit (`[5/5]`)**: Audits Git-tracked / untracked non-ignored files to guarantee zero personal photos (`*.jpg`, `*.png`, `*.webp`, `*.heic`), model weights (`*.safetensors`), `.zip` bundles, or Hugging Face tokens (`hf_[A-Za-z0-9]{20,}`) are tracked.
3. **Update Context Files**:
   - Refresh `HANDOFF.md` and `brain/` notes if workflow stages, paths, or defaults changed.
   - Append a concise bullet to `LOG.md` if an architectural decision or hyperparameter benchmark was learned.
