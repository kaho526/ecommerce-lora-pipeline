---
name: verify-pipeline
description: Project-local verification skill (inspired by poteto/verification-skill-example) for ecommerce-lora-pipeline. Run whenever ecommerce_lora_pipeline.ipynb, scripts, or Git-tracked files are modified to verify notebook AST syntax, VRAM/offload invariants, Pillow Before/After pitch-grid rendering, and strict public-repo privacy guards.
---

# Verify E-Commerce LoRA Pipeline

Always prove changes work before finishing a task or committing to GitHub.

## Verification Checklist

1. **Run the automated verifier**:
   ```bash
   python3 scripts/verify.py
   ```
2. **Confirm all 4 checks pass**:
   - **Notebook Schema & AST Check**: Valid `nbformat` v4.5 JSON and valid Python AST across every code cell (with Colab `!` / `%` magics stripped).
   - **Pipeline Invariants Check**: Confirms BLIP VRAM cleanup (`torch.cuda.empty_cache()`), `load_lora_weights` ordering before `enable_model_cpu_offload()`, and presence of all 6+1 pipeline stages.
   - **Functional Pillow Smoke Test**: Executes the Client Pitch Helper cell logic against temporary synthetic images in `/tmp` and asserts both `client_pitch_hero_pair.png` and `client_pitch_comparison_grid.png` render cleanly.
   - **Privacy & Secret Leak Audit**: Audits Git-tracked / staged files to guarantee zero personal photos (`*.jpg`, `*.png`, `*.webp`, `*.heic`), model weights (`*.safetensors`, `*.ckpt`), or Hugging Face tokens (`hf_[A-Za-z0-9]{20,}`) are tracked.
3. **Update Context Files**:
   - Refresh `HANDOFF.md` if workflow stages, paths, or defaults changed.
   - Append a concise bullet to `LOG.md` if an architectural decision or hyperparameter benchmark was learned.
