# AGENTS.md — Project Rules & Engineering Principles

This repository (`ecommerce-lora-pipeline`) is a **public code-only** FLUX.1-dev LoRA fine-tuning & commercial photography pipeline designed for **Google Colab (L4 / A100 GPUs)**.

Every AI coding agent (Antigravity, Claude Code, Cursor, Codex) working in this repository MUST follow these rules.

---

## 1. Context Continuity Protocol (`HANDOFF.md` & `LOG.md`)
- **Read First (`Guard the Context Window`)**: At the start of every session, read [`HANDOFF.md`](./HANDOFF.md) first, and check the latest entries in [`LOG.md`](./LOG.md) before modifying code.
- **Update Before Ending (`Session Pickup / Pause Safely`)**:
  - Overwrite [`HANDOFF.md`](./HANDOFF.md) with the exact current state, active decisions, and next actionable steps whenever structural behavior changes.
  - Append a dated, high-signal entry to [`LOG.md`](./LOG.md) whenever architecture, hyperparameters, dependencies, or verification rules change. Keep bullets concise and factual (no AI slop).

## 2. Strict Data & Privacy Boundary (`Boundary Discipline`)
- **Public Repo = Code, Config Templates & Docs ONLY.**
- **NEVER commit personal or client product photos, generated renders, LoRA `.safetensors` weights, or Hugging Face tokens.**
- All personal/client assets live strictly in:
  1. **Google Drive**: `/MyDrive/AI_Studio/{project_name}/{raw_photos, lora_weights, outputs}`
  2. **Local Disk (Git-Ignored)**: `./projects/{project_name}/`
- If documentation eventually needs a diagram, prefer Mermaid diagrams in Markdown rather than committing binary images.

## 3. Core Engineering Principles (Adapted from `poteto/pstack` & `brainmaxxing`)
1. **Prove It Works**: Never claim a notebook edit works by inspection alone. Run `python3 scripts/verify.py` after every change to validate JSON `nbformat`, AST syntax across every Colab cell, Pillow pitch-grid rendering, and Git privacy guards.
2. **Zero Local Heavy Compute**: Keep heavy ML dependencies (`FLUX.1-dev`, `ostris/ai-toolkit`, `diffusers`, `Gradio` inference) inside Google Colab cells so the user's Mac uses ~0 MB of VRAM/RAM.
3. **Make Operations Idempotent**: Every Colab cell must be safe to re-run without corrupting `raw_photos/`, duplicating `git clone`, or leaking GPU VRAM across stages (`del model; gc.collect(); torch.cuda.empty_cache()`).
4. **Encode Lessons in Structure**: When you hit or fix a Colab / `diffusers` / `ai-toolkit` quirk (e.g., calling `load_lora_weights` before `enable_model_cpu_offload()`, or freeing BLIP VRAM before training), encode the check into `scripts/verify.py` and note the root cause in `LOG.md`.
5. **Subtract Before You Add**: Keep the Colab cell-by-cell UX linear and friction-free. Prefer clear Colab form parameters (`#@param`) over sprawling config abstractions.

## 4. Communication & Skill Transparency
- At the end of **every** reply to the user, explicitly report which skills (e.g., `poteto-mode`, `brain`, `reflect`, `unslop`, `verify-pipeline`, `how`, `adversarial-review`) were actually read or applied during that turn. Do not claim skills that were not used.
