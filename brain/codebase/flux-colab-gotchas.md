# Flux Colab gotchas

- Call `pipe.load_lora_weights()` before `pipe.enable_model_cpu_offload()` in `diffusers`. Reversing the order triggers device placement mismatches in `accelerate` hooks on Colab L4 GPUs.
- Purge helper models (`del model; gc.collect(); torch.cuda.empty_cache()`) at the end of dataset preparation so `ostris/ai-toolkit` starts with clean L4 VRAM (22.5 GB).
- Prefer native `Salesforce/blip-image-captioning-large` over `trust_remote_code` Florence-2 checkpoints, which break when Colab upgrades `transformers`.
- Never prefer an un-suffixed top-level `.safetensors` file solely because it exists. Compare `st_mtime` across all checkpoints in `lora_weights/` so newer intermediate checkpoints from interrupted or resumed runs are not shadowed by stale weights (measured via local probe).
- Latin fallback fonts (`DejaVuSans.ttf` on Linux, `Arial.ttf` on macOS) collapse Traditional Chinese titles on Pillow pitch boards into identical missing-glyph boxes (measured via pixel buffer equality test). Install `fonts-noto-cjk` on Colab and resolve CJK fonts first.
- All FLUX.1-dev inference widths and heights must be multiples of 16 (`1024x1024`, `896x1152`, `768x1344`).
