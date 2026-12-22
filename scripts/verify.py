#!/usr/bin/env python3
"""Automated verification & privacy leak guard for ecommerce-lora-pipeline."""

import ast
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "ecommerce_lora_pipeline.ipynb"

FORBIDDEN_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif", ".tiff", ".gif",
    ".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".onnx", ".env", ".pem", ".key",
}
HF_TOKEN_PATTERN = re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")


def check_required_docs() -> None:
    required = ["README.md", "AGENTS.md", "HANDOFF.md", "LOG.md", ".gitignore", "ecommerce_lora_pipeline.ipynb"]
    missing = [f for f in required if not (ROOT / f).exists()]
    if missing:
        raise AssertionError(f"Missing required repository files: {missing}")
    print("✅ [1/4] Required documentation & context files present.")


def check_notebook_ast_and_invariants() -> dict[str, str]:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4, f"Expected nbformat 4, got {nb.get('nbformat')}"

    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert len(code_cells) >= 8, f"Expected at least 8 code cells, found {len(code_cells)}"

    cell_map: dict[str, str] = {}
    full_text_parts = []
    for idx, cell in enumerate(code_cells):
        cid = cell.get("id", f"cell_{idx}")
        src = "".join(cell.get("source", []))
        cell_map[cid] = src
        full_text_parts.append(src)

        clean_lines = []
        for ln in src.splitlines():
            s = ln.lstrip()
            if s.startswith(("!", "%")):
                clean_lines.append(ln[: len(ln) - len(s)] + "pass")
            else:
                clean_lines.append(ln)
        try:
            ast.parse("\n".join(clean_lines))
        except SyntaxError as exc:
            raise AssertionError(f"Syntax error in notebook cell '{cid}': {exc}") from exc

    full_code = "\n".join(full_text_parts)

    # Check critical invariants encoded from lessons
    assert "empty_cache()" in cell_map.get("step2-caption", ""), "Step 2 must free BLIP VRAM via empty_cache()."
    step4 = cell_map.get("step4-generate", "")
    assert "load_lora_weights" in step4 and "enable_model_cpu_offload" in step4, "Step 4 missing LoRA/offload calls."
    assert step4.index("load_lora_weights") < step4.index("enable_model_cpu_offload"), (
        "Invariant violation: load_lora_weights() must be called BEFORE enable_model_cpu_offload()."
    )
    assert not HF_TOKEN_PATTERN.search(full_code), "Hardcoded Hugging Face token detected in notebook!"

    print(f"✅ [2/4] Notebook JSON & AST verified across {len(code_cells)} code cells (invariants intact).")
    return cell_map


def check_pillow_pitch_helper(cell_map: dict[str, str]) -> None:
    try:
        from PIL import Image
    except ImportError:
        print("⚠️ [3/4] Pillow not installed in local Python; skipping runtime stitch smoke test.")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        raw_dir = tmp_dir / "raw_photos"
        out_dir = tmp_dir / "outputs"
        raw_dir.mkdir()
        out_dir.mkdir()

        Image.new("RGB", (900, 1200), (185, 170, 155)).save(raw_dir / "raw_phone_01.jpg")
        scenes = [
            ("01_studio_hero_cyclorama", "Minimalist Studio", (240, 240, 242)),
            ("04_wood_morning_sunbeams", "Warm Sunlight Wooden Table", (210, 170, 125)),
            ("07_marble_carrara_gold", "Marble Luxury Podium", (235, 232, 225)),
            ("09_outdoor_botanical_terrace", "Outdoor Lifestyle", (140, 185, 145)),
        ]
        manifest_imgs = []
        for sid, sname, col in scenes:
            p = out_dir / f"{sid}.png"
            Image.new("RGB", (1024, 1024), col).save(p)
            manifest_imgs.append({"id": sid, "scene": sname, "file_path": str(p), "latest_path": str(p)})
        (out_dir / "latest_manifest.json").write_text(json.dumps({"images": manifest_imgs}), encoding="utf-8")

        ns = {
            "RAW_PHOTOS_DIR": raw_dir,
            "OUTPUTS_DIR": out_dir,
            "VALID_IMAGE_EXTS": {".jpg", ".jpeg", ".png", ".webp", ".bmp"},
            "PROJECT_NAME": "verify_smoke_test",
            "TRIGGER_WORD": "TOK_PRODUCT",
        }
        step5_src = cell_map["step5-pitch"].replace(
            "from IPython.display import display",
            "display = lambda *a, **k: None",
        )
        exec(step5_src, ns)

        assert (out_dir / "client_pitch_hero_pair.png").exists(), "Missing hero pair output"
        assert (out_dir / "client_pitch_comparison_grid.png").exists(), "Missing comparison grid output"
    print("✅ [3/4] Pillow Before/After Client Pitch grid smoke test passed.")


def check_privacy_and_git_leaks() -> None:
    if (ROOT / ".git").exists():
        res = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        candidate_files = [ROOT / line.strip() for line in res.stdout.splitlines() if line.strip()]
    else:
        candidate_files = [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]

    for fpath in candidate_files:
        rel = fpath.relative_to(ROOT)
        if rel.parts[0] == "projects" and rel.name != "README.md":
            raise AssertionError(f"Privacy violation: file inside projects/ is not ignored by Git: {rel}")
        if fpath.suffix.lower() in FORBIDDEN_EXTENSIONS:
            raise AssertionError(f"Privacy violation: binary photo/weight/secret file is not ignored: {rel}")
        if fpath.stat().st_size < 2_000_000:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
            if HF_TOKEN_PATTERN.search(text):
                raise AssertionError(f"Secret leak violation: Hugging Face token found in {rel}")

    print(f"✅ [4/4] Privacy & secret leak audit passed ({len(candidate_files)} repo files clean).")


def main() -> int:
    check_required_docs()
    cell_map = check_notebook_ast_and_invariants()
    check_pillow_pitch_helper(cell_map)
    check_privacy_and_git_leaks()
    print("\n🎉 All pipeline & privacy verifications passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
