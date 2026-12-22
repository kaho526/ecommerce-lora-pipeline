#!/usr/bin/env python3
"""Automated MVP verification & privacy leak guard for ecommerce-lora-pipeline."""

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "ecommerce_lora_pipeline.ipynb"
BUILD_SCRIPT = ROOT / "scripts" / "build_notebook.py"

FORBIDDEN_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif", ".tiff", ".gif",
    ".mp4", ".mov",
    ".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".onnx", ".zip", ".env", ".pem", ".key",
}
HF_TOKEN_PATTERN = re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")


def strip_colab_magics(src: str) -> str:
    clean_lines = []
    for ln in src.splitlines():
        s = ln.lstrip()
        if s.startswith(("!", "%")):
            clean_lines.append(ln[: len(ln) - len(s)] + "pass")
        else:
            clean_lines.append(ln)
    return "\n".join(clean_lines)


def check_docs_and_builder_sync() -> None:
    required = [
        "README.md",
        "AGENTS.md",
        "HANDOFF.md",
        "LOG.md",
        ".gitignore",
        "ecommerce_lora_pipeline.ipynb",
        "scripts/build_notebook.py",
    ]
    missing = [f for f in required if not (ROOT / f).exists()]
    if missing:
        raise AssertionError(f"Missing required repository files: {missing}")

    sync_res = subprocess.run(
        [sys.executable, str(BUILD_SCRIPT), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if sync_res.returncode != 0:
        raise AssertionError(
            f"Notebook byte-sync check failed:\n{sync_res.stderr or sync_res.stdout}"
        )

    # Prove --check catches manual .ipynb drift against a mutated copy in /tmp
    with tempfile.TemporaryDirectory() as tmp:
        mutated_nb = Path(tmp) / "ecommerce_lora_pipeline.ipynb"
        mutated_nb.write_text(NB_PATH.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        drift_res = subprocess.run(
            [sys.executable, str(BUILD_SCRIPT), "--check", "--notebook", str(mutated_nb)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        assert drift_res.returncode != 0, "build_notebook.py --check failed to detect mutated notebook drift!"

    print("✅ [1/5] Required docs present & build_notebook.py --check byte-sync verified (drift guard active).")


DROPDOWN_REGISTRIES = {
    # (cell id, dropdown variable) -> registry dict name in the same cell
    ("step4-generate", "ASPECT_PRESET"): "ASPECT_PRESETS",
    ("step4-model", "ASPECT_PRESET"): "ASPECT_PRESETS",
    ("step4-model", "MODEL_PICK"): "MODEL_PRESETS",
    ("step4-model", "SETTING_PICK"): "SETTING_PRESETS",
    ("step7-video", "VIDEO_ENGINE"): "VIDEO_ENGINE_PRESETS",
    ("step7-video", "SOURCE_FRAME_MODE"): "SOURCE_FRAME_MODES",
    ("step7-video", "CLIP_DURATION_PRESET"): "DURATION_PRESETS",
    ("step7-video", "CAMERA_MOTION_PICK"): "MOTION_PRESETS",
}


def _literal_assign(tree: ast.Module, name: str):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    return None


def check_dropdowns_match_registries(cell_map: dict[str, str], ast_map: dict[str, ast.Module]) -> None:
    for (cid, var), registry_name in DROPDOWN_REGISTRIES.items():
        src = cell_map.get(cid, "")
        match = re.search(rf"^{var}\s*=\s*(\"[^\"]*\")\s*#@param\s*(\[.*\])\s*$", src, flags=re.MULTILINE)
        assert match, f"Cell '{cid}' missing Colab dropdown for {var}."
        default = ast.literal_eval(match.group(1))
        options = ast.literal_eval(match.group(2))
        registry = _literal_assign(ast_map[cid], registry_name)
        assert isinstance(registry, dict), f"Cell '{cid}' missing registry {registry_name}."
        assert list(options) == list(registry.keys()), (
            f"Cell '{cid}' dropdown {var} options {options} != {registry_name} keys {list(registry.keys())}"
        )
        assert default in registry, f"Cell '{cid}' default {var}={default!r} not in {registry_name}."

    # Every POSE_PRESETS key in step4-model needs a matching RENDER_* checkbox
    poses = _literal_assign(ast_map["step4-model"], "POSE_PRESETS")
    assert isinstance(poses, dict) and poses, "step4-model must define POSE_PRESETS."
    for key in poses:
        assert re.search(rf"^RENDER_{key.upper()}\s*=", cell_map["step4-model"], flags=re.MULTILINE), (
            f"step4-model pose '{key}' has no RENDER_{key.upper()} checkbox."
        )


def check_notebook_ast_and_invariants() -> tuple[dict[str, str], dict[str, ast.Module]]:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4, f"Expected nbformat 4, got {nb.get('nbformat')}"

    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert len(code_cells) >= 8, f"Expected at least 8 code cells, found {len(code_cells)}"

    cell_map: dict[str, str] = {}
    ast_map: dict[str, ast.Module] = {}
    full_text_parts = []
    for idx, cell in enumerate(code_cells):
        cid = cell.get("id", f"cell_{idx}")
        src = "".join(cell.get("source", []))
        cell_map[cid] = src
        full_text_parts.append(src)

        try:
            ast_map[cid] = ast.parse(strip_colab_magics(src))
        except SyntaxError as exc:
            raise AssertionError(f"Syntax error in notebook cell '{cid}': {exc}") from exc

    full_code = "\n".join(full_text_parts)

    # 1. CJK fonts & pillow-heif installation in Step 0
    step0 = cell_map.get("step0-deps", "")
    assert "fonts-noto-cjk" in step0, "Step 0 must install fonts-noto-cjk when apt-get is available."
    assert "pillow-heif" in step0, "Step 0 must install pillow-heif for iPhone .HEIC/.HEIF support."

    # 2. .heic / .heif support & register_heif_opener across Step 1, Step 2, Step 5
    for cid in ("step1-drive", "step2-caption", "step5-pitch"):
        csrc = cell_map.get(cid, "")
        assert "register_heif_opener" in csrc, f"Cell '{cid}' must register pillow_heif opener safely."
        exts = None
        for node in ast_map[cid].body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "VALID_IMAGE_EXTS":
                        exts = ast.literal_eval(node.value)
        assert isinstance(exts, set) and {".heic", ".heif"}.issubset(exts), (
            f"Cell '{cid}' VALID_IMAGE_EXTS must include .heic and .heif, got: {exts}"
        )

    # 3. BLIP VRAM cleanup in Step 2
    assert "empty_cache()" in cell_map.get("step2-caption", ""), "Step 2 must free BLIP VRAM via empty_cache()."

    # 4. LoRA offload ordering, resolve_latest_lora, and ASPECT_PRESETS multiples of 16 in Step 4 & Step 6
    for cid in ("step4-generate", "step4-model", "step6-gradio"):
        csrc = cell_map.get(cid, "")
        assert "resolve_latest_lora" in csrc, f"Cell '{cid}' must use resolve_latest_lora()."
        assert "top_candidate" not in csrc, f"Cell '{cid}' still contains stale top_candidate heuristic."
        assert "load_lora_weights" in csrc and "enable_model_cpu_offload" in csrc, (
            f"Cell '{cid}' missing LoRA/offload calls."
        )
        assert csrc.index("load_lora_weights") < csrc.index("enable_model_cpu_offload"), (
            f"Invariant violation in '{cid}': load_lora_weights() must precede enable_model_cpu_offload()."
        )

    presets = None
    for node in ast_map["step4-generate"].body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "ASPECT_PRESETS":
                    presets = ast.literal_eval(node.value)
    assert isinstance(presets, dict) and len(presets) >= 3, "Step 4 must define ASPECT_PRESETS with >=3 presets."
    for label, dims in presets.items():
        assert isinstance(dims, tuple) and len(dims) == 2, f"Invalid preset dimensions for {label}: {dims}"
        w, h = dims
        assert w > 0 and h > 0 and w % 16 == 0 and h % 16 == 0, (
            f"Preset '{label}' dimensions {dims} must be positive multiples of 16."
        )

    # 5. Colab dropdown options must exactly match their preset registry keys
    check_dropdowns_match_registries(cell_map, ast_map)

    assert not HF_TOKEN_PATTERN.search(full_code), "Hardcoded Hugging Face token detected in notebook!"

    print(f"✅ [2/5] Notebook JSON, AST & invariants verified across {len(code_cells)} code cells.")
    return cell_map, ast_map


def check_lora_resolver_and_cjk_typography(ast_map: dict[str, ast.Module]) -> None:
    # A) Unit test resolve_latest_lora extracted directly from step4-generate AST
    resolver_nodes = [
        node for node in ast_map["step4-generate"].body
        if isinstance(node, ast.FunctionDef) and node.name == "resolve_latest_lora"
    ]
    assert resolver_nodes, "Function resolve_latest_lora not found in step4-generate."
    resolver_mod = ast.Module(body=resolver_nodes, type_ignores=[])
    resolver_ns: dict = {"Path": Path}
    exec(compile(resolver_mod, "<step4-resolve_latest_lora>", "exec"), resolver_ns)
    resolve_latest_lora = resolver_ns["resolve_latest_lora"]

    with tempfile.TemporaryDirectory() as tmp:
        lora_dir = Path(tmp) / "lora_weights"
        sub_dir = lora_dir / "proj_flux_lora"
        sub_dir.mkdir(parents=True)

        # Empty directory raises FileNotFoundError
        try:
            resolve_latest_lora(lora_dir)
            raise AssertionError("Expected FileNotFoundError when lora_dir has no .safetensors")
        except FileNotFoundError:
            pass

        stale_top = lora_dir / "proj_flux_lora.safetensors"
        newer_step = sub_dir / "proj_flux_lora_000000600.safetensors"
        stale_top.write_bytes(b"stale")
        newer_step.write_bytes(b"newer")
        os.utime(stale_top, (1_700_000_000, 1_700_000_000))
        os.utime(newer_step, (1_700_000_600, 1_700_000_600))

        resolved = resolve_latest_lora(lora_dir)
        assert resolved == newer_step, (
            f"Expected newer intermediate checkpoint {newer_step.name}, got {resolved.name}"
        )

        # Explicit custom_file override works and validates existence
        assert resolve_latest_lora(lora_dir, f"  {stale_top}  ") == stale_top
        try:
            resolve_latest_lora(lora_dir, str(lora_dir / "missing.safetensors"))
            raise AssertionError("Expected FileNotFoundError for missing custom_file")
        except FileNotFoundError:
            pass

    # B) Unit test CJK font rendering extracted directly from step5-pitch AST
    from PIL import Image, ImageDraw, ImageFont

    font_nodes = [
        node for node in ast_map["step5-pitch"].body
        if (
            (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CJK_FONT_CANDIDATES" for t in node.targets))
            or (isinstance(node, ast.FunctionDef) and node.name == "load_font")
        )
    ]
    assert len(font_nodes) == 2, "Expected CJK_FONT_CANDIDATES and load_font in step5-pitch."
    font_mod = ast.Module(body=font_nodes, type_ignores=[])
    font_ns: dict = {"Path": Path, "ImageFont": ImageFont}
    exec(compile(font_mod, "<step5-load_font>", "exec"), font_ns)
    load_font = font_ns["load_font"]

    cjk_font = load_font(32, bold=True)
    im1 = Image.new("L", (420, 64), 0)
    ImageDraw.Draw(im1).text((10, 10), "極簡護膚品牌提案", fill=255, font=cjk_font)
    im2 = Image.new("L", (420, 64), 0)
    ImageDraw.Draw(im2).text((10, 10), "奢華大理石木桌光", fill=255, font=cjk_font)

    buf1, buf2 = im1.tobytes(), im2.tobytes()
    assert any(buf1) and any(buf2), "CJK font rendered blank buffer!"
    assert buf1 != buf2, (
        "Traditional Chinese strings rendered identical pixel buffers (missing-glyph tofu box regression)!"
    )

    # C) Unit test Step 7 I2V frame-count invariants, dimension alignment & first-frame resolver
    dur_presets = _literal_assign(ast_map["step7-video"], "DURATION_PRESETS")
    assert isinstance(dur_presets, dict) and dur_presets, "step7-video must define DURATION_PRESETS."
    for label, dcfg in dur_presets.items():
        assert (dcfg["wan_frames"] - 1) % 4 == 0, f"Wan frames in '{label}' must be 4k+1, got {dcfg['wan_frames']}"
        assert (dcfg["ltx_frames"] - 1) % 8 == 0, f"LTX frames in '{label}' must be 8k+1, got {dcfg['ltx_frames']}"

    step7_nodes = [
        node for node in ast_map["step7-video"].body
        if (
            (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SOURCE_FRAME_MODES" for t in node.targets))
            or (isinstance(node, ast.FunctionDef) and node.name in ("resolve_first_frame_image", "compute_video_dimensions"))
        )
    ]
    assert len(step7_nodes) == 3, "Expected SOURCE_FRAME_MODES, resolve_first_frame_image, compute_video_dimensions in step7-video."
    step7_ns: dict = {"Path": Path}
    exec(compile(ast.Module(body=step7_nodes, type_ignores=[]), "<step7-helpers>", "exec"), step7_ns)
    resolve_first_frame_image = step7_ns["resolve_first_frame_image"]
    compute_video_dimensions = step7_ns["compute_video_dimensions"]

    for (iw, ih) in [(1024, 1024), (896, 1152), (768, 1344)]:
        for mod_v, area in [(16, 480 * 832), (32, 512 * 768)]:
            vw, vh = compute_video_dimensions(iw, ih, area, mod_v)
            assert vw % mod_v == 0 and vh % mod_v == 0, f"Video dims {(vw, vh)} not divisible by {mod_v}"
            if ih > iw:
                assert vh > vw, f"Portrait input {(iw, ih)} failed to stay portrait: {(vw, vh)}"

    with tempfile.TemporaryDirectory() as tmp:
        odir = Path(tmp) / "outputs"
        mdir = odir / "model_shots" / "run1"
        mdir.mkdir(parents=True)
        still_p = odir / "07_marble_carrara_gold.png"
        still_p.write_bytes(b"still")
        strip_p = mdir / "k_editorial_pose_strip.png"
        strip_p.write_bytes(b"strip")
        shot_p = mdir / "k_editorial_front.png"
        shot_p.write_bytes(b"shot")
        os.utime(shot_p, (1_700_000_100, 1_700_000_100))
        os.utime(strip_p, (1_700_000_900, 1_700_000_900))  # newer strip must still be ignored!

        picked = resolve_first_frame_image(odir, "Latest Step 4.2 Model Shot (Apparel Lookbook)")
        assert picked == shot_p, f"Expected single model shot {shot_p.name}, got {picked.name}"
        picked_still = resolve_first_frame_image(odir, "Latest Step 4.1 Product Scene (Still-Life)")
        assert picked_still == still_p

    step7_src = next(
        "".join(c.get("source", []))
        for c in json.loads(NB_PATH.read_text(encoding="utf-8")).get("cells", [])
        if c.get("id") == "step7-video"
    )
    assert "torch.float32" in step7_src and "AutoencoderKLWan" in step7_src, (
        "Step 7 Wan 2.1 must keep AutoencoderKLWan in float32 to prevent black-frame decoding bugs."
    )
    assert "empty_cache()" in step7_src, "Step 7 must clear GPU VRAM via empty_cache()."

    print("✅ [3/5] Unit tests passed: LoRA mtime, CJK glyphs, and Step 7 I2V dimension/frame/resolver checks.")


def check_pillow_pitch_and_zip_delivery(cell_map: dict[str, str]) -> None:
    from PIL import Image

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
            # 4:5 portrait synthetic render (896x1152)
            Image.new("RGB", (896, 1152), col).save(p, format="PNG", compress_level=1)
            manifest_imgs.append({"id": sid, "scene": sname, "file_path": str(p), "latest_path": str(p)})

        (out_dir / "latest_manifest.json").write_text(
            json.dumps(
                {
                    "project_name": "verify_smoke_test",
                    "aspect_preset": "4:5 IG Feed (896x1152)",
                    "resolution": [896, 1152],
                    "images": manifest_imgs,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        ns: dict = {
            "RAW_PHOTOS_DIR": raw_dir,
            "OUTPUTS_DIR": out_dir,
            "PROJECT_NAME": "verify_smoke_test",
            "TRIGGER_WORD": "TOK_PRODUCT",
        }
        step5_src = cell_map["step5-pitch"].replace(
            "from IPython.display import display",
            "display = lambda *a, **k: None",
        )
        step5_src = re.sub(
            r"^PITCH_BRAND_TITLE\s*=.*$",
            'PITCH_BRAND_TITLE = "極簡護膚品牌 AI 商業棚拍提案"',
            step5_src,
            count=1,
            flags=re.MULTILINE,
        )
        exec(step5_src, ns)

        hero_path = out_dir / "client_pitch_hero_pair.png"
        grid_path = out_dir / "client_pitch_comparison_grid.png"
        zip_path = out_dir / "client_delivery_verify_smoke_test.zip"

        assert hero_path.is_file(), "Missing client_pitch_hero_pair.png"
        assert grid_path.is_file(), "Missing client_pitch_comparison_grid.png"
        assert zip_path.is_file(), "Missing client_delivery_verify_smoke_test.zip"

        assert ns["tile_h"] > ns["tile_w"], (
            f"Expected 4:5 portrait tile_h > tile_w, got {ns['tile_w']}x{ns['tile_h']}"
        )
        with Image.open(hero_path) as hero_im:
            # Board geometry: width = 2*pad + 2*tile_w + col_gap; height = header_h + tile_h + pad + footer_h
            rendered_tile_w = (hero_im.width - (36 * 2 + 28)) // 2
            rendered_tile_h = hero_im.height - (136 + 36 + 56)
            assert rendered_tile_h > rendered_tile_w, (
                f"Hero pitch board height does not reflect 4:5 portrait tiles: "
                f"tile={rendered_tile_w}x{rendered_tile_h}, board={hero_im.size}"
            )

        with zipfile.ZipFile(zip_path, mode="r") as zf:
            assert zf.testzip() is None, "Corrupted entry detected in client_delivery_verify_smoke_test.zip"
            names = set(zf.namelist())
            expected_entries = {
                "pitch_boards/client_pitch_hero_pair.png",
                "pitch_boards/client_pitch_comparison_grid.png",
                "manifest.json",
                "renders/01_studio_hero_cyclorama.png",
                "renders/04_wood_morning_sunbeams.png",
                "renders/07_marble_carrara_gold.png",
                "renders/09_outdoor_botanical_terrace.png",
            }
            missing_entries = expected_entries - names
            assert not missing_entries, f"Delivery ZIP missing expected entries: {missing_entries}"

    print("✅ [4/5] Live Step 5 smoke test passed (4:5 portrait tiles, CJK title & client delivery ZIP verified).")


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
        if not fpath.is_file():
            continue
        rel = fpath.relative_to(ROOT)
        if rel.parts[0] == "projects" and rel.name != "README.md":
            raise AssertionError(f"Privacy violation: file inside projects/ is not ignored by Git: {rel}")
        if fpath.suffix.lower() in FORBIDDEN_EXTENSIONS:
            raise AssertionError(f"Privacy violation: binary photo/weight/archive/secret file is not ignored: {rel}")
        if fpath.stat().st_size < 2_000_000:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
            if HF_TOKEN_PATTERN.search(text):
                raise AssertionError(f"Secret leak violation: Hugging Face token found in {rel}")

    print(f"✅ [5/5] Privacy & secret leak audit passed ({len(candidate_files)} repo files clean).")


def main() -> int:
    check_docs_and_builder_sync()
    cell_map, ast_map = check_notebook_ast_and_invariants()
    check_lora_resolver_and_cjk_typography(ast_map)
    check_pillow_pitch_and_zip_delivery(cell_map)
    check_privacy_and_git_leaks()
    print("\n🎉 All MVP pipeline & privacy verifications passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
