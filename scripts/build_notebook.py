#!/usr/bin/env python3
"""Deterministic generator and byte-sync checker for ecommerce_lora_pipeline.ipynb."""

import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NB_PATH = ROOT / "ecommerce_lora_pipeline.ipynb"


def md_cell(source: str, cell_id: str) -> dict:
    lines = source.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": lines,
    }


def code_cell(source: str, cell_id: str, form_title: str | None = None) -> dict:
    # Validate Python syntax (stripping Colab magic lines starting with ! or %)
    clean_lines = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            indent = line[: len(line) - len(stripped)]
            clean_lines.append(f"{indent}pass  # magic: {stripped}")
        else:
            clean_lines.append(line)
    ast.parse("\n".join(clean_lines))

    lines = source.strip("\n").splitlines(keepends=True)
    metadata = {}
    if form_title:
        metadata["cellView"] = "both"
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": metadata,
        "outputs": [],
        "source": lines,
    }


def build_notebook_dict() -> dict:
    cells = []

    # ==============================================================================
    # INTRO MARKDOWN
    # ==============================================================================
    cells.append(
        md_cell(
            """
# 🛍️ E-Commerce Product Photography LoRA Pipeline (FLUX.1-dev)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kaho526/ecommerce-lora-pipeline/blob/main/ecommerce_lora_pipeline.ipynb)

End-to-end **Google Colab** production pipeline for turning **5–15 raw smartphone product photos** (including iPhone `.HEIC` / `.HEIF`) into studio-grade commercial photography using **FLUX.1-dev** + **Ostris AI-Toolkit** + **Diffusers**.

> 💾 **Save to Your Google Drive:** After opening this notebook from GitHub in Colab, click **File → Save a copy in Drive** so your customized notebook is stored in your Google Drive alongside your `/MyDrive/AI_Studio/` project folders.
> 🔒 **Privacy Boundary:** Never commit personal/client photos or `.safetensors` weights to GitHub. Keep all photos strictly in Google Drive (`/MyDrive/AI_Studio/{project_name}/`) or local git-ignored `./projects/{project_name}/`.

### 📋 Workflow Overview
1. **Environment, GPU Check & Hugging Face Auth** — Validates Colab A100 / L4 GPU, installs CJK fonts + HEIF support, and authenticates gated `black-forest-labs/FLUX.1-dev` access.
2. **Google Drive Workspace Setup** — Mounts Drive and builds `/MyDrive/AI_Studio/{project_name}/{raw_photos, lora_weights, outputs}`.
3. **Auto-Captioning & Dataset Prep** — Decodes JPG/PNG/WEBP/HEIC, normalizes EXIF rotation, smart-resizes up to `1024px`, generates clean `TOK_PRODUCT` captions via BLIP, and frees VRAM.
4. **FLUX.1-dev LoRA Training (`ostris/ai-toolkit`)** — VRAM-optimized training profile (~15–25 mins on Colab A100 / L4) saving `.safetensors` directly to Google Drive.
5. **Batch Commercial Scene Generation (`diffusers`)** — Resolves the newest `.safetensors` checkpoint by `mtime` and renders **10 commercial photos** across 4 preset scenes in `1:1`, `4:5`, or `9:16` e-commerce aspect ratios (plus **Step 4.2 Apparel Model Showcase** for casting K-editorial fashion models in flagship brand sets).
6. **Client Pitch Boards & Delivery ZIP (`Pillow`)** — Automatically stitches aspect-preserving **Before vs. After** pitch cards with Traditional Chinese typography support and bundles `client_delivery_{project_name}.zip`.
7. **(Optional) Colab Gradio Studio Web UI** — Launches a shareable web UI running 100% on Colab's GPU (**0 MB local memory**), saving renders directly to Google Drive.
8. **Step 7: Open-Source Image-to-Video Reels / Lookbook Clip (`Wan 2.1 I2V` / `LTX-Video`)** — Animates your locked Step 4.2 model lookbook shot or Step 4.1 product render into an `.mp4` commercial short video saved directly to Google Drive.

> **⚠️ Prerequisites before running:**
> 1. In Colab, select **Runtime → Change runtime type → Hardware accelerator: L4 GPU or A100 GPU**.
> 2. Accept the gated model license at [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev).
> 3. Create a **Read** access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (optionally store it in Colab Secrets as `HF_TOKEN`).
""",
            "intro-md",
        )
    )

    # ==============================================================================
    # STEP 0: GPU CHECK, DEPENDENCIES & HF AUTH
    # ==============================================================================
    cells.append(
        md_cell(
            """
## Step 0: GPU Verification, Core Dependencies & Hugging Face Login
Checks your assigned GPU (A100 / L4 recommended), installs Traditional Chinese CJK fonts (`fonts-noto-cjk`) and core pipeline packages (including `pillow-heif` for iPhone `.HEIC` photos), and verifies access to `black-forest-labs/FLUX.1-dev`.
""",
            "step0-md",
        )
    )

    cells.append(
        code_cell(
            r"""
#@title 0.1 Verify GPU & Install Base Dependencies
import os
import sys
import subprocess
import shutil

def check_gpu():
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError(
            "❌ No NVIDIA GPU detected! In Google Colab, go to "
            "Runtime -> Change runtime type -> Select 'L4 GPU' or 'A100 GPU'."
        )
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    )
    gpu_info = res.stdout.strip()
    print(f"✅ Detected GPU: {gpu_info}")

    import torch
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"📊 Total VRAM: {vram_gb:.1f} GB | bfloat16 supported: {bf16_ok}")

    if vram_gb < 20.0:
        print(
            "⚠️ WARNING: Less than 20 GB VRAM detected (likely a T4 15GB). "
            "FLUX.1-dev LoRA training is designed for Colab L4 (22.5 GB) or A100 (40/80 GB). "
            "Switch to L4 or A100 to avoid Out-Of-Memory (OOM) errors."
        )
    return vram_gb

VRAM_GB = check_gpu()

if shutil.which("apt-get"):
    print("🔤 Installing system CJK fonts (fonts-noto-cjk) for Traditional Chinese pitch boards...")
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "fonts-noto-cjk"], check=False)

print("📦 Installing / updating core Python dependencies...")
!pip install -q -U huggingface_hub hf_transfer Pillow pillow-heif pyyaml oyaml bitsandbytes accelerate transformers diffusers peft safetensors sentencepiece protobuf

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
print("✅ Base environment ready.")
""",
            "step0-deps",
            "0.1 Verify GPU & Install Base Dependencies",
        )
    )

    cells.append(
        code_cell(
            r"""
#@title 0.2 Authenticate with Hugging Face (Gated FLUX.1-dev Access)
import getpass
from huggingface_hub import login, HfApi
from huggingface_hub.utils import HfHubHTTPError

def authenticate_huggingface():
    hf_token = os.environ.get("HF_TOKEN", "").strip()

    # 1. Try reading from Google Colab Secrets (`HF_TOKEN`)
    if not hf_token:
        try:
            from google.colab import userdata
            secret_val = userdata.get("HF_TOKEN")
            if secret_val:
                hf_token = secret_val.strip()
                print("🔐 Loaded HF_TOKEN from Google Colab Secrets.")
        except Exception:
            pass

    # 2. Prompt interactively if not found in Secrets
    if not hf_token:
        print("🔑 Enter your Hugging Face Access Token (input is hidden):")
        print("   Get one at: https://huggingface.co/settings/tokens")
        hf_token = getpass.getpass("HF Token: ").strip()

    if not hf_token:
        raise ValueError("❌ Hugging Face token cannot be empty.")

    login(token=hf_token, add_to_git_credential=True)
    os.environ["HF_TOKEN"] = hf_token

    # Verify user identity & gated model access
    api = HfApi(token=hf_token)
    user_info = api.whoami()
    print(f"✅ Logged in to Hugging Face as: {user_info.get('name', 'Unknown')}")

    gated_repo = "black-forest-labs/FLUX.1-dev"
    try:
        api.model_info(gated_repo)
        print(f"✅ Verified access to gated repository: {gated_repo}")
    except HfHubHTTPError as e:
        raise PermissionError(
            f"❌ Cannot access '{gated_repo}'. Please open https://huggingface.co/{gated_repo} "
            f"in your browser, accept the license agreement, and re-run this cell.\nDetails: {e}"
        ) from e

authenticate_huggingface()
""",
            "step0-hf-auth",
            "0.2 Authenticate with Hugging Face",
        )
    )

    # ==============================================================================
    # STEP 1: GOOGLE DRIVE INTEGRATION
    # ==============================================================================
    cells.append(
        md_cell(
            """
## Step 1: Google Drive Integration & Project Structure
Mounts Google Drive and creates your clean workspace hierarchy:
- `/MyDrive/AI_Studio/{project_name}/raw_photos` *(upload your 5–15 raw product shots here, including `.HEIC`)*
- `/MyDrive/AI_Studio/{project_name}/lora_weights` *(persisted LoRA checkpoints & final `.safetensors`)*
- `/MyDrive/AI_Studio/{project_name}/outputs` *(batch commercial renders, pitch grids & client `.zip` bundle)*
""",
            "step1-md",
        )
    )

    cells.append(
        code_cell(
            r"""
#@title 1.1 Mount Google Drive & Create Workspace Folders
import re
from pathlib import Path

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

PROJECT_NAME = "lumina_serum_v1" #@param {type:"string"}
TRIGGER_WORD = "TOK_PRODUCT" #@param {type:"string"}
PRODUCT_CATEGORY = "luxury glass skincare serum dropper bottle" #@param {type:"string"}
UPLOAD_PHOTOS_NOW = False #@param {type:"boolean"}

# Sanitize project name to prevent path issues
PROJECT_NAME = re.sub(r"[^a-zA-Z0-9_-]+", "_", PROJECT_NAME.strip()).strip("_")
if not PROJECT_NAME:
    raise ValueError("❌ PROJECT_NAME cannot be empty.")
TRIGGER_WORD = TRIGGER_WORD.strip() or "TOK_PRODUCT"
PRODUCT_CATEGORY = PRODUCT_CATEGORY.strip() or "commercial product"

# Mount Google Drive (graceful fallback if running locally outside Colab)
try:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive", force_remount=False)
    DRIVE_ROOT = Path("/content/drive/MyDrive")
except ImportError:
    print("⚠️ Not running inside Google Colab; using local './MyDrive' fallback.")
    DRIVE_ROOT = Path("./MyDrive").resolve()

PROJECT_DIR = DRIVE_ROOT / "AI_Studio" / PROJECT_NAME
RAW_PHOTOS_DIR = PROJECT_DIR / "raw_photos"
LORA_WEIGHTS_DIR = PROJECT_DIR / "lora_weights"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
# Local fast-SSD staging directory for training images + captions (keeps raw_photos untouched!)
LOCAL_DATASET_DIR = Path(f"/content/datasets/{PROJECT_NAME}") if Path("/content").exists() else (PROJECT_DIR / "_prepared_dataset")

for folder in [RAW_PHOTOS_DIR, LORA_WEIGHTS_DIR, OUTPUTS_DIR, LOCAL_DATASET_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

print("📁 Workspace directory structure ready:")
print(f"   • Project Root : {PROJECT_DIR}")
print(f"   • Raw Photos   : {RAW_PHOTOS_DIR}")
print(f"   • LoRA Weights : {LORA_WEIGHTS_DIR}")
print(f"   • Outputs      : {OUTPUTS_DIR}")
print(f"   • Local Stage  : {LOCAL_DATASET_DIR}")

# Optional direct upload widget inside Colab
if UPLOAD_PHOTOS_NOW:
    try:
        from google.colab import files
        print("\n📤 Select 5–15 raw product photos (JPG/PNG/WEBP/HEIC) to upload into raw_photos/:")
        uploaded = files.upload()
        for fname, data in uploaded.items():
            dest = RAW_PHOTOS_DIR / Path(fname).name
            dest.write_bytes(data)
        print(f"✅ Uploaded {len(uploaded)} file(s) to {RAW_PHOTOS_DIR}")
    except ImportError:
        print("⚠️ Direct browser upload is only available in Google Colab.")

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
existing_raw = sorted([p for p in RAW_PHOTOS_DIR.iterdir() if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS])
print(f"\n📸 Current raw photo count in '{RAW_PHOTOS_DIR.name}': {len(existing_raw)} image(s).")
if len(existing_raw) == 0:
    print("👉 Action needed: Upload 5–15 raw product photos (.jpg, .png, .webp, .heic) into the 'raw_photos' folder in Google Drive (or set UPLOAD_PHOTOS_NOW = True and re-run).")
""",
            "step1-drive",
            "1.1 Mount Google Drive & Create Workspace Folders",
        )
    )

    # ==============================================================================
    # STEP 2: AUTO-CAPTIONING & DATASET PREP
    # ==============================================================================
    cells.append(
        md_cell(
            """
## Step 2: Auto-Captioning & Dataset Preparation
Processes raw product photos (including iPhone `.HEIC` / `.HEIF`) from `raw_photos/` into a clean FLUX training dataset:
1. Fixes smartphone EXIF orientation and converts transparency (RGBA) cleanly onto white studio backing.
2. Resizes high-resolution phone photos to `1024px` (either aspect-preserving longest edge for FLUX multi-aspect bucketing, or square center-crop).
3. Generates clean natural-language captions prefixed with your trigger word (e.g. `TOK_PRODUCT, luxury glass skincare serum dropper bottle, ...`) using `Salesforce/blip-image-captioning-large`.
4. Saves processed images + `.txt` captions to fast Colab SSD (and backs up a copy to Google Drive `prepared_dataset/`), then **completely purges BLIP from GPU VRAM**.
""",
            "step2-md",
        )
    )

    cells.append(
        code_cell(
            r"""
#@title 2.1 Resize Raw Photos & Generate Trigger-Word Captions
import gc
import shutil
from pathlib import Path
import torch
from PIL import Image, ImageOps
from transformers import BlipProcessor, BlipForConditionalGeneration

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}

TARGET_RESOLUTION = 1024 #@param [768, 1024] {type:"raw"}
RESIZE_MODE = "fit_longest_edge" #@param ["fit_longest_edge", "square_center_crop", "square_pad_white"]
CAPTION_STYLE = "trigger + category + auto_blip" #@param ["trigger + category + auto_blip", "trigger + category_only"]
OVERWRITE_EXISTING_CAPTIONS = True #@param {type:"boolean"}

raw_images = sorted([
    p for p in RAW_PHOTOS_DIR.iterdir()
    if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS and not p.name.startswith(".")
])

if len(raw_images) == 0:
    raise FileNotFoundError(
        f"❌ No images found in {RAW_PHOTOS_DIR}!\n"
        f"Please upload 5–15 product photos (.jpg, .png, .webp, .heic) to {RAW_PHOTOS_DIR} and re-run."
    )

if len(raw_images) < 5:
    print(f"⚠️ Found only {len(raw_images)} photos. 5–15 diverse angles/lighting shots are strongly recommended for best 3D product consistency.")
elif len(raw_images) > 15:
    print(f"ℹ️ Found {len(raw_images)} photos (above the typical 5–15 range). All valid images will be processed.")
else:
    print(f"✅ Found {len(raw_images)} raw product photos (ideal 5–15 range).")

# Clean local staging dataset dir and Drive backup dataset dir
DRIVE_DATASET_BACKUP_DIR = PROJECT_DIR / "prepared_dataset"
if OVERWRITE_EXISTING_CAPTIONS:
    if LOCAL_DATASET_DIR.exists():
        shutil.rmtree(LOCAL_DATASET_DIR)
    if DRIVE_DATASET_BACKUP_DIR.exists():
        shutil.rmtree(DRIVE_DATASET_BACKUP_DIR)

LOCAL_DATASET_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_DATASET_BACKUP_DIR.mkdir(parents=True, exist_ok=True)

def preprocess_product_image(img_path: Path, target_res: int, mode: str) -> Image.Image:
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im)
        # Composite transparent PNGs onto clean white background
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            alpha_im = im.convert("RGBA")
            white_bg = Image.new("RGBA", alpha_im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(white_bg, alpha_im).convert("RGB")
        else:
            im = im.convert("RGB")

        if mode == "square_center_crop":
            return ImageOps.fit(im, (target_res, target_res), method=Image.Resampling.LANCZOS)
        elif mode == "square_pad_white":
            return ImageOps.pad(im, (target_res, target_res), method=Image.Resampling.LANCZOS, color=(255, 255, 255))
        else:
            # fit_longest_edge: preserves full product proportions for FLUX aspect bucketing
            w, h = im.size
            scale = target_res / max(w, h)
            new_w = max(64, int(round(w * scale)))
            new_h = max(64, int(round(h * scale)))
            return im.resize((new_w, new_h), Image.Resampling.LANCZOS)

def clean_blip_text(raw_caption: str) -> str:
    text = raw_caption.strip()
    for noisy_prefix in ["arafed ", "araffe ", "there is ", "a close up of ", "close up of "]:
        if text.lower().startswith(noisy_prefix):
            text = text[len(noisy_prefix):]
    return text.strip(" .,")

processor = None
blip_model = None
device = "cuda" if torch.cuda.is_available() else "cpu"

if CAPTION_STYLE == "trigger + category + auto_blip":
    print("🤖 Loading BLIP auto-captioning model (Salesforce/blip-image-captioning-large)...")
    blip_id = "Salesforce/blip-image-captioning-large"
    processor = BlipProcessor.from_pretrained(blip_id)
    blip_model = BlipForConditionalGeneration.from_pretrained(
        blip_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    blip_model.eval()

processed_records = []
try:
    for idx, src_path in enumerate(raw_images, start=1):
        stem = f"product_{idx:02d}"
        out_img_path = LOCAL_DATASET_DIR / f"{stem}.png"
        out_txt_path = LOCAL_DATASET_DIR / f"{stem}.txt"

        try:
            clean_img = preprocess_product_image(src_path, TARGET_RESOLUTION, RESIZE_MODE)
        except Exception as e:
            print(f"⚠️ Skipping corrupted or unreadable image '{src_path.name}': {e}")
            continue

        clean_img.save(out_img_path, format="PNG", optimize=True)

        if CAPTION_STYLE == "trigger + category + auto_blip" and blip_model is not None:
            inputs = processor(images=clean_img, text="a product photo of", return_tensors="pt").to(
                device, torch.float16 if device == "cuda" else torch.float32
            )
            with torch.inference_mode():
                out_ids = blip_model.generate(**inputs, max_new_tokens=45, min_new_tokens=8, num_beams=3)
            desc = clean_blip_text(processor.decode(out_ids[0], skip_special_tokens=True))
            caption = f"{TRIGGER_WORD}, {PRODUCT_CATEGORY}, {desc}"
        else:
            caption = f"{TRIGGER_WORD}, {PRODUCT_CATEGORY}, commercial product photography"

        out_txt_path.write_text(caption, encoding="utf-8")

        # Mirror prepared files to Google Drive for inspection / persistence
        shutil.copy2(out_img_path, DRIVE_DATASET_BACKUP_DIR / out_img_path.name)
        shutil.copy2(out_txt_path, DRIVE_DATASET_BACKUP_DIR / out_txt_path.name)

        processed_records.append((src_path.name, out_img_path.name, clean_img.size, caption))
finally:
    # Always release VRAM before FLUX LoRA training
    del processor
    del blip_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if not processed_records:
    raise RuntimeError("❌ No valid images could be processed. Check your files in raw_photos/.")

print(f"\n✅ Prepared {len(processed_records)} training pairs (saved locally & backed up to {DRIVE_DATASET_BACKUP_DIR}):\n")
for orig_name, new_name, size_wh, cap in processed_records:
    print(f"  • {orig_name} -> {new_name} ({size_wh[0]}x{size_wh[1]})")
    print(f"    Caption: \"{cap}\"")
print("\n🧹 Captioning model unloaded and GPU VRAM cleared.")
""",
            "step2-caption",
            "2.1 Resize Raw Photos & Generate Trigger-Word Captions",
        )
    )

    # ==============================================================================
    # STEP 3: LORA TRAINING WITH OSTRIS/AI-TOOLKIT
    # ==============================================================================
    cells.append(
        md_cell(
            """
## Step 3: FLUX.1-dev LoRA Training (`ostris/ai-toolkit`)
Sets up `ostris/ai-toolkit` and launches a VRAM-optimized FLUX.1-dev LoRA training run tailored for **Google Colab A100 / L4 GPUs**:
- **VRAM Optimizations**: 8-bit model quantization (`quantize: true`), `adamw8bit`, `gradient_checkpointing: true`, `cache_latents_to_disk: true`, `bf16` mixed precision.
- **Speed Target (~15–25 mins)**: Defaults to `800` steps at Rank `16` (`lr: 1e-4`), automatically adapting batch size for A100 (`batch_size=2`) vs. L4 (`batch_size=1`) and saving checkpoints directly to `/MyDrive/AI_Studio/{project_name}/lora_weights`.
""",
            "step3-md",
        )
    )

    cells.append(
        code_cell(
            r"""
#@title 3.1 Clone & Install ostris/ai-toolkit
from pathlib import Path
import subprocess

AI_TOOLKIT_DIR = Path("/content/ai-toolkit") if Path("/content").exists() else Path("./ai-toolkit").resolve()

if not (AI_TOOLKIT_DIR / "run.py").exists():
    print(f"📥 Cloning ostris/ai-toolkit into {AI_TOOLKIT_DIR}...")
    subprocess.run(
        ["git", "clone", "https://github.com/ostris/ai-toolkit.git", str(AI_TOOLKIT_DIR)],
        check=True,
    )
else:
    print(f"✅ ostris/ai-toolkit already present at {AI_TOOLKIT_DIR}")

print("🔄 Updating git submodules...")
subprocess.run(
    ["git", "submodule", "update", "--init", "--recursive"],
    cwd=str(AI_TOOLKIT_DIR),
    check=True,
)

print("📦 Installing ai-toolkit requirements (this takes ~1–2 minutes)...")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
    cwd=str(AI_TOOLKIT_DIR),
    check=True,
)
print("✅ ostris/ai-toolkit installation complete!")
""",
            "step3-install-toolkit",
            "3.1 Clone & Install ostris/ai-toolkit",
        )
    )

    cells.append(
        code_cell(
            r"""
#@title 3.2 Configure & Launch FLUX.1-dev LoRA Training (15–25 Min Profile)
import time
import yaml
import shutil
import subprocess
import torch

LORA_NAME = f"{PROJECT_NAME}_flux_lora"
TRAINING_STEPS = 800 #@param {type:"slider", min:500, max:1500, step:50}
LORA_RANK = 16 #@param [16, 32] {type:"raw"}
LEARNING_RATE = 1e-4 #@param {type:"number"}
SAVE_EVERY_STEPS = 200 #@param {type:"slider", min:100, max:500, step:50}
ENABLE_VALIDATION_SAMPLES = False #@param {type:"boolean"}

# Verify prepared dataset exists
dataset_imgs = list(LOCAL_DATASET_DIR.glob("*.png")) + list(LOCAL_DATASET_DIR.glob("*.jpg"))
if len(dataset_imgs) == 0:
    raise RuntimeError("❌ Prepared dataset is empty. Please run Step 2.1 first.")

# Detect A100 vs L4 hardware profile
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
is_a100_class = vram_gb >= 38.0
train_batch_size = 2 if is_a100_class else 1
train_dtype = "bf16" if torch.cuda.is_bf16_supported() else "fp16"

print(f"⚙️ Hardware Profile: {'A100-Class (>=38GB VRAM)' if is_a100_class else 'L4-Class (~24GB VRAM)'}")
print(f"   • Batch Size : {train_batch_size} | Steps: {TRAINING_STEPS} | Rank: {LORA_RANK} | Precision: {train_dtype}")
print(f"   • Output Dir : {LORA_WEIGHTS_DIR / LORA_NAME}")

process_cfg = {
    "type": "sd_trainer",
    "training_folder": str(LORA_WEIGHTS_DIR),
    "device": "cuda:0",
    "trigger_word": TRIGGER_WORD,
    "network": {
        "type": "lora",
        "linear": int(LORA_RANK),
        "linear_alpha": int(LORA_RANK),
    },
    "save": {
        "dtype": "float16",
        "save_every": int(SAVE_EVERY_STEPS),
        "max_step_saves_to_keep": 3,
        "push_to_hub": False,
    },
    "datasets": [
        {
            "folder_path": str(LOCAL_DATASET_DIR),
            "caption_ext": "txt",
            "caption_dropout_rate": 0.05,
            "shuffle_tokens": False,
            "cache_latents_to_disk": True,
            "resolution": [512, 768, 1024],
        }
    ],
    "train": {
        "batch_size": train_batch_size,
        "steps": int(TRAINING_STEPS),
        "gradient_accumulation_steps": 1,
        "train_unet": True,
        "train_text_encoder": False,
        "gradient_checkpointing": True,
        "noise_scheduler": "flowmatch",
        "optimizer": "adamw8bit",
        "lr": float(LEARNING_RATE),
        "lr_scheduler": "constant",
        "dtype": train_dtype,
        "disable_sampling": not ENABLE_VALIDATION_SAMPLES,
    },
    "model": {
        "name_or_path": "black-forest-labs/FLUX.1-dev",
        "is_flux": True,
        "quantize": True,
    },
}

if ENABLE_VALIDATION_SAMPLES:
    process_cfg["sample"] = {
        "sampler": "flowmatch",
        "sample_every": int(SAVE_EVERY_STEPS * 2),
        "width": 1024,
        "height": 1024,
        "prompts": [
            f"commercial studio product photo of {TRIGGER_WORD}, {PRODUCT_CATEGORY}, minimalist white podium, soft studio lighting, 8k",
            f"lifestyle product photo of {TRIGGER_WORD}, {PRODUCT_CATEGORY}, warm morning sunlight on oak wooden table, shallow depth of field",
        ],
        "neg": "",
        "seed": 42,
        "walk_seed": True,
        "guidance_scale": 3.5,
        "sample_steps": 24,
    }

toolkit_config = {
    "job": "extension",
    "config": {
        "name": LORA_NAME,
        "process": [process_cfg],
    },
}

config_path = PROJECT_DIR / f"{LORA_NAME}_config.yaml"
with open(config_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(toolkit_config, f, sort_keys=False)

print(f"📝 Saved ai-toolkit config to: {config_path}")
print("🚀 Starting FLUX.1-dev LoRA training (expect ~15–25 minutes)...")

start_ts = time.time()
train_env = os.environ.copy()
train_env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
train_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

proc = subprocess.Popen(
    [sys.executable, "run.py", str(config_path)],
    cwd=str(AI_TOOLKIT_DIR),
    env=train_env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)

for line in proc.stdout:
    print(line, end="")

ret_code = proc.wait()
elapsed_min = (time.time() - start_ts) / 60.0

if ret_code != 0:
    raise RuntimeError(f"❌ LoRA training exited with error code {ret_code}. Review logs above for details.")

# Locate the final trained .safetensors file
run_output_dir = LORA_WEIGHTS_DIR / LORA_NAME
safetensors_files = sorted(run_output_dir.glob("*.safetensors"), key=lambda p: p.stat().st_mtime)
if not safetensors_files:
    raise FileNotFoundError(f"❌ Training completed, but no .safetensors file found in {run_output_dir}")

FINAL_LORA_PATH = safetensors_files[-1]
# Also copy final weights to top-level lora_weights/{LORA_NAME}.safetensors for easy access
TOP_LEVEL_LORA_PATH = LORA_WEIGHTS_DIR / f"{LORA_NAME}.safetensors"
if FINAL_LORA_PATH.resolve() != TOP_LEVEL_LORA_PATH.resolve():
    shutil.copy2(FINAL_LORA_PATH, TOP_LEVEL_LORA_PATH)

print(f"\n🎉 Training finished in {elapsed_min:.1f} minutes!")
print(f"💾 Final LoRA weights saved to: {TOP_LEVEL_LORA_PATH}")
""",
            "step3-train",
            "3.2 Configure & Launch FLUX.1-dev LoRA Training",
        )
    )

    # ==============================================================================
    # STEP 4: BATCH COMMERCIAL GENERATION WITH DIFFUSERS
    # ==============================================================================
    cells.append(
        md_cell(
            """
## Step 4: Batch Commercial Scene Generation (`diffusers`)
Resolves your newest trained `.safetensors` checkpoint by timestamp (`mtime`), loads `black-forest-labs/FLUX.1-dev`, and batch-generates **10 commercial product photos** in your chosen e-commerce aspect preset (`1:1 Square`, `4:5 IG Feed`, or `9:16 Reels/Stories`) across 4 agency-standard scenes:
1. **Minimalist Studio** *(3 shots)*
2. **Warm Sunlight Wooden Table** *(3 shots)*
3. **Marble Luxury Podium** *(2 shots)*
4. **Outdoor Lifestyle** *(2 shots)*

> 💡 **Customization Tip:** Edit the `COMMERCIAL_SCENES` list in the cell below to tweak lighting, props, camera angles, or brand color palettes before running!
""",
            "step4-md",
        )
    )

    cells.append(
        code_cell(
            r"""
#@title 4.1 Load Trained LoRA & Batch-Generate 10 Commercial Product Photos
import gc
import json
from datetime import datetime
from pathlib import Path
import torch
from diffusers import FluxPipeline

ASPECT_PRESETS = {
    "1:1 Square (1024x1024)": (1024, 1024),
    "4:5 IG Feed (896x1152)": (896, 1152),
    "9:16 Reels/Stories (768x1344)": (768, 1344),
}

CUSTOM_LORA_FILE = "" #@param {type:"string"}
LORA_SCALE = 0.95 #@param {type:"slider", min:0.5, max:1.3, step:0.05}
ASPECT_PRESET = "1:1 Square (1024x1024)" #@param ["1:1 Square (1024x1024)", "4:5 IG Feed (896x1152)", "9:16 Reels/Stories (768x1344)"]
NUM_INFERENCE_STEPS = 28 #@param {type:"slider", min:20, max:40, step:2}
GUIDANCE_SCALE = 3.5 #@param {type:"slider", min:2.0, max:5.0, step:0.1}
BASE_SEED = 2026 #@param {type:"integer"}

if ASPECT_PRESET not in ASPECT_PRESETS:
    raise ValueError(f"❌ Unknown ASPECT_PRESET '{ASPECT_PRESET}'. Choose from: {list(ASPECT_PRESETS)}")
IMAGE_WIDTH, IMAGE_HEIGHT = ASPECT_PRESETS[ASPECT_PRESET]

def resolve_latest_lora(lora_dir: Path, custom_file: str = "") -> Path:
    if custom_file and custom_file.strip():
        custom_path = Path(custom_file.strip())
        if not custom_path.is_file():
            raise FileNotFoundError(f"❌ Specified LoRA file does not exist: {custom_path}")
        return custom_path
    if not lora_dir.exists():
        raise FileNotFoundError(
            f"❌ LoRA directory does not exist: {lora_dir}. Complete Step 3.2 first."
        )
    candidates = sorted(
        (p for p in lora_dir.rglob("*.safetensors") if p.is_file()),
        key=lambda p: (p.stat().st_mtime, p.name),
    )
    if not candidates:
        raise FileNotFoundError(
            f"❌ No trained .safetensors found in {lora_dir}. "
            "Complete Step 3.2 first or set CUSTOM_LORA_FILE to a valid .safetensors path."
        )
    return candidates[-1]

# 1. Resolve newest LoRA checkpoint by modification time unless CUSTOM_LORA_FILE is provided
lora_file = resolve_latest_lora(LORA_WEIGHTS_DIR, CUSTOM_LORA_FILE)
print(f"🎯 Using trained LoRA weights: {lora_file}")
print(f"📐 Aspect Preset: {ASPECT_PRESET} ({IMAGE_WIDTH}x{IMAGE_HEIGHT})")

# 2. Customizable 10-shot Commercial Photography Shot List across 4 Preset Scenes
SUBJECT = f"{TRIGGER_WORD} {PRODUCT_CATEGORY}"

COMMERCIAL_SCENES = [
    # --- Scene 1: Minimalist Studio (3 variations) ---
    {
        "id": "01_studio_hero_cyclorama",
        "scene": "Minimalist Studio",
        "prompt": (
            f"high-end commercial hero product photography of {SUBJECT}, centered on a seamless matte off-white "
            "studio cyclorama, soft diffused key light, subtle contact shadow, crisp label details, Hasselblad medium format, 85mm lens, ultra-clean aesthetic"
        ),
    },
    {
        "id": "02_studio_geometric_plinth",
        "scene": "Minimalist Studio",
        "prompt": (
            f"editorial minimalist studio product shot of {SUBJECT} standing on a smooth architectural plaster cylinder podium, "
            "diagonal architectural shadow across warm alabaster backdrop, sculptural studio rim lighting, sharp focus, luxury e-commerce campaign"
        ),
    },
    {
        "id": "03_studio_monochrome_pastel",
        "scene": "Minimalist Studio",
        "prompt": (
            f"modern minimalist commercial photography of {SUBJECT} arranged on sleek stacked acrylic and matte stone blocks, "
            "soft neutral sand-beige color palette, studio softbox reflection, tack-sharp product texture, magazine advertisement quality"
        ),
    },
    # --- Scene 2: Warm Sunlight Wooden Table (3 variations) ---
    {
        "id": "04_wood_morning_sunbeams",
        "scene": "Warm Sunlight Wooden Table",
        "prompt": (
            f"lifestyle commercial product photo of {SUBJECT} resting on a natural light oak wooden table, "
            "warm golden hour morning sunlight streaming through window blinds casting soft striped shadows, creamy bokeh background, inviting organic mood"
        ),
    },
    {
        "id": "05_wood_artisan_linen",
        "scene": "Warm Sunlight Wooden Table",
        "prompt": (
            f"warm editorial product photography of {SUBJECT} on a handcrafted walnut wooden tabletop beside folded raw beige linen "
            "and a subtle dried botanical stem out of focus, warm afternoon sun rays, natural film grain richness, f/2.8 shallow depth of field"
        ),
    },
    {
        "id": "06_wood_sunlit_interior",
        "scene": "Warm Sunlight Wooden Table",
        "prompt": (
            f"commercial lifestyle shot of {SUBJECT} placed on a warm Scandinavian ash wood table in a sunlit modern living space, "
            "soft dappled tree shadows, warm rim light highlighting product contours, photorealistic, high dynamic range"
        ),
    },
    # --- Scene 3: Marble Luxury Podium (2 variations) ---
    {
        "id": "07_marble_carrara_gold",
        "scene": "Marble Luxury Podium",
        "prompt": (
            f"ultra-luxury commercial product photography of {SUBJECT} showcased on a polished white Carrara marble podium "
            "with delicate grey veining and subtle brushed champagne-gold accent trim, soft caustic light reflections, high-fashion beauty campaign, 8k"
        ),
    },
    {
        "id": "08_marble_nero_dramatic",
        "scene": "Marble Luxury Podium",
        "prompt": (
            f"dramatic luxury studio advertisement of {SUBJECT} elevated on a sleek black Nero Marquina marble pedestal, "
            "crisp specular highlights, moody dark slate background with precision rim lighting, glossy surface reflection, flagship boutique aesthetic"
        ),
    },
    # --- Scene 4: Outdoor Lifestyle (2 variations) ---
    {
        "id": "09_outdoor_botanical_terrace",
        "scene": "Outdoor Lifestyle",
        "prompt": (
            f"fresh outdoor lifestyle product photography of {SUBJECT} set on a natural travertine stone ledge in a sunlit Mediterranean garden, "
            "lush green foliage blurred in the background, bright natural daylight, crisp refreshing commercial look, 85mm prime lens"
        ),
    },
    {
        "id": "10_outdoor_coastal_horizon",
        "scene": "Outdoor Lifestyle",
        "prompt": (
            f"aspirational outdoor commercial campaign photo of {SUBJECT} positioned on weathered coastal limestone with soft sunlit sky "
            "and gentle ocean horizon bokeh in the distance, natural golden daylight, vibrant true-to-life product rendering"
        ),
    },
]

# Clear any residual training memory before loading inference pipeline
gc.collect()
torch.cuda.empty_cache()

vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print("⏳ Loading black-forest-labs/FLUX.1-dev inference pipeline...")
pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    torch_dtype=torch.bfloat16,
)

print(f"🔗 Attaching trained LoRA adapter ({lora_file.name})...")
pipe.load_lora_weights(str(lora_file.parent), weight_name=lora_file.name)

# Enable VAE memory optimizations
pipe.vae.enable_slicing()
pipe.vae.enable_tiling()

if vram_gb >= 38.0:
    print("🚀 A100-class VRAM detected: placing full pipeline directly on CUDA for maximum speed.")
    pipe.to("cuda")
else:
    print("🛡️ L4-class VRAM detected: enabling model CPU offload to prevent OOM.")
    pipe.enable_model_cpu_offload()

batch_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
BATCH_OUTPUT_DIR = OUTPUTS_DIR / f"batch_{batch_stamp}"
BATCH_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

manifest = {
    "project_name": PROJECT_NAME,
    "trigger_word": TRIGGER_WORD,
    "product_category": PRODUCT_CATEGORY,
    "lora_weights": str(lora_file),
    "lora_scale": LORA_SCALE,
    "aspect_preset": ASPECT_PRESET,
    "resolution": [IMAGE_WIDTH, IMAGE_HEIGHT],
    "steps": NUM_INFERENCE_STEPS,
    "guidance_scale": GUIDANCE_SCALE,
    "generated_at": batch_stamp,
    "images": [],
}

print(f"\n📸 Generating {len(COMMERCIAL_SCENES)} commercial product photos into: {BATCH_OUTPUT_DIR}\n")

for idx, item in enumerate(COMMERCIAL_SCENES, start=1):
    shot_seed = BASE_SEED + idx
    print(f"[{idx:02d}/{len(COMMERCIAL_SCENES)}] Scene: {item['scene']} -> {item['id']} (seed={shot_seed})...")
    generator = torch.Generator(device="cpu").manual_seed(shot_seed)

    result = pipe(
        prompt=item["prompt"],
        width=int(IMAGE_WIDTH),
        height=int(IMAGE_HEIGHT),
        num_inference_steps=int(NUM_INFERENCE_STEPS),
        guidance_scale=float(GUIDANCE_SCALE),
        joint_attention_kwargs={"scale": float(LORA_SCALE)},
        generator=generator,
    )
    img = result.images[0]

    file_name = f"{item['id']}.png"
    out_path = BATCH_OUTPUT_DIR / file_name
    img.save(out_path, format="PNG")

    # Also update "latest" copy directly in OUTPUTS_DIR for quick access
    latest_copy = OUTPUTS_DIR / file_name
    img.save(latest_copy, format="PNG")

    manifest["images"].append({
        "index": idx,
        "id": item["id"],
        "scene": item["scene"],
        "seed": shot_seed,
        "prompt": item["prompt"],
        "file_path": str(out_path),
        "latest_path": str(latest_copy),
    })

manifest_path = BATCH_OUTPUT_DIR / "generation_manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
(OUTPUTS_DIR / "latest_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

# Free GPU memory after batch generation
del pipe
gc.collect()
torch.cuda.empty_cache()

print(f"\n✅ Successfully generated all {len(COMMERCIAL_SCENES)} commercial images!")
print(f"📂 Batch folder : {BATCH_OUTPUT_DIR}")
print(f"📄 Manifest JSON: {manifest_path}")
""",
            "step4-generate",
            "4.1 Load Trained LoRA & Batch-Generate 10 Commercial Product Photos",
        )
    )

    # ==============================================================================
    # STEP 4.2: MODEL SHOWCASE (PICK A MODEL TO WEAR THE PRODUCT)
    # ==============================================================================
    cells.append(
        md_cell(
            """
## Step 4.2 (Apparel): Model Showcase — Pick a Model to Wear Your Product
For clothing and accessories. Your trained LoRA keeps the garment (cut, color, logo/embroidery) while you pick **who wears it**, the **setting**, and which **poses** to render from dropdowns.
- Pick a preset model, or choose `Custom` and type your own description (age, ethnicity, hair, build).
- Every pose shares one `MODEL_SEED`, which keeps the model's look similar across poses. Change the seed to cast a different person with the same description.
- Outputs go to `outputs/model_shots/` with their own manifest, so Step 5 pitch boards from Step 4.1 are not overwritten.

> Tip: train the LoRA on flat-lay or hanger photos with captions that say `flat lay` (as Step 2 does). That keeps the flat-lay look out of `TOK_PRODUCT`, so the garment transfers cleanly onto a person.
""",
            "step4-model-md",
        )
    )

    cells.append(
        code_cell(
            r"""
#@title 4.2 Model Showcase: Pick Model, Setting & Poses
import gc
import json
from datetime import datetime
from pathlib import Path
import torch
from diffusers import FluxPipeline
from PIL import Image, ImageOps

MODEL_PRESETS = {
    "K-Editorial woman, early 20s (ash-blonde, glass-skin chic)": "a breathtakingly pretty 20-year-old East Asian female K-fashion editorial model with a delicate petite V-line face, fair cool-toned ivory porcelain glass skin, silky long icy pale platinum-blonde hair with airy wisps, expressive eyes with subtle cool grey-blue lenses and fluttery lashes, plump glossy rose-berry lips, minimalist white petal earring, poised high-fashion campaign expression",
    "K-Editorial man, early 20s (handsome Seoul luxury look)": "a strikingly handsome 23-year-old East Asian male fashion model with a sharp clean jawline, clear glowing skin, trendy textured dark-espresso hair softly framing the forehead, tall lean build, cool effortless luxury campaign gaze",
    "East Asian woman, early 20s (clean minimalist beauty)": "a beautiful 22-year-old East Asian female fashion model with sleek dark-brown layered hair, luminous natural skin, refined editorial features, effortless youthful poise",
    "East Asian man, early 20s (ash-brown hair, street-luxury)": "a handsome 22-year-old East Asian male fashion model with tousled ash-brown hair, clean youthful features, lean athletic-slim build, relaxed confident editorial expression",
    "European woman, early 20s (Scandinavian runway)": "a striking 22-year-old European female fashion model with silky honey-blonde hair, luminous skin, minimalist high-fashion lookbook presence",
    "International man, early 20s (tall editorial streetwear)": "a handsome 23-year-old tall lean male fashion model with a clean fade haircut, sharp cheekbones, composed luxury streetwear campaign expression",
    "Custom (type below)": "",
}
SETTING_PRESETS = {
    "Luxury flagship showroom (travertine & champagne steel)": "architectural luxury fashion flagship showroom with honed warm travertine stone walls, brushed champagne-steel accents, sculptural warm gallery spotlight and shallow depth of field",
    "Luminous high-key editorial set (frosted glass & halo glow)": "high-fashion luminous editorial campaign studio with translucent frosted acrylic panels, smooth alabaster architectural arch, soft ethereal halo backlight and diffused beauty key light",
    "Designer concrete gallery (micro-cement & warm beam)": "contemporary designer gallery space with smooth warm micro-cement walls, sculptural stone plinth, diagonal golden architectural light beam and subtle rim light",
    "Seoul Dosan boutique courtyard (daylight architectural)": "minimalist luxury flagship courtyard in Seoul Dosan with travertine facade, soft natural diffused daylight and refined architectural bokeh",
    "Seamless studio": "clean seamless warm off-white studio cyclorama, soft diffused key light with gentle editorial fill",
}
POSE_PRESETS = {
    "front": "standing facing the camera, arms relaxed at sides, upper body and garment fully visible",
    "three_quarter": "three-quarter turn toward the camera, one hand in trouser pocket, relaxed posture",
    "walking": "candid mid-stride walking toward the camera, natural movement in the fabric",
    "seated": "seated casually on a simple wooden stool, leaning slightly forward, forearms on knees",
}
ASPECT_PRESETS = {
    "1:1 Square (1024x1024)": (1024, 1024),
    "4:5 IG Feed (896x1152)": (896, 1152),
    "9:16 Reels/Stories (768x1344)": (768, 1344),
}

MODEL_PICK = "K-Editorial woman, early 20s (ash-blonde, glass-skin chic)" #@param ["K-Editorial woman, early 20s (ash-blonde, glass-skin chic)", "K-Editorial man, early 20s (handsome Seoul luxury look)", "East Asian woman, early 20s (clean minimalist beauty)", "East Asian man, early 20s (ash-brown hair, street-luxury)", "European woman, early 20s (Scandinavian runway)", "International man, early 20s (tall editorial streetwear)", "Custom (type below)"]
CUSTOM_MODEL_DESCRIPTION = "" #@param {type:"string"}
SETTING_PICK = "Luxury flagship showroom (travertine & champagne steel)" #@param ["Luxury flagship showroom (travertine & champagne steel)", "Luminous high-key editorial set (frosted glass & halo glow)", "Designer concrete gallery (micro-cement & warm beam)", "Seoul Dosan boutique courtyard (daylight architectural)", "Seamless studio"]
GARMENT_COLOR = "white" #@param {type:"string"}
BOTTOMS = "relaxed light-wash denim jeans" #@param {type:"string"}
RENDER_FRONT = True #@param {type:"boolean"}
RENDER_THREE_QUARTER = True #@param {type:"boolean"}
RENDER_WALKING = True #@param {type:"boolean"}
RENDER_SEATED = False #@param {type:"boolean"}
ASPECT_PRESET = "4:5 IG Feed (896x1152)" #@param ["1:1 Square (1024x1024)", "4:5 IG Feed (896x1152)", "9:16 Reels/Stories (768x1344)"]
MODEL_SEED = 777 #@param {type:"integer"}
LORA_SCALE = 0.9 #@param {type:"slider", min:0.5, max:1.3, step:0.05}
NUM_INFERENCE_STEPS = 28 #@param {type:"slider", min:20, max:40, step:2}
GUIDANCE_SCALE = 3.5 #@param {type:"slider", min:2.0, max:5.0, step:0.1}
CUSTOM_LORA_FILE = "" #@param {type:"string"}

def resolve_latest_lora(lora_dir: Path, custom_file: str = "") -> Path:
    if custom_file and custom_file.strip():
        custom_path = Path(custom_file.strip())
        if not custom_path.is_file():
            raise FileNotFoundError(f"❌ Specified LoRA file does not exist: {custom_path}")
        return custom_path
    if not lora_dir.exists():
        raise FileNotFoundError(f"❌ LoRA directory does not exist: {lora_dir}. Complete Step 3.2 first.")
    candidates = sorted(
        (p for p in lora_dir.rglob("*.safetensors") if p.is_file()),
        key=lambda p: (p.stat().st_mtime, p.name),
    )
    if not candidates:
        raise FileNotFoundError(f"❌ No trained .safetensors found in {lora_dir}. Complete Step 3.2 first.")
    return candidates[-1]

if MODEL_PICK.startswith("Custom"):
    model_desc = CUSTOM_MODEL_DESCRIPTION.strip()
    if not model_desc:
        raise ValueError("❌ MODEL_PICK is 'Custom' but CUSTOM_MODEL_DESCRIPTION is empty.")
else:
    model_desc = MODEL_PRESETS[MODEL_PICK]

pose_flags = {
    "front": RENDER_FRONT,
    "three_quarter": RENDER_THREE_QUARTER,
    "walking": RENDER_WALKING,
    "seated": RENDER_SEATED,
}
poses = [k for k, on in pose_flags.items() if on]
if not poses:
    raise ValueError("❌ Enable at least one RENDER_* pose checkbox.")

IMAGE_WIDTH, IMAGE_HEIGHT = ASPECT_PRESETS[ASPECT_PRESET]
setting_desc = SETTING_PRESETS[SETTING_PICK]
garment = f"{TRIGGER_WORD} {GARMENT_COLOR.strip()} {PRODUCT_CATEGORY}".replace("  ", " ")

lora_file = resolve_latest_lora(LORA_WEIGHTS_DIR, CUSTOM_LORA_FILE)
print(f"🎯 LoRA: {lora_file.name}")
print(f"🧍 Model: {model_desc}")
print(f"📍 Setting: {SETTING_PICK} | Poses: {poses} | {IMAGE_WIDTH}x{IMAGE_HEIGHT} | seed {MODEL_SEED}")

gc.collect()
torch.cuda.empty_cache()
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16)
pipe.load_lora_weights(str(lora_file.parent), weight_name=lora_file.name)
pipe.vae.enable_slicing()
pipe.vae.enable_tiling()
if vram_gb >= 38.0:
    pipe.to("cuda")
else:
    pipe.enable_model_cpu_offload()

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
model_slug = "".join(ch if ch.isalnum() else "_" for ch in (MODEL_PICK if not MODEL_PICK.startswith("Custom") else "custom")).strip("_").lower()
SHOT_DIR = OUTPUTS_DIR / "model_shots" / f"{model_slug}_{stamp}"
SHOT_DIR.mkdir(parents=True, exist_ok=True)

shots = []
try:
    for pose_key in poses:
        prompt = (
            f"commercial fashion e-commerce photo of {model_desc} wearing {garment}, "
            f"paired with {BOTTOMS.strip()}, {POSE_PRESETS[pose_key]}, {setting_desc}, "
            "garment fits naturally with realistic cotton drape and folds, chest logo clearly visible and sharp, "
            "85mm lens, photorealistic skin texture, high-end apparel lookbook"
        )
        print(f"📸 Rendering pose '{pose_key}'...")
        img = pipe(
            prompt=prompt,
            width=int(IMAGE_WIDTH),
            height=int(IMAGE_HEIGHT),
            num_inference_steps=int(NUM_INFERENCE_STEPS),
            guidance_scale=float(GUIDANCE_SCALE),
            joint_attention_kwargs={"scale": float(LORA_SCALE)},
            generator=torch.Generator(device="cpu").manual_seed(int(MODEL_SEED)),
        ).images[0]
        out_path = SHOT_DIR / f"{model_slug}_{pose_key}.png"
        img.save(out_path, format="PNG")
        shots.append({"pose": pose_key, "prompt": prompt, "file_path": str(out_path)})
finally:
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

manifest = {
    "project_name": PROJECT_NAME,
    "lora_weights": str(lora_file),
    "model_pick": MODEL_PICK,
    "model_description": model_desc,
    "setting": SETTING_PICK,
    "garment_color": GARMENT_COLOR,
    "seed": int(MODEL_SEED),
    "aspect_preset": ASPECT_PRESET,
    "resolution": [IMAGE_WIDTH, IMAGE_HEIGHT],
    "shots": shots,
}
(SHOT_DIR / "model_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

# Side-by-side pose strip for quick review / client pitch
strip_h = 640
tiles = []
for s in shots:
    with Image.open(s["file_path"]) as im:
        tiles.append(ImageOps.contain(im.convert("RGB"), (10_000, strip_h)))
strip = Image.new("RGB", (sum(t.width for t in tiles) + 24 * (len(tiles) + 1), strip_h + 48), (18, 20, 24))
x = 24
for t in tiles:
    strip.paste(t, (x, 24))
    x += t.width + 24
strip_path = SHOT_DIR / f"{model_slug}_pose_strip.png"
strip.save(strip_path, format="PNG")

print(f"\n✅ Saved {len(shots)} model shots to {SHOT_DIR}")
print(f"🖼️ Pose strip: {strip_path}")
try:
    from IPython.display import display
    preview = strip.copy()
    preview.thumbnail((1400, 700))
    display(preview)
except ImportError:
    pass
""",
            "step4-model",
            "4.2 Model Showcase: Pick Model, Setting & Poses",
        )
    )

    # ==============================================================================
    # STEP 5: CLIENT PITCH HELPER (PILLOW BEFORE VS AFTER GRID + DELIVERY ZIP)
    # ==============================================================================
    cells.append(
        md_cell(
            """
## Step 5: Client Pitch Helper & Delivery Bundle (`Pillow` + `ZIP`)
Automatically stitches your **Raw Smartphone Photos (`raw_photos`)** next to your **AI Commercial Studio Renders (`outputs`)** while preserving your generated aspect ratio (`1:1`, `4:5`, or `9:16`) and rendering Traditional Chinese headers cleanly:
1. `client_pitch_hero_pair.png` — High-impact **1-on-1 Before vs. After** split card (ideal for slide decks, LINE/WhatsApp, or email pitches).
2. `client_pitch_comparison_grid.png` — Multi-row **4-Scene Transformation Board** showcasing *Minimalist Studio*, *Warm Sunlight Wood*, *Marble Luxury Podium*, and *Outdoor Lifestyle* side by side against raw phone shots.
3. `client_delivery_{project_name}.zip` — Single-file client delivery package bundling `pitch_boards/`, `renders/`, and `manifest.json`.
""",
            "step5-md",
        )
    )

    cells.append(
        code_cell(
            r"""
#@title 5.1 Build "Before vs. After" Client Pitch Grids & Delivery ZIP
import json
import zipfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps
from IPython.display import display

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}

PITCH_BRAND_TITLE = "AI 商業棚拍視覺升級提案" #@param {type:"string"}
PITCH_SUBTITLE = "手機實拍原圖 (Raw Snapshot)  ->  品牌專屬 AI 商業攝影 (Studio Render)" #@param {type:"string"}
CARD_SIZE = 768 #@param [640, 768, 1024] {type:"raw"}
HERO_AFTER_SHOT_ID = "07_marble_carrara_gold" #@param ["01_studio_hero_cyclorama", "02_studio_geometric_plinth", "03_studio_monochrome_pastel", "04_wood_morning_sunbeams", "05_wood_artisan_linen", "06_wood_sunlit_interior", "07_marble_carrara_gold", "08_marble_nero_dramatic", "09_outdoor_botanical_terrace", "10_outdoor_coastal_horizon"]

# 1. Gather raw "Before" photos
raw_candidates = sorted([
    p for p in RAW_PHOTOS_DIR.iterdir()
    if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS and not p.name.startswith(".")
])
if not raw_candidates:
    raise FileNotFoundError(f"❌ No raw photos found in {RAW_PHOTOS_DIR} for the 'Before' column.")

# 2. Gather generated "After" photos from latest_manifest.json or OUTPUTS_DIR
manifest_file = OUTPUTS_DIR / "latest_manifest.json"
manifest_data = {}
after_items = []
if manifest_file.exists():
    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    for entry in manifest_data.get("images", []):
        p = Path(entry.get("file_path", ""))
        if not p.exists():
            p = Path(entry.get("latest_path", ""))
        if p.exists():
            after_items.append({"id": entry["id"], "scene": entry["scene"], "path": p})
else:
    for png in sorted(OUTPUTS_DIR.glob("[0-9][0-9]_*.png")):
        after_items.append({"id": png.stem, "scene": "AI Studio Render", "path": png})

if not after_items:
    raise FileNotFoundError(f"❌ No generated AI images found in {OUTPUTS_DIR}. Please run Step 4.1 first.")

# 3. Preserve generated aspect ratio instead of forcing square tiles
res = manifest_data.get("resolution")
if (
    isinstance(res, (list, tuple))
    and len(res) == 2
    and isinstance(res[0], (int, float))
    and isinstance(res[1], (int, float))
    and res[0] > 0
    and res[1] > 0
):
    target_w, target_h = int(res[0]), int(res[1])
else:
    with Image.open(after_items[0]["path"]) as sample_im:
        target_w, target_h = sample_im.size

tile_w = int(CARD_SIZE)
tile_h = max(64, int(round(CARD_SIZE * (target_h / target_w))))

CJK_FONT_CANDIDATES = {
    True: [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
    False: [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ],
}

def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in CJK_FONT_CANDIDATES[bool(bold)]:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()

def prepare_tile(img_path: Path, tw: int, th: int) -> Image.Image:
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (245, 245, 245, 255))
            im = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            im = im.convert("RGB")
        return ImageOps.fit(im, (tw, th), method=Image.Resampling.LANCZOS)

def draw_badge(canvas: Image.Image, xy: tuple[int, int], text: str, bg_color: tuple[int, int, int], text_color=(255, 255, 255)):
    draw = ImageDraw.Draw(canvas)
    badge_font = load_font(max(18, CARD_SIZE // 34), bold=True)
    bbox = draw.textbbox((0, 0), text, font=badge_font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 18, 10
    x0, y0 = xy
    rect = [x0, y0, x0 + tw + pad_x * 2, y0 + th + pad_y * 2]
    draw.rounded_rectangle(rect, radius=10, fill=bg_color)
    draw.text((x0 + pad_x, y0 + pad_y - bbox[1]), text, fill=text_color, font=badge_font)

def build_comparison_board(pairs: list[tuple[Path, dict]], output_path: Path, board_title: str, board_subtitle: str) -> Path:
    pad = 36
    col_gap = 28
    row_gap = 32
    header_h = 136
    footer_h = 56

    num_rows = len(pairs)
    board_w = pad * 2 + tile_w * 2 + col_gap
    board_h = header_h + num_rows * tile_h + (num_rows - 1) * row_gap + pad + footer_h

    board = Image.new("RGB", (board_w, board_h), color=(18, 20, 24))
    draw = ImageDraw.Draw(board)

    title_font = load_font(max(28, CARD_SIZE // 20), bold=True)
    sub_font = load_font(max(16, CARD_SIZE // 36), bold=False)
    footer_font = load_font(max(14, CARD_SIZE // 44), bold=False)

    # Header text
    draw.text((pad, 32), board_title, fill=(248, 250, 252), font=title_font)
    draw.text((pad, 32 + max(36, CARD_SIZE // 16)), board_subtitle, fill=(160, 170, 185), font=sub_font)

    for row_idx, (before_path, after_meta) in enumerate(pairs):
        y_top = header_h + row_idx * (tile_h + row_gap)
        x_left = pad
        x_right = pad + tile_w + col_gap

        before_tile = prepare_tile(before_path, tile_w, tile_h)
        after_tile = prepare_tile(after_meta["path"], tile_w, tile_h)

        # Subtle frame border around each photo
        draw.rounded_rectangle([x_left - 2, y_top - 2, x_left + tile_w + 2, y_top + tile_h + 2], radius=4, outline=(60, 65, 75), width=2)
        draw.rounded_rectangle([x_right - 2, y_top - 2, x_right + tile_w + 2, y_top + tile_h + 2], radius=4, outline=(212, 175, 55), width=2)

        board.paste(before_tile, (x_left, y_top))
        board.paste(after_tile, (x_right, y_top))

        draw_badge(board, (x_left + 18, y_top + 18), "BEFORE  |  Raw Phone Photo", bg_color=(45, 50, 60))
        draw_badge(board, (x_right + 18, y_top + 18), f"AFTER  |  AI Studio: {after_meta['scene']}", bg_color=(22, 101, 52))

    footer_text = f"Project: {PROJECT_NAME}   •   Resolution: {target_w}x{target_h}   •   Powered by FLUX.1-dev Custom Product LoRA ({TRIGGER_WORD})"
    draw.text((pad, board_h - footer_h + 14), footer_text, fill=(120, 130, 145), font=footer_font)

    board.save(output_path, format="PNG")
    return output_path

# A) Build 1x2 Hero Side-by-Side Pitch Card
hero_after = next((item for item in after_items if item["id"] == HERO_AFTER_SHOT_ID), after_items[0])
hero_pair_path = build_comparison_board(
    pairs=[(raw_candidates[0], hero_after)],
    output_path=OUTPUTS_DIR / "client_pitch_hero_pair.png",
    board_title=PITCH_BRAND_TITLE,
    board_subtitle=PITCH_SUBTITLE,
)

# B) Build 4-Scene Multi-Row Comparison Grid (1 showcase image per preset scene)
target_scenes = [
    "Minimalist Studio",
    "Warm Sunlight Wooden Table",
    "Marble Luxury Podium",
    "Outdoor Lifestyle",
]
selected_afters = []
for sc in target_scenes:
    match = next((item for item in after_items if item["scene"] == sc), None)
    if match:
        selected_afters.append(match)

# Fallback if custom scenes were used
if not selected_afters:
    selected_afters = after_items[: min(4, len(after_items))]

grid_pairs = [
    (raw_candidates[i % len(raw_candidates)], after_meta)
    for i, after_meta in enumerate(selected_afters)
]

full_grid_path = build_comparison_board(
    pairs=grid_pairs,
    output_path=OUTPUTS_DIR / "client_pitch_comparison_grid.png",
    board_title=f"{PITCH_BRAND_TITLE} — Multi-Scene Lookbook",
    board_subtitle=PITCH_SUBTITLE,
)

# C) Bundle pitch boards + renders + manifest into a single client delivery ZIP
DELIVERY_ZIP_PATH = OUTPUTS_DIR / f"client_delivery_{PROJECT_NAME}.zip"
seen_arcnames = set()
with zipfile.ZipFile(DELIVERY_ZIP_PATH, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
    for board_path in (hero_pair_path, full_grid_path):
        arc = f"pitch_boards/{board_path.name}"
        if board_path.exists() and arc not in seen_arcnames:
            zf.write(board_path, arcname=arc)
            seen_arcnames.add(arc)

    if manifest_file.exists():
        zf.write(manifest_file, arcname="manifest.json")
        seen_arcnames.add("manifest.json")

    for item in after_items:
        img_p = Path(item["path"])
        arc = f"renders/{img_p.name}"
        if img_p.exists() and arc not in seen_arcnames:
            zf.write(img_p, arcname=arc)
            seen_arcnames.add(arc)

print(f"✅ Saved 1-on-1 Hero Pitch Card   : {hero_pair_path} ({tile_w}x{tile_h} tiles)")
print(f"✅ Saved 4-Scene Comparison Grid : {full_grid_path}")
print(f"📦 Saved Client Delivery Bundle  : {DELIVERY_ZIP_PATH}\n")

# Inline preview in Colab
preview_hero = Image.open(hero_pair_path)
preview_hero.thumbnail((1100, 1100))
display(preview_hero)
""",
            "step5-pitch",
            "5.1 Build Before vs. After Client Pitch Grids & Delivery ZIP",
        )
    )

    # ==============================================================================
    # STEP 6 (OPTIONAL): ZERO-LOCAL-MEMORY GRADIO STUDIO WEB UI IN COLAB
    # ==============================================================================
    cells.append(
        md_cell(
            """
## Step 6 (Optional): Interactive Gradio Web UI (Runs on Colab GPU — 0 MB Local RAM)
Want an interactive browser UI to dial in custom scenes, aspect presets (`1:1`, `4:5`, `9:16`), seeds, or LoRA weights without using any local computer memory? Run the cell below to launch a temporary **Gradio Studio Web UI** hosted directly on your Colab GPU with automatic saving to `/MyDrive/AI_Studio/{project_name}/outputs/gradio_renders/`.
""",
            "step6-md",
        )
    )

    cells.append(
        code_cell(
            r"""
#@title 6.1 Launch Interactive Gradio Product Studio (Optional)
LAUNCH_GRADIO_UI = False #@param {type:"boolean"}
CUSTOM_LORA_FILE = "" #@param {type:"string"}

if not LAUNCH_GRADIO_UI:
    print("ℹ️ Gradio UI skipped. Check 'LAUNCH_GRADIO_UI' and run this cell anytime you want an interactive Web UI on Colab.")
else:
    !pip install -q gradio
    import gc
    from datetime import datetime
    from pathlib import Path
    import gradio as gr
    import torch
    from diffusers import FluxPipeline

    ASPECT_PRESETS = {
        "1:1 Square (1024x1024)": (1024, 1024),
        "4:5 IG Feed (896x1152)": (896, 1152),
        "9:16 Reels/Stories (768x1344)": (768, 1344),
    }

    def resolve_latest_lora(lora_dir: Path, custom_file: str = "") -> Path:
        if custom_file and custom_file.strip():
            custom_path = Path(custom_file.strip())
            if not custom_path.is_file():
                raise FileNotFoundError(f"❌ Specified LoRA file does not exist: {custom_path}")
            return custom_path
        if not lora_dir.exists():
            raise FileNotFoundError(
                f"❌ LoRA directory does not exist: {lora_dir}. Run Step 3.2 first."
            )
        candidates = sorted(
            (p for p in lora_dir.rglob("*.safetensors") if p.is_file()),
            key=lambda p: (p.stat().st_mtime, p.name),
        )
        if not candidates:
            raise FileNotFoundError(f"❌ No trained .safetensors found in {lora_dir}. Run Step 3.2 first.")
        return candidates[-1]

    active_lora = resolve_latest_lora(LORA_WEIGHTS_DIR, CUSTOM_LORA_FILE)

    gc.collect()
    torch.cuda.empty_cache()

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    ui_pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16)
    ui_pipe.load_lora_weights(str(active_lora.parent), weight_name=active_lora.name)
    ui_pipe.vae.enable_slicing()
    ui_pipe.vae.enable_tiling()
    if vram_gb >= 38.0:
        ui_pipe.to("cuda")
    else:
        ui_pipe.enable_model_cpu_offload()

    GRADIO_OUT_DIR = OUTPUTS_DIR / "gradio_renders"
    GRADIO_OUT_DIR.mkdir(parents=True, exist_ok=True)

    PRESET_TEMPLATES = {
        "Minimalist Studio": f"high-end commercial hero product photography of {TRIGGER_WORD} {PRODUCT_CATEGORY}, seamless matte off-white studio cyclorama, soft diffused key light, crisp label details, 85mm lens",
        "Warm Sunlight Wooden Table": f"lifestyle commercial product photo of {TRIGGER_WORD} {PRODUCT_CATEGORY} on a natural oak wooden table, golden hour morning sunlight through window blinds, creamy bokeh",
        "Marble Luxury Podium": f"ultra-luxury commercial product photography of {TRIGGER_WORD} {PRODUCT_CATEGORY} on a polished white Carrara marble podium with subtle champagne-gold trim, soft caustic reflections, 8k",
        "Outdoor Lifestyle": f"fresh outdoor lifestyle product photography of {TRIGGER_WORD} {PRODUCT_CATEGORY} on a travertine stone ledge in a sunlit botanical garden, natural daylight, shallow depth of field",
    }

    def apply_preset(scene_name: str) -> str:
        return PRESET_TEMPLATES.get(scene_name, "")

    def render_studio_shot(prompt: str, lora_scale: float, steps: int, guidance: float, seed: int, aspect_preset: str):
        width, height = ASPECT_PRESETS.get(aspect_preset, (1024, 1024))
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        img = ui_pipe(
            prompt=prompt,
            width=int(width),
            height=int(height),
            num_inference_steps=int(steps),
            guidance_scale=float(guidance),
            joint_attention_kwargs={"scale": float(lora_scale)},
            generator=gen,
        ).images[0]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = GRADIO_OUT_DIR / f"studio_{ts}_seed{int(seed)}.png"
        img.save(save_path, format="PNG")
        return img, f"Saved to Google Drive ({width}x{height}): {save_path}"

    with gr.Blocks(title=f"AI Product Studio — {PROJECT_NAME}") as demo:
        gr.Markdown(f"## 🛍️ AI Commercial Product Studio (`{PROJECT_NAME}` | Trigger: `{TRIGGER_WORD}` | LoRA: `{active_lora.name}`)")
        with gr.Row():
            with gr.Column(scale=1):
                preset_dd = gr.Dropdown(choices=list(PRESET_TEMPLATES.keys()), value="Minimalist Studio", label="Scene Preset")
                prompt_box = gr.Textbox(value=PRESET_TEMPLATES["Minimalist Studio"], lines=4, label="Commercial Prompt")
                preset_dd.change(fn=apply_preset, inputs=preset_dd, outputs=prompt_box)
                aspect_dd = gr.Dropdown(choices=list(ASPECT_PRESETS.keys()), value="1:1 Square (1024x1024)", label="Aspect Ratio Preset")
                lora_slider = gr.Slider(0.5, 1.3, value=0.95, step=0.05, label="LoRA Scale")
                steps_slider = gr.Slider(20, 40, value=28, step=2, label="Inference Steps")
                cfg_slider = gr.Slider(2.0, 5.0, value=3.5, step=0.1, label="Guidance Scale")
                seed_num = gr.Number(value=2026, precision=0, label="Seed")
                run_btn = gr.Button("✨ Generate Studio Photo", variant="primary")
            with gr.Column(scale=1):
                out_img = gr.Image(type="pil", label="Rendered Product Photo")
                status_txt = gr.Textbox(label="Google Drive Save Status", interactive=False)

        run_btn.click(
            fn=render_studio_shot,
            inputs=[prompt_box, lora_slider, steps_slider, cfg_slider, seed_num, aspect_dd],
            outputs=[out_img, status_txt],
        )

    demo.launch(share=True, debug=False)
""",
            "step6-gradio",
            "6.1 Launch Interactive Gradio Product Studio (Optional)",
        )
    )

    # ==============================================================================
    # STEP 7: OPEN-SOURCE IMAGE-TO-VIDEO COMMERCIAL CLIP (WAN 2.1 I2V / LTX-VIDEO)
    # ==============================================================================
    cells.append(
        md_cell(
            """
## Step 7: Open-Source Image-to-Video Commercial Clip (`Wan 2.1 I2V` / `LTX-Video`)
Turns your sharp, product-accurate render from **Step 4.2 (Model Lookbook)** or **Step 4.1 (Product Scene)** into a 3–5 second `.mp4` commercial video clip for IG Reels, TikTok, or product pages using a locked first frame (so chest logos, embroidery, and packaging geometry stay crisp at frame 0):
- **`Wan 2.1 I2V 14B`** (`Wan-AI/Wan2.1-I2V-14B-480P-Diffusers`): Highest open-source human motion & fabric drape realism; uses `float32` CLIP/VAE + `enable_model_cpu_offload()` + VAE tiling to fit safely inside Colab L4 (22.5 GB) and A100 GPUs (~5–9 mins per clip).
- **`LTX-Video 2B`** (`Lightricks/LTX-Video`): Lightweight 2B DiT video engine for fast motion previews on Colab L4 (~1–2 mins per clip).
- Saves `.mp4` clips and `video_manifest.json` directly to `/MyDrive/AI_Studio/{project_name}/outputs/video_clips/` and previews inline.
""",
            "step7-video-md",
        )
    )

    cells.append(
        code_cell(
            r"""
#@title 7.1 Animate Locked First-Frame Render into Commercial MP4 Video
!pip install -q -U imageio imageio-ffmpeg av opencv-python-headless

import gc
import json
from base64 import b64encode
from datetime import datetime
from pathlib import Path
import torch
from PIL import Image, ImageOps

VIDEO_ENGINE_PRESETS = {
    "Wan 2.1 I2V 14B (Best fabric & human realism, ~5-9 min)": {
        "repo_id": "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
        "arch": "wan",
        "fps": 16,
        "max_area": 399360,  # 480 * 832
        "mod_val": 16,
        "steps": 30,
        "guidance": 5.0,
    },
    "LTX-Video 2B (Fast L4 motion preview, ~1-2 min)": {
        "repo_id": "Lightricks/LTX-Video",
        "arch": "ltx",
        "fps": 24,
        "max_area": 393216,  # 512 * 768
        "mod_val": 32,
        "steps": 40,
        "guidance": 3.0,
    },
}

SOURCE_FRAME_MODES = {
    "Latest Step 4.2 Model Shot (Apparel Lookbook)": "model_shot",
    "Latest Step 4.1 Product Scene (Still-Life)": "product_scene",
    "Custom Image Path (Use CUSTOM_FIRST_FRAME_PATH)": "custom",
}

DURATION_PRESETS = {
    "~3 sec Fast Clip": {"wan_frames": 49, "ltx_frames": 73},
    "~5 sec Standard Reels Clip": {"wan_frames": 81, "ltx_frames": 121},
}

MOTION_PRESETS = {
    "Editorial slow push-in & subtle model gaze (Apparel)": (
        "high-end luxury fashion campaign video, slow smooth 85mm camera push-in, "
        "the model maintains natural eye contact with subtle poised breathing and gentle shoulder micro-movement, "
        "realistic heavyweight cotton fabric drape, chest emblem stays sharp and undistorted, soft architectural gallery lighting"
    ),
    "Luxury boutique parallax & fabric sway (Apparel)": (
        "cinematic fashion lookbook video, gentle lateral parallax camera glide inside luxury flagship showroom, "
        "subtle natural movement in hair and garment folds, composed high-fashion expression, creamy shallow depth of field bokeh"
    ),
    "Product podium slow cinematic arc (Still-Life)": (
        "commercial studio product showcase video, the product remains completely stationary and rigid on the display podium "
        "while the camera glides in a smooth slow parallax arc, subtle shifting light reflections across marble and glass, tack-sharp details"
    ),
    "Sunlit shadow breeze across tabletop (Still-Life)": (
        "warm editorial lifestyle product video, product stays still in sharp focus while dappled golden morning sunlight "
        "and soft window shadows sway gently across the surface, tranquil luxury commercial atmosphere"
    ),
    "Custom motion prompt (type below)": "",
}

VIDEO_ENGINE = "Wan 2.1 I2V 14B (Best fabric & human realism, ~5-9 min)" #@param ["Wan 2.1 I2V 14B (Best fabric & human realism, ~5-9 min)", "LTX-Video 2B (Fast L4 motion preview, ~1-2 min)"]
SOURCE_FRAME_MODE = "Latest Step 4.2 Model Shot (Apparel Lookbook)" #@param ["Latest Step 4.2 Model Shot (Apparel Lookbook)", "Latest Step 4.1 Product Scene (Still-Life)", "Custom Image Path (Use CUSTOM_FIRST_FRAME_PATH)"]
STILL_LIFE_SCENE_ID = "07_marble_carrara_gold" #@param ["01_studio_hero_cyclorama", "02_studio_geometric_plinth", "03_studio_monochrome_pastel", "04_wood_morning_sunbeams", "05_wood_artisan_linen", "06_wood_sunlit_interior", "07_marble_carrara_gold", "08_marble_nero_dramatic", "09_outdoor_botanical_terrace", "10_outdoor_coastal_horizon"]
CUSTOM_FIRST_FRAME_PATH = "" #@param {type:"string"}
CLIP_DURATION_PRESET = "~3 sec Fast Clip" #@param ["~3 sec Fast Clip", "~5 sec Standard Reels Clip"]
CAMERA_MOTION_PICK = "Editorial slow push-in & subtle model gaze (Apparel)" #@param ["Editorial slow push-in & subtle model gaze (Apparel)", "Luxury boutique parallax & fabric sway (Apparel)", "Product podium slow cinematic arc (Still-Life)", "Sunlit shadow breeze across tabletop (Still-Life)", "Custom motion prompt (type below)"]
CUSTOM_MOTION_PROMPT = "" #@param {type:"string"}
VIDEO_SEED = 2026 #@param {type:"integer"}

def resolve_first_frame_image(
    outputs_dir: Path,
    mode_key: str,
    still_scene_id: str = "07_marble_carrara_gold",
    custom_path: str = "",
) -> Path:
    mode = SOURCE_FRAME_MODES[mode_key]
    if mode == "custom":
        if not custom_path or not custom_path.strip():
            raise ValueError("❌ SOURCE_FRAME_MODE is Custom, but CUSTOM_FIRST_FRAME_PATH is empty.")
        p = Path(custom_path.strip())
        if not p.is_file():
            raise FileNotFoundError(f"❌ Custom first-frame image not found: {p}")
        return p

    if mode == "model_shot":
        model_dir = outputs_dir / "model_shots"
        if model_dir.exists():
            model_imgs = sorted(
                (
                    p for p in model_dir.rglob("*.png")
                    if p.is_file() and not p.name.endswith("_pose_strip.png") and "lookbook" not in p.name
                ),
                key=lambda p: (p.stat().st_mtime, p.name),
            )
            if model_imgs:
                return model_imgs[-1]
        print("ℹ️ No Step 4.2 model shot found; falling back to Step 4.1 product scene.")

    preferred = outputs_dir / f"{still_scene_id}.png"
    if preferred.is_file():
        return preferred

    scene_imgs = sorted(
        (p for p in outputs_dir.glob("[0-9][0-9]_*.png") if p.is_file()),
        key=lambda p: (p.stat().st_mtime, p.name),
    )
    if scene_imgs:
        return scene_imgs[-1]

    raise FileNotFoundError(
        f"❌ No rendered first-frame images found in {outputs_dir}. Run Step 4.1 or Step 4.2 first, or set CUSTOM_FIRST_FRAME_PATH."
    )

def compute_video_dimensions(img_w: int, img_h: int, max_area: int, mod_val: int) -> tuple[int, int]:
    if img_w <= 0 or img_h <= 0 or mod_val <= 0:
        raise ValueError(f"Invalid image/mod dimensions: {(img_w, img_h, mod_val)}")
    aspect = img_h / img_w
    vid_h = max(mod_val, int(round((max_area * aspect) ** 0.5) // mod_val * mod_val))
    vid_w = max(mod_val, int(round((max_area / aspect) ** 0.5) // mod_val * mod_val))
    return vid_w, vid_h

if CAMERA_MOTION_PICK.startswith("Custom"):
    motion_prompt = CUSTOM_MOTION_PROMPT.strip()
    if not motion_prompt:
        raise ValueError("❌ CAMERA_MOTION_PICK is 'Custom' but CUSTOM_MOTION_PROMPT is empty.")
else:
    motion_prompt = MOTION_PRESETS[CAMERA_MOTION_PICK]

negative_motion_prompt = (
    "Bright overexposed tones, static frozen frame, blurred or morphing logo, distorted text, "
    "warped face, extra limbs, jittery camera shake, watermark, subtitles, worst quality, low quality"
)

engine_cfg = VIDEO_ENGINE_PRESETS[VIDEO_ENGINE]
dur_cfg = DURATION_PRESETS[CLIP_DURATION_PRESET]
num_frames = dur_cfg["wan_frames"] if engine_cfg["arch"] == "wan" else dur_cfg["ltx_frames"]

first_frame_path = resolve_first_frame_image(
    OUTPUTS_DIR,
    SOURCE_FRAME_MODE,
    still_scene_id=STILL_LIFE_SCENE_ID,
    custom_path=CUSTOM_FIRST_FRAME_PATH,
)

with Image.open(first_frame_path) as raw_first:
    first_im = ImageOps.exif_transpose(raw_first).convert("RGB")
    vid_w, vid_h = compute_video_dimensions(
        first_im.width,
        first_im.height,
        max_area=int(engine_cfg["max_area"]),
        mod_val=int(engine_cfg["mod_val"]),
    )
    cond_image = ImageOps.fit(first_im, (vid_w, vid_h), method=Image.Resampling.LANCZOS)

print(f"🎬 Engine      : {VIDEO_ENGINE} ({engine_cfg['repo_id']})")
print(f"🖼️ First Frame : {first_frame_path}")
print(f"📐 Video Spec  : {vid_w}x{vid_h} | {num_frames} frames @ {engine_cfg['fps']} FPS")
print(f"🎥 Motion      : {motion_prompt}")

gc.collect()
torch.cuda.empty_cache()
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

VIDEO_OUT_DIR = OUTPUTS_DIR / "video_clips"
VIDEO_OUT_DIR.mkdir(parents=True, exist_ok=True)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
mp4_path = VIDEO_OUT_DIR / f"{PROJECT_NAME}_{engine_cfg['arch']}_{stamp}.mp4"

from diffusers.utils import export_to_video

video_pipe = None
try:
    if engine_cfg["arch"] == "wan":
        from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
        from transformers import CLIPVisionModel

        repo_id = engine_cfg["repo_id"]
        # Float32 CLIP image_encoder & Wan VAE prevent black frames / color banding during decoding
        image_encoder = CLIPVisionModel.from_pretrained(repo_id, subfolder="image_encoder", torch_dtype=torch.float32)
        vae = AutoencoderKLWan.from_pretrained(repo_id, subfolder="vae", torch_dtype=torch.float32)
        video_pipe = WanImageToVideoPipeline.from_pretrained(
            repo_id,
            vae=vae,
            image_encoder=image_encoder,
            torch_dtype=torch.bfloat16,
        )
        video_pipe.vae.enable_tiling()
        if vram_gb >= 70.0:
            video_pipe.to("cuda")
        else:
            video_pipe.enable_model_cpu_offload()

        frames = video_pipe(
            image=cond_image,
            prompt=motion_prompt,
            negative_prompt=negative_motion_prompt,
            width=int(vid_w),
            height=int(vid_h),
            num_frames=int(num_frames),
            num_inference_steps=int(engine_cfg["steps"]),
            guidance_scale=float(engine_cfg["guidance"]),
            generator=torch.Generator(device="cpu").manual_seed(int(VIDEO_SEED)),
        ).frames[0]
    else:
        from diffusers import LTXImageToVideoPipeline

        video_pipe = LTXImageToVideoPipeline.from_pretrained(
            engine_cfg["repo_id"],
            torch_dtype=torch.bfloat16,
        )
        video_pipe.vae.enable_tiling()
        if vram_gb >= 22.0:
            video_pipe.to("cuda")
        else:
            video_pipe.enable_model_cpu_offload()

        frames = video_pipe(
            image=cond_image,
            prompt=motion_prompt,
            negative_prompt=negative_motion_prompt,
            width=int(vid_w),
            height=int(vid_h),
            num_frames=int(num_frames),
            num_inference_steps=int(engine_cfg["steps"]),
            guidance_scale=float(engine_cfg["guidance"]),
            generator=torch.Generator(device="cpu").manual_seed(int(VIDEO_SEED)),
        ).frames[0]

    export_to_video(frames, str(mp4_path), fps=int(engine_cfg["fps"]))
finally:
    del video_pipe
    gc.collect()
    torch.cuda.empty_cache()

video_manifest = {
    "project_name": PROJECT_NAME,
    "engine": VIDEO_ENGINE,
    "repo_id": engine_cfg["repo_id"],
    "first_frame": str(first_frame_path),
    "resolution": [vid_w, vid_h],
    "num_frames": num_frames,
    "fps": engine_cfg["fps"],
    "seed": int(VIDEO_SEED),
    "motion_prompt": motion_prompt,
    "mp4_path": str(mp4_path),
}
(VIDEO_OUT_DIR / f"{mp4_path.stem}_manifest.json").write_text(
    json.dumps(video_manifest, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print(f"\n✅ Saved commercial video clip to Google Drive: {mp4_path}")
try:
    from IPython.display import HTML, display
    b64_mp4 = b64encode(mp4_path.read_bytes()).decode("ascii")
    display(
        HTML(
            f'<video width="{min(540, vid_w)}" controls autoplay loop muted playsinline style="border-radius:10px;">'
            f'<source src="data:video/mp4;base64,{b64_mp4}" type="video/mp4"></video>'
        )
    )
except Exception:
    pass
""",
            "step7-video",
            "7.1 Animate Locked First-Frame Render into Commercial MP4 Video",
        )
    )

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "L4",
                "machine_shape": "hm",
                "name": "ecommerce_lora_pipeline.ipynb",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render_notebook_json() -> str:
    return json.dumps(build_notebook_dict(), indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify byte-level sync for ecommerce_lora_pipeline.ipynb."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify ecommerce_lora_pipeline.ipynb matches the generated output without modifying disk.",
    )
    parser.add_argument(
        "--notebook",
        type=Path,
        default=DEFAULT_NB_PATH,
        help="Target .ipynb path (defaults to repo ecommerce_lora_pipeline.ipynb).",
    )
    args = parser.parse_args(argv)

    expected = render_notebook_json()
    target_path: Path = args.notebook

    if args.check:
        if not target_path.is_file():
            print(f"❌ Notebook file not found: {target_path}", file=sys.stderr)
            return 1
        actual = target_path.read_text(encoding="utf-8")
        if actual != expected:
            print(
                f"❌ {target_path} is out of sync with scripts/build_notebook.py. "
                "Run `python3 scripts/build_notebook.py` to regenerate.",
                file=sys.stderr,
            )
            return 1
        print(f"✅ {target_path.name} is byte-identical to scripts/build_notebook.py.")
        return 0

    nb_dict = json.loads(expected)
    target_path.write_text(expected, encoding="utf-8")
    print(f"Successfully built and syntax-checked {target_path} with {len(nb_dict['cells'])} cells.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
