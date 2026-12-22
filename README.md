# 🛍️ 電商商品攝影 AI 工作流（FLUX.1-dev LoRA 自動化生產線）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kaho526/ecommerce-lora-pipeline/blob/main/ecommerce_lora_pipeline.ipynb)

這是一套專為**電商代營運、品牌設計工作室與商業攝影提案**打造的端到端 Google Colab 自動化工作流（[`ecommerce_lora_pipeline.ipynb`](./ecommerce_lora_pipeline.ipynb)）。

只需準備 **5–15 張手機實拍的商品原圖**（支援 iPhone `.HEIC` 原檔直傳），即可在 Google Colab（L4 或 A100 GPU）上於 **15–25 分鐘內**完成專屬商品的 **FLUX.1-dev LoRA 模型訓練**，依 `1:1 / 4:5 / 9:16` 電商比例批次產出 **10 張跨場景商業攝影圖**、**支援繁體中文排版的 Before / After 提案對比看板**，以及一鍵打包好的 **`client_delivery_{project_name}.zip` 客戶交付壓縮檔**（**0 MB 本機 RAM/VRAM 負擔**）。

> 💾 **一鍵開啟並儲存至您的 Google Drive：**
> 1. 點擊上方 **「Open in Colab」** 徽章，直接從 GitHub 在 Google Colab 開啟此工作流。
> 2. 在 Colab 左上角選單點擊 **「檔案 (File) → 在雲端硬碟中儲存副本 (Save a copy in Drive)」**，即可將專屬副本永久保存在您的 Google Drive 中隨時重複使用。

---

## 🔒 資料隱私與儲存邊界（公開程式碼 vs. 私人商品照片）

本公開儲存庫（Public Repo）**僅存放乾淨的 LoRA 微調與推論程式碼**，並已透過 [`.gitignore`](./.gitignore) 與自動化檢查腳本 [`scripts/verify.py`](./scripts/verify.py) 嚴格攔截所有圖片、模型權重、交付壓縮包與金鑰：

- **GitHub 公開儲存庫**：僅包含 [`ecommerce_lora_pipeline.ipynb`](./ecommerce_lora_pipeline.ipynb)、建置/驗證腳本與文件，**絕不上傳任何個人或客戶照片**。
- **Google Drive 雲端專案庫**：所有訓練原圖、LoRA `.safetensors` 權重、生成成品與 `.zip` 交付包皆隔離儲存於您的私人雲端硬碟 `/MyDrive/AI_Studio/{project_name}/`。
- **本機專案備份區（Git 自動忽略）**：若您在本機電腦整理各專案照片，請統一放入 `./projects/{project_name}/` 資料夾內（該目錄已被 `.gitignore` 完整排除，不會被誤推上 GitHub）。

---

## ✨ 核心功能亮點

1. **Google Drive 雲端資料夾無縫整合**
   - 自動掛載 Google Drive 並建立標準化專案目錄，確保訓練權重與產出圖片永久保存，不怕 Colab 斷線遺失：
     ```text
     /MyDrive/AI_Studio/{project_name}/
     ├── raw_photos/         # 放置 5–15 張手機拍攝原圖（支援 JPG/PNG/WEBP/iPhone HEIC，原檔不覆蓋）
     ├── prepared_dataset/   # 自動縮放與標註完成的訓練資料集備份（.png + .txt）
     ├── lora_weights/       # 訓練完成的 FLUX.1-dev LoRA 權重檔（.safetensors）
     └── outputs/            # 10 張商業成品圖、繁中提案對比卡與 client_delivery_{project_name}.zip
     ```
2. **iPhone `.HEIC` 原圖直傳與智慧自動標註（Auto-Captioning）**
   - 內建 `pillow-heif` 解碼支援，iPhone 拍完的 `.HEIC` / `.HEIF` 照片可直接上傳免轉檔；自動修正 EXIF 旋轉方向並將透明背景（RGBA）平滑合成至純白底。
   - 支援保留商品長寬比縮放至 `1024px`（適配 FLUX 原生多比例 Bucketing，避免瘦長瓶身或寬盒被裁切）。
   - 內建 `Salesforce/blip-image-captioning-large` 自動看圖生成乾淨描述並加上觸發詞（預設 `TOK_PRODUCT`）與品類前綴；完成後**自動卸載模型並釋放 100% GPU VRAM**。
3. **針對 Colab A100 / L4 最佳化的極速 LoRA 訓練（`ostris/ai-toolkit`）**
   - 採用 `8-bit Quantization`、`adamw8bit`、`Gradient Checkpointing`、`Latent Disk Caching` 與 `bf16` 混合精度。
   - 自動偵測硬體規格動態調整參數（A100 自動啟用 `batch_size=2`，L4 採用 `batch_size=1`），預設 `800 steps`（Rank 16），約 **15–25 分鐘**即可收斂出細節精準的商品 LoRA。
4. **電商三大黃金比例 × 4 大商業場景批次生成（`diffusers`）**
   - 依檔案修改時間（`mtime`）自動鎖定最新 `.safetensors` 訓練權重（即使中途斷線重跑也不會誤載入舊版權重），並自動切換 A100 全速模式或 L4 `enable_model_cpu_offload()` 防爆顯存模式。
   - 內建電商與社群常用長寬比選單（`ASPECT_PRESET`）：
     - `1:1 Square (1024x1024)`：蝦皮 / 品牌官網商品主圖
     - `4:5 IG Feed (896x1152)`：Instagram 貼文滿版直式視覺
     - `9:16 Reels/Stories (768x1344)`：IG 限時動態 / Reels / 短影音封面
   - 一鍵批次產出 **10 張高解析度商業攝影圖**，涵蓋四大場景（皆可自由修改 Prompt）：
     - **極簡攝影棚（Minimalist Studio）** × 3 張（無縫白棚主視覺、幾何石膏展台光影、莫蘭迪色塊陳列）
     - **溫暖陽光木桌（Warm Sunlight Wooden Table）** × 3 張（晨光百葉窗光影、胡桃木桌配亞麻布藝、北歐日照居家氛圍）
     - **奢華大理石展台（Marble Luxury Podium）** × 2 張（卡拉拉白大理石鑲金邊、黑金花大理石精品專櫃光效）
     - **戶外自然生活感（Outdoor Lifestyle）** × 2 張（地中海陽光石材露台與綠植、海岸石灰岩自然天光）
5. **繁體中文提案對比看板與一鍵交付打包（`Pillow` + `ZIP`）**
   - 自動安裝並優先載入繁體中文字型（Colab `Noto Sans CJK` / macOS 系統字體），支援自訂繁體中文品牌提案標題，不會出現缺字方塊（Tofu）。
   - 自動保留生成圖原始比例（例如 `4:5` 或 `9:16` 直式圖卡不會被硬裁成正方形），輸出三項交付資產：
     - `client_pitch_hero_pair.png`：**1 對 1 單張前後對比卡**（適合簡報封面、LINE / WhatsApp 快速提案）。
     - `client_pitch_comparison_grid.png`：**四大場景完整對比看板**（一次展示商品跨風格商業轉換效果）。
     - `client_delivery_{project_name}.zip`：**客戶交付壓縮包**（自動整理好 `pitch_boards/`、`renders/` 與 `manifest.json`，下載即可直接交付客戶）。

---

## 🚀 事前準備（首次使用必讀）

在將 Notebook 開啟於 Google Colab 執行前，請先完成以下 3 個步驟：

### 1. 申請 FLUX.1-dev 模型授權（免費）
`black-forest-labs/FLUX.1-dev` 為 Hugging Face 上的受保護（Gated）模型：
1. 登入您的 [Hugging Face 帳號](https://huggingface.co/)。
2. 前往 [black-forest-labs/FLUX.1-dev 模型頁面](https://huggingface.co/black-forest-labs/FLUX.1-dev)。
3. 點擊同意授權條款（Accept License），通過後即可立即存取。

### 2. 建立 Hugging Face Access Token
1. 前往 [Hugging Face Settings -> Access Tokens](https://huggingface.co/settings/tokens)。
2. 建立一組權限為 **Read** 的 Token。
3. *（選用但推薦）* 在 Google Colab 左側欄點擊 **鑰匙圖示（Secrets / 密鑰）**，新增名稱為 `HF_TOKEN` 的密鑰並貼上 Token，開啟「Notebook 存取權」。若未設定密鑰，執行時也會安全地彈出隱藏輸入框請您貼上。

### 3. 選擇 Google Colab GPU 執行階段
開啟 Colab 後，點擊上方選單 **「執行階段 (Runtime)」 → 「變更執行階段類型 (Change runtime type)」**：
- **硬體加速器**：請選擇 **`L4 GPU`**（22.5 GB VRAM，性價比最高）或 **`A100 GPU`**（40/80 GB VRAM，速度最快）。
- ⚠️ *不建議使用免費版 T4 GPU（15 GB VRAM），容易在載入 FLUX 模型時發生記憶體不足（OOM）。*

---

## 📖 逐步操作教學

將 [`ecommerce_lora_pipeline.ipynb`](./ecommerce_lora_pipeline.ipynb) 於 [Google Colab](https://colab.research.google.com/) 開啟後，由上往下依序點擊每個儲存格（Cell）執行即可：

| 步驟 | Notebook 區塊 | 操作說明 |
| :--- | :--- | :--- |
| **Step 0** | **環境檢查與 HF 驗證** | 執行 `0.1` 確認抓到 L4 / A100 並安裝 `fonts-noto-cjk` 繁中字型、`pillow-heif` 與核心套件；執行 `0.2` 驗證 Hugging Face Token 與 `FLUX.1-dev` 存取權限。 |
| **Step 1** | **掛載 Google Drive** | 填入 `PROJECT_NAME`（如 `lumina_serum_v1`）、`TRIGGER_WORD`（預設 `TOK_PRODUCT`）與 `PRODUCT_CATEGORY`（英文商品外觀簡述）。可勾選 `UPLOAD_PHOTOS_NOW` 直接上傳 `.jpg / .png / .webp / .heic` 手機原圖，或將照片放入雲端硬碟的 `raw_photos/`。 |
| **Step 2** | **自動縮放與 BLIP 標註** | 自動解碼並處理 `raw_photos/` 內的 5–15 張照片，生成 `1024px` 訓練圖與包含觸發詞的 `.txt` 標註檔，完成後釋放 BLIP 顯存。 |
| **Step 3** | **啟動 LoRA 訓練** | `3.1` 自動部署 `ostris/ai-toolkit`；`3.2` 自動產生 YAML 設定檔並開始訓練（預設 `800` 步，L4 / A100 約需 **15–25 分鐘**）。訓練權重即時寫入 Google Drive 的 `lora_weights/`。 |
| **Step 4** | **批次生成 10 張商業圖** | 選擇 `ASPECT_PRESET`（`1:1`、`4:5` 或 `9:16`），自動依 `mtime` 載入最新 LoRA 權重渲染 4 大場景共 10 張商業作品，並寫入 `generation_manifest.json`。 |
| **Step 4.2** | **模特兒穿搭棚拍（服飾類）** | 用下拉選單挑年輕高顏值模特兒（韓系冷調淺金髮水光肌女模、韓系精品帥氣男模等 6 種時尚預設或自訂描述）、品牌感大片空間（精品洞石旗艦店 / 發光霧面玻璃攝影棚 / 設計師微水泥藝廊 / 首爾島山旗艦庭院）與姿勢，同一 `MODEL_SEED` 維持五官氣質連貫，成品存入 `outputs/model_shots/`。 |
| **Step 5** | **繁中提案看板與 ZIP 交付包** | 可自訂繁體中文提案主副標，依實際生成比例拼接 **Before vs. After 提案圖卡**，並自動打包 `client_delivery_{project_name}.zip` 至 `outputs/`。 |
| **Step 6** | **雲端 Gradio 網頁介面（選用）** | 勾選 `LAUNCH_GRADIO_UI` 即可在 Colab GPU 上啟動互動式 Web UI（支援 `1:1 / 4:5 / 9:16` 比例選單與 `.gradio.live` 分享網址），產出圖片自動存回 Google Drive。 |
| **Step 7** | **開源圖生影片動態短片（I2V）** | 內建 **`Wan 2.1 I2V 14B`**（最高人物眼神呼吸感與布料垂墜真實度）與 **`LTX-Video 2B`**（L4 極速預覽）雙引擎，自動鎖定 Step 4.2 模特兒穿搭圖或 Step 4.1 靜物圖作為首幀，生成 3–5 秒 `.mp4` 電商動態短片存入 `outputs/video_clips/` 並在畫面內嵌播放。 |

---

## 📸 手機拍攝原圖（Raw Photos）最佳實踐建議

為了讓 LoRA 在短短 15–25 分鐘內學會商品的幾何結構、材質反光與包裝細節，準備 **5–15 張原圖**時建議掌握以下原則：

- **多角度覆蓋**：包含正面平視（2–3 張）、左右 45 度角（2–4 張）、微俯視角度（2 張）、局部材質或瓶蓋細節近拍（1–2 張）。
- **光線均勻自然**：在室內窗邊自然柔光或一般明亮室內燈光下拍攝即可，避免強烈單側硬光造成死黑陰影或鏡面嚴重過曝。
- **背景簡單不雜亂**：直接放在一般桌面、白紙或素色牆前拍攝，換 2–3 個不同日常桌面背景更好（能幫助模型區分商品本體與背景，避免把背景一起學進去）。
- **保持商品本體清晰對焦**：請勿開啟手機人像模式的假景深模糊，確保商品邊緣與瓶身字樣銳利清晰。iPhone 原始 `.HEIC` 照片可直接放入 `raw_photos/` 無須手動轉檔。

---

## 🛠️ 進階微調與常見問題排解（FAQ）

### Q1：生成的商品外觀不夠像，或是背景換不掉怎麼辦？
- **商品特徵不夠像**：可在 **Step 4.1** 將 `LORA_SCALE` 從預設的 `0.95` 微調提高至 `1.05 ~ 1.15`；若訓練照片超過 12 張且結構複雜，可在 **Step 3.2** 將 `TRAINING_STEPS` 提高至 `1000 ~ 1200` 步。
- **原本手機照片的背景殘留在生成圖裡（Overfitting）**：請將 **Step 4.1** 的 `LORA_SCALE` 調降至 `0.80 ~ 0.90`，或在 `CUSTOM_LORA_FILE` 指定 `lora_weights/{LORA_NAME}/` 資料夾內較早步數（例如 `600` 步）的 `.safetensors` 權重檔。

### Q2：如何自訂品牌專屬的商業場景 Prompt？
在 **Step 4.1** 程式碼中的 `COMMERCIAL_SCENES` 清單內，每個場景都是一個清楚的 Python Dictionary。您只需保留變數 `{SUBJECT}`（代表 `TOK_PRODUCT + 商品品類`），即可自由替換後方的材質、道具、燈光與相機描述。

### Q3：商品包裝上的極小文字（Micro-text）有輕微變形怎麼處理？
FLUX.1-dev 對大標誌與主視覺字體的還原度極高，但針對背面成分表等級的極細小文字，商業交付實務上建議在選出最滿意的 AI 場景光影底圖後，於 Photoshop 將手機實拍原圖的正面 Logo 局部圖層對齊疊合（或使用 Inpainting 局部重繪），即可達到 100% 印刷級精準度。

### Q4：Colab 執行到一半斷線，需要重頭訓練嗎？
不需要！每 `200` 步的訓練權重都會即時寫入 Google Drive `/MyDrive/AI_Studio/{project_name}/lora_weights/`。重新連線後只需執行 **Step 0** 與 **Step 1** 掛載雲端硬碟，**Step 4** 與 **Step 6** 的 `resolve_latest_lora()` 會自動比對檔案時間戳記載入最新的 `.safetensors` 權重，不會誤抓舊檔。

---

## 🧠 專案開發規範與 LLM 上下文維護（Context Continuity）

為確保後續使用 AI 代理（Antigravity / Claude Code / Cursor / Codex）持續擴充此專案時保持 100% 上下文精準度並防止隱私外洩，本專案內建以下工程工具與規範：

- [`AGENTS.md`](./AGENTS.md)：AI 代理開發守則（隱私資料邊界、VRAM 釋放順序規範、冪等性設計原則）。
- [`HANDOFF.md`](./HANDOFF.md)：跨對話交接狀態檔（目前架構快照、不可破壞的硬性約束、下一步優化清單）。
- [`LOG.md`](./LOG.md)：架構決策紀錄與 LoRA 超參數實驗紀錄表範本。
- `python3 scripts/build_notebook.py`：決定性 Notebook 建置腳本，統一由此腳本生成 `ecommerce_lora_pipeline.ipynb`（支援 `--check` 檢查磁碟上的 `.ipynb` 是否與建置腳本位元組完全同步）。
- `python3 scripts/verify.py`：一鍵自動化驗證套件（檢查 Notebook 同步狀態、AST 語法與顯存不變量、`resolve_latest_lora` 與繁體中文字型像素渲染測試、`4:5` 提案看板與客戶 `.zip` 交付包實測，以及確保零私人照片或 Token 外洩）。
