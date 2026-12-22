# 🛍️ 電商商品攝影 AI 工作流（FLUX.1-dev LoRA 自動化生產線）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kaho526/ecommerce-lora-pipeline/blob/main/ecommerce_lora_pipeline.ipynb)

這是一套專為**電商代營運、品牌設計工作室與商業攝影提案**打造的端到端 Google Colab 自動化工作流（[`ecommerce_lora_pipeline.ipynb`](./ecommerce_lora_pipeline.ipynb)）。

只需準備 **5–15 張手機實拍的商品原圖**，即可在 Google Colab（L4 或 A100 GPU）上於 **15–25 分鐘內**完成專屬商品的 **FLUX.1-dev LoRA 模型訓練**，並自動批次產出 **10 張跨場景的高質感商業攝影圖**與**客戶提案專用的 Before / After 對比展示圖**——**完全不佔用您本機電腦的記憶體（0 MB 本機 RAM/VRAM）**。

> 💾 **一鍵開啟並儲存至您的 Google Drive：**
> 1. 點擊上方 **「Open in Colab」** 徽章，直接從 GitHub 在 Google Colab 開啟此工作流。
> 2. 在 Colab 左上角選單點擊 **「檔案 (File) → 在雲端硬碟中儲存副本 (Save a copy in Drive)」**，即可將專屬副本永久保存在您的 Google Drive 中隨時重複使用。

---

## 🔒 資料隱私與儲存邊界（公開程式碼 vs. 私人商品照片）

本公開儲存庫（Public Repo）**僅存放乾淨的 LoRA 微調與推論程式碼**，並已透過 [`.gitignore`](./.gitignore) 與自動化檢查腳本 [`scripts/verify.py`](./scripts/verify.py) 嚴格攔截所有圖片、模型權重與金鑰：

- **GitHub 公開儲存庫**：僅包含 [`ecommerce_lora_pipeline.ipynb`](./ecommerce_lora_pipeline.ipynb)、文件與自動化驗證工具，**絕不上傳任何個人或客戶照片**。
- **Google Drive 雲端專案庫**：所有訓練原圖、LoRA `.safetensors` 權重與生成成品皆隔離儲存於您的私人雲端硬碟 `/MyDrive/AI_Studio/{project_name}/`。
- **本機專案備份區（Git 自動忽略）**：若您在本機電腦整理各專案照片，請統一放入 `./projects/{project_name}/` 資料夾內（該目錄已被 `.gitignore` 完整排除，不會被誤推上 GitHub）。

---

## ✨ 核心功能亮點

1. **Google Drive 雲端資料夾無縫整合**
   - 自動掛載 Google Drive 並建立標準化專案目錄，確保訓練權重與產出圖片永久保存，不怕 Colab 斷線遺失：
     ```text
     /MyDrive/AI_Studio/{project_name}/
     ├── raw_photos/         # 放置 5–15 張手機拍攝的商品原圖（保持原檔不覆蓋）
     ├── prepared_dataset/   # 自動縮放與標註完成的訓練資料集備份（.png + .txt）
     ├── lora_weights/       # 訓練完成的 FLUX.1-dev LoRA 權重檔（.safetensors）
     └── outputs/            # 批次生成的 10 張商業情境圖、JSON 紀錄與客戶提案對比圖
     ```
2. **智慧圖片預處理與自動標註（Auto-Captioning）**
   - 自動修正手機照片常見的 EXIF 旋轉方向問題，並將透明背景（RGBA）平滑合成至純白底。
   - 支援保留商品長寬比縮放至 `1024px`（適配 FLUX 原生多比例 Bucketing，避免瘦長瓶身或寬盒被裁切）。
   - 內建 `Salesforce/blip-image-captioning-large` 自動看圖生成乾淨描述，並自動加上專屬觸發詞（預設 `TOK_PRODUCT`）與商品品類前綴；完成後**自動卸載模型並釋放 100% GPU VRAM**。
3. **針對 Colab A100 / L4 最佳化的極速 LoRA 訓練（`ostris/ai-toolkit`）**
   - 採用 `8-bit Quantization`、`adamw8bit`、`Gradient Checkpointing`、`Latent Disk Caching` 與 `bf16` 混合精度。
   - 自動偵測硬體規格動態調整參數（A100 自動啟用 `batch_size=2`，L4 採用 `batch_size=1`），預設 `800 steps`（Rank 16），約 **15–25 分鐘**即可收斂出細節精準的商品 LoRA。
4. **4 大商業場景 × 10 張批次商業攝影生成（`diffusers`）**
   - 自動載入最新訓練好的 `.safetensors` 權重，並依據可用 VRAM 自動切換 A100 全速模式或 L4 `enable_model_cpu_offload()` 防爆顯存模式。
   - 預設一鍵批次產出 **10 張高解析度商業大片**，涵蓋四大電商黃金場景（皆可自由修改 Prompt）：
     - **極簡攝影棚（Minimalist Studio）** × 3 張（無縫白棚主視覺、幾何石膏展台光影、莫蘭迪色塊陳列）
     - **溫暖陽光木桌（Warm Sunlight Wooden Table）** × 3 張（晨光百葉窗光影、胡桃木桌配亞麻布藝、北歐日照居家氛圍）
     - **奢華大理石展台（Marble Luxury Podium）** × 2 張（卡拉拉白大理石鑲金邊、黑金花大理石精品專櫃光效）
     - **戶外自然生活感（Outdoor Lifestyle）** × 2 張（地中海陽光石材露台與綠植、海岸石灰岩自然天光）
5. **客戶提案神器：Before vs. After 對比圖自動拼接（`Pillow`）**
   - 無需開啟 Photoshop，最後一個區塊自動將「手機隨手拍原圖（Before）」與「AI 商業棚拍成品（After）」排版輸出成兩張提案專用圖卡：
     - `client_pitch_hero_pair.png`：**1 對 1 單張前後對比卡**（適合簡報封面、LINE / WhatsApp 快速傳給客戶看效果）。
     - `client_pitch_comparison_grid.png`：**四大場景完整對比看板**（一次展示商品在四種不同品牌視覺風格下的轉換能力）。

---

## 🚀 事前準備（首次使用必讀）

在將 Notebook 上傳至 Google Colab 執行前，請先完成以下 3 個步驟：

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

將 [`ecommerce_lora_pipeline.ipynb`](./ecommerce_lora_pipeline.ipynb) 上傳至 [Google Colab](https://colab.research.google.com/) 後，由上往下依序點擊每個儲存格（Cell）執行即可：

| 步驟 | Notebook 區塊 | 操作說明 |
| :--- | :--- | :--- |
| **Step 0** | **環境檢查與 HF 驗證** | 執行 `0.1` 確認抓到 L4 / A100 並安裝相依套件；執行 `0.2` 驗證 Hugging Face Token 與 `FLUX.1-dev` 存取權限。 |
| **Step 1** | **掛載 Google Drive** | 在表單填入 `PROJECT_NAME`（如 `lumina_serum_v1`）、`TRIGGER_WORD`（預設 `TOK_PRODUCT`）與 `PRODUCT_CATEGORY`（英文商品外觀簡述，如 `luxury glass skincare serum dropper bottle`）。可勾選 `UPLOAD_PHOTOS_NOW` 直接從瀏覽器上傳商品原圖，或直接把照片丟進雲端硬碟的 `raw_photos/`。 |
| **Step 2** | **自動縮放與 BLIP 標註** | 自動處理 `raw_photos/` 內的 5–15 張照片，生成 `1024px` 訓練圖與包含觸發詞的 `.txt` 標註檔，並印出每張照片的標註結果供您檢視。 |
| **Step 3** | **啟動 LoRA 訓練** | `3.1` 自動部署 `ostris/ai-toolkit`；`3.2` 自動產生 YAML 設定檔並開始訓練（預設 `800` 步，L4 / A100 約需 **15–25 分鐘**）。訓練權重會即時寫入 Google Drive 的 `lora_weights/`。 |
| **Step 4** | **批次生成 10 張商業圖** | 自動載入剛訓練好的 LoRA 權重，依序渲染 4 大場景共 10 張 `1024x1024` 商業攝影作品，並輸出 `generation_manifest.json` 完整記錄每張圖的 Seed 與 Prompt。 |
| **Step 5** | **產出客戶提案對比圖** | 自動抓取手機原圖與 AI 商業成品，拼接出高質感深色邊框與標籤的 **Before vs. After 提案圖卡**，儲存至 `outputs/` 並直接在畫面中預覽。 |
| **Step 6** | **雲端 Gradio 網頁介面（選用）** | 若想手動微調單張 Prompt 或測試不同角度，勾選 `LAUNCH_GRADIO_UI` 即可在 Colab GPU 上啟動互動式 Web UI（產生 `.gradio.live` 網址），**本機電腦零記憶體負擔**，產出圖片自動存回 Google Drive。 |

---

## 📸 手機拍攝原圖（Raw Photos）最佳實踐建議

為了讓 LoRA 在短短 15–25 分鐘內完美學會商品的幾何結構、材質反光與包裝細節，準備 **5–15 張原圖**時建議掌握以下原則：

- **多角度覆蓋**：包含正面平視（2–3 張）、左右 45 度角（2–4 張）、微俯視角度（2 張）、局部材質或瓶蓋細節近拍（1–2 張）。
- **光線均勻自然**：在室內窗邊自然柔光或一般明亮室內燈光下拍攝即可，避免強烈單側硬光造成死黑陰影或鏡面嚴重過曝。
- **背景簡單不雜亂**：直接放在一般桌面、白紙或素色牆前拍攝，甚至換 2–3 個不同日常桌面背景更好（能幫助模型區分「哪裡是商品本體、哪裡是背景」，避免把背景一起學進去）。
- **保持商品本體清晰對焦**：請勿開啟手機人像模式的假景深模糊，確保商品邊緣與瓶身字樣銳利清晰。

---

## 🛠️ 進階微調與常見問題排解（FAQ）

### Q1：生成的商品外觀不夠像，或是背景換不掉怎麼辦？
- **商品特徵不夠像**：可在 **Step 4.1** 將 `LORA_SCALE` 從預設的 `0.95` 微調提高至 `1.05 ~ 1.15`；若訓練照片超過 12 張且結構複雜，可在 **Step 3.2** 將 `TRAINING_STEPS` 提高至 `1000 ~ 1200` 步。
- **原本手機照片的背景殘留在生成圖裡（Overfitting）**：請將 **Step 4.1** 的 `LORA_SCALE` 調降至 `0.80 ~ 0.90`，或載入 `lora_weights/{LORA_NAME}/` 資料夾內較早步數（例如 `600` 步）的 `.safetensors` 權重檔。

### Q2：如何自訂品牌專屬的商業場景 Prompt？
在 **Step 4.1** 程式碼中的 `COMMERCIAL_SCENES` 清單內，每個場景都是一個清楚的 Python Dictionary。您只需保留變數 `{SUBJECT}`（代表 `TOK_PRODUCT + 商品品類`），即可自由替換後方的材質、道具、燈光與相機描述（例如改為聖誕節慶雪景、賽博龐克霓虹展台、或是夏日泳池畔水花特寫）。

### Q3：商品包裝上的極小文字（Micro-text）有輕微變形怎麼處理？
FLUX.1-dev 對大標誌與主視覺字體的還原度極高，但針對背面成分表等級的極細小文字，商業交付實務上建議在選出最滿意的 AI 場景光影底圖後，於 Photoshop 將手機實拍原圖的正面 Logo 局部圖層對齊疊合（或使用 Inpainting 局部重繪），即可達到 100% 印刷級精準度。

### Q4：Colab 執行到一半斷線，需要重頭訓練嗎？
不需要！每 `200` 步的訓練權重與最終 `.safetensors` 都會直接寫入您的 Google Drive `/MyDrive/AI_Studio/{project_name}/lora_weights/`。重新連線後只需執行 **Step 0** 與 **Step 1** 掛載雲端硬碟，即可直接跳到 **Step 4** 進行商業圖批次生成、**Step 5** 製作提案對比圖，或 **Step 6** 開啟 Gradio 互動網頁介面。

---

## 🧠 專案開發規範與 LLM 上下文維護（Context Continuity）

為確保後續使用 AI 代理（Antigravity / Claude Code / Cursor / Codex）持續擴充此專案時保持 100% 上下文精準度並防止隱私外洩，本專案內建以下工程規範：

- [`AGENTS.md`](./AGENTS.md)：AI 代理開發守則（隱私資料邊界、VRAM 釋放順序規範、冪等性設計原則）。
- [`HANDOFF.md`](./HANDOFF.md)：跨對話交接狀態檔（目前架構快照、不可破壞的硬性約束、下一步高價值優化清單）。
- [`LOG.md`](./LOG.md)：架構決策紀錄與 LoRA 超參數實驗紀錄表範本。
- `python3 scripts/verify.py`：一鍵驗證腳本（自動檢查 Notebook JSON/AST 語法、VRAM 安全順序、Pillow 提案拼圖實測，以及掃描確保零私人照片或 Token 外洩）。
