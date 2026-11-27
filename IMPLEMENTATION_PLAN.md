# 《Gooaye 股癌》Podcast 逐字稿與財經分析實作計畫（M4 Pro MacBook Pro 版）

本計畫專為 **macOS（Apple Silicon M4 Pro / 24GB 統一記憶體）** 設計，目標是建立一套可重複執行的本機自動化流程：自動從《Gooaye 股癌》官方 RSS 抓取最新或指定集數的音檔，利用 MLX GPU 加速轉出高準確率、含時間戳的繁體中文逐字稿，再透過財經詞庫校正與 AI 分析產出結構化投資筆記。

---

## 1. 整體架構與資料流

```text
[SoundOn RSS Feed]
        │  (1) 解析集數清單、標題、發布日、MP3 連結
        ▼
[data/audio/<ep>.mp3]
        │  (2) mlx-whisper (GPU/MLX 加速 + initial_prompt)
        ▼
[原始辨識分段 Segments]
        │  (3) OpenCC(s2twp) 轉台灣正體 + 安全確定性詞庫替換 + [mm:ss] 時間戳格式化
        ▼
[data/transcripts/<ep>.md & .json]
        │  (4) 交由 AI / LLM 依財經分析模板進行語意校對、同音字修復與重點統整
        ▼
[data/reports/<ep>_report.md]
```

### 核心設計原則
* **轉錄全本機免費**：利用 M4 Pro 24GB 與 `mlx-whisper` 在本機高速轉錄，無需支付音訊 API 費用。
* **兩層式財經名詞準確率保護**：
  1. **辨識前引導**：透過 Whisper `initial_prompt` 傳入精簡的台美股高頻核心名詞與繁體中文語氣範例（控制長度以免超過提示詞上限而被截斷）。
  2. **辨識後校正**：區分「確定無歧義的誤字（如 `髮說會 → 法說會`、`扣哇斯 → CoWoS`）」由腳本自動替換；「依賴上下文的同音字（如 `廣大` vs `廣達`）」交給第 4 階段的 AI 語意校對處理，避免誤改正常詞彙。
* **保留 `[mm:ss]` 時間戳**：所有分段與分析報告皆保留音檔時間軸，遇到具體點位、數字或冷門股名時可快速回聽原音確認。

---

## 2. 專案目錄規劃

建議在 `Gooaye/` 資料夾建立以下結構：

```text
Gooaye/
├── IMPLEMENTATION_PLAN.md       # 本實作計畫
├── .gitignore                   # 忽略 .venv/、data/audio/*.mp3、__pycache__/
├── requirements.txt             # Python 相依套件清單
├── glossary.json                # 財經 initial_prompt 範本與確定性誤字替換字典
├── src/
│   ├── __init__.py
│   ├── config.py                # 共用常數（RSS URL、預設模型、資料夾路徑）
│   ├── fetch_rss.py             # 解析 SoundOn RSS、列出集數、串流下載 MP3
│   ├── transcribe.py            # 呼叫 mlx-whisper + OpenCC(s2twp) + glossary 修正並輸出 .md / .json
│   └── pipeline.py              # CLI 主程式（支援 --list、--latest N、--ep 關鍵字、--model 切換）
└── data/
    ├── audio/                   # 下載的單集 MP3（可定期清理或保留）
    ├── transcripts/             # 產出的繁中逐字稿（.md 供閱讀分析、.json 保留完整 metadata）
    └── reports/                 # 統整後的財經分析報告（.md）
```

---

## 3. 目標環境與前置安裝（轉移至 MacBook Pro 後執行）

### 3.1 系統工具檢查與安裝
在 MacBook Pro 終端機確認或安裝 Homebrew、FFmpeg 與 Python 3.11+：

```bash
# 確認 Homebrew 與 Apple Silicon 環境
uname -m                  # 預期輸出 arm64
brew --version

# 安裝音訊解碼必備工具 ffmpeg（若未安裝）
brew install ffmpeg

# 建議確認 Python 版本（3.11 或 3.12）
python3 --version
```

### 3.2 建立虛擬環境與安裝 Python 套件
在專案根目錄 `Gooaye/` 下建立獨立虛擬環境：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install mlx-whisper opencc-python-reimplemented feedparser requests
```

> **套件用途說明**：
> * `mlx-whisper`：Apple Silicon MLX 原生硬體加速 Whisper 套件。
> * `opencc-python-reimplemented`：支援 `OpenCC('s2twp')`，將簡體輸出轉為台灣正體與台灣慣用詞。
> * `feedparser` + `requests`：穩定解析 RSS XML 並以串流方式下載大尺寸 MP3。

---

## 4. 各模組實作規格

### 4.1 `src/config.py`
* 定義共用的專案根目錄與輸出路徑（`data/audio`、`data/transcripts`、`data/reports`）。
* 定義官方公開 RSS Feed URL：
  * `https://feeds.soundon.fm/podcasts/954689a5-3096-43a4-a80b-7810b219cef3.xml`
* 定義預設與高精準模型選項：
  * 預設高速模型：`mlx-community/whisper-large-v3-turbo`
  * 高精度備選模型：`mlx-community/whisper-large-v3-mlx`

### 4.2 `glossary.json`
* **`initial_prompt`**：精簡撰寫約 120～180 字內的繁體中文引導句，包含《股癌》常見高頻核心詞（避免過長被截斷），例如：
  * 節目背景句（示範繁體中文與標點）＋ 高頻詞彙：`台積電、聯發科、鴻海、廣達、緯創、輝達 NVIDIA、AMD、Broadcom、CoWoS、HBM、ASIC、CSP、GB200、法說會、毛利率、EPS、本益比、殖利率、Fed、CPI、PCE`。
* **`exact_replacements`**：僅放「幾乎不會誤傷日常用語」的固定修正表（例如 `髮說會 → 法說會`、`直利率 → 殖利率`、`扣哇斯 → CoWoS`、`扣我斯 → CoWoS`、`台積店 → 台積電`）。
* **`context_watch_terms`**：列出易受語境影響的同音詞提示清單（如 `廣大/廣達`、`偉創/緯創`、`連發科/聯發科`），寫入逐字稿開頭提示或提供給後續 AI 分析階段重點核對。

### 4.3 `src/fetch_rss.py`
* **功能**：
  1. 抓取並解析 SoundOn RSS XML。
  2. 先檢查 RSS 中是否附帶 `<podcast:transcript>`（若有直接提供文字則可直接下載，無則走音檔轉錄）。
  3. 提供列出最新 N 集資訊（集數標題、發布日期、`enclosure` MP3 URL、時長）的函式。
  4. 支援依「最新 N 集」或「標題關鍵字（如 `EP510`）」篩選，將 MP3 串流下載至 `data/audio/`，若檔案已存在且大小一致則跳過重複下載（支援斷點/冪等重跑）。
  5. 檔名清理：將標題轉為安全檔名（保留 EP 編號與日期），避免特殊字元造成路徑錯誤。

### 4.4 `src/transcribe.py`
* **功能**：
  1. 載入 `glossary.json` 的 `initial_prompt` 與 `exact_replacements`。
  2. 呼叫 `mlx_whisper.transcribe(...)`：
     * `path_or_hf_repo`：預設 `mlx-community/whisper-large-v3-turbo`（可透過參數切換為 `mlx-community/whisper-large-v3-mlx`）。
     * `language="zh"`
     * `initial_prompt=...`
     * `condition_on_previous_text=True`（提供 CLI flag `--no-condition-on-prev` 以便在遇到片頭音樂重複幻覺時關閉）。
     * `word_timestamps=False`（使用 segment 級別時間戳即可維持清楚分段與高速度）。
  3. 對每個 segment 的文字執行 `OpenCC('s2twp').convert(...)`，再套用 `exact_replacements`。
  4. 輸出兩種檔案至 `data/transcripts/`：
     * **`<episode_slug>.md`**：包含 Metadata 標頭（標題、發布日、使用模型、來源連結）與 `[mm:ss]` 時間戳逐段本文，方便人類閱讀與直接交給 AI 分析。
     * **`<episode_slug>.json`**：保留原始 segments（`start`、`end`、`text`）與模型參數，方便後續程式化搜尋或切段。

### 4.5 `src/pipeline.py`
* **CLI 設計**：
  * `python -m src.pipeline --list 10`：列出最新 10 集而不下載。
  * `python -m src.pipeline --latest 1`：自動抓最新 1 集並轉錄（若逐字稿已存在則預設跳過，可加 `--force` 重跑）。
  * `python -m src.pipeline --ep "EP510"`：搜尋標題符合的集數下載並轉錄。
  * `python -m src.pipeline --model mlx-community/whisper-large-v3-mlx`：切換完整版模型。
  * `python -m src.pipeline --no-condition-on-prev`：關閉前後文關聯（排查重複跳針用）。

---

## 5. 逐字稿統整與財經分析規格（Stage 4）

轉出 `data/transcripts/<ep>.md` 後，由 AI 讀取該檔案，在 `data/reports/<ep>_report.md` 產出統一格式的投資筆記，包含：

1. **單集基本資訊與一句話總結**
2. **節目結構分段索引**（附 `[mm:ss]`）
   * 生活閒聊／工商業配段落標記（快速略過用）
   * 正片開始時間點
3. **總經與大盤觀點**（聯準會政策、CPI/PCE、資金流向、市場情緒）
4. **個股、產業與供應鏈拆解表**
   * 欄位：`標的 / 產業` | `提及脈絡與核心邏輯` | `多空立場 / 風險提示` | `時間戳 [mm:ss]`
5. **QA 聽眾問答重點**（問題核心 ＋ 主持人回覆摘要 ＋ 時間戳）
6. **語音辨識待複核清單**（標註懷疑可能同音誤辨之冷門公司名或具體數字，方便回聽確認）

*(選配擴充)*：若未來希望連分析報告都完全自動化產出，可再新增 `src/analyze.py` 呼叫外部 LLM API（如 Gemini API）或本機 MLX LLM（如 `mlx-lm`）；初期建議先由 Antigravity 直接讀取逐字稿產出報告，以確保最高財經語意校對品質並免除額外設定。

---

## 6. 轉移至 MacBook Pro 後的驗證清單

依序完成以下檢查即可確認整套流程正常運作：

1. **環境與硬體加速確認**
   * 執行 `uname -m` 確認為 `arm64`、`ffmpeg -version` 正常、`python3 -c "import mlx.core as mx; print(mx.default_device())"` 確認使用 `gpu`。
2. **RSS 解析 Smoke Test**
   * 執行 `python -m src.pipeline --list 5`，確認能正確抓取並顯示《股癌》最新 5 集的標題、發布日與 MP3 網址，且先檢查 RSS 標籤是否含 `<podcast:transcript>`。
3. **單集端到端實測（`whisper-large-v3-turbo`）**
   * 執行 `python -m src.pipeline --latest 1`，確認首次下載模型後能正常跑完 MP3 → 繁體中文逐字稿 `.md` / `.json`。
   * 人工抽檢產出逐字稿前 50 行與財經段落：確認無簡體字殘留、時間戳 `[mm:ss]` 格式正確、無重複跳針幻覺，並檢視 `CoWoS`、`HBM`、台美股名稱的辨識準確率。
4. **高精度模型對比測試（選做）**
   * 對同一集使用 `--model mlx-community/whisper-large-v3-mlx` 重跑並比較耗時與名詞辨識差異，決定日常預設採用 `turbo` 或完整版 `large-v3`。
5. **分析報告產出驗證**
   * 讀取實測產出的逐字稿，依第 5 節結構產出一份完整 `data/reports/<ep>_report.md`，驗證各時間戳是否與逐字稿內容一致。
