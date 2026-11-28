# 《Gooaye 股癌》全集轉錄與知識庫網站實作計畫（Ubuntu ＋ RTX 3090 24GB 接手升級版）

本文件為專案移轉至 **Ubuntu Linux（NVIDIA RTX 3090 24GB VRAM / 64GB RAM / 172GB 可用硬碟）** 後的最終規格與升級計畫。目標是以**最高辨識精準度為優先**，**完整保留所有 MP3 原始音檔**，將 `EP1` 到最新集（目前 717 集）全部重跑轉錄，接續以 Gemini / Codex 產出結構化財經分析報告，並編譯為支援**全集全文搜尋**與**點擊時間軸跳轉原音**的靜態知識庫網站。

---

## 1. 接手前盤點與關鍵修正項目（已納入實作）

相較初始草稿，本版已於接手前審查並修正以下關鍵項目：

1. **Ubuntu 20.04 Python 環境（`uv` 獨立管理 Python 3.12）**：
   - 本機系統僅有 Python 3.8.10，無法支援新版 `faster-whisper` 與 CUDA wheels；改以 `uv` 建立獨立的 Python 3.12 `.venv`，不污染系統環境。
   - `src/transcribe.py` 新增 `preload_nvidia_cuda_libs()`（透過 `ctypes.CDLL(..., RTLD_GLOBAL)` 預載 `.venv` 內 `nvidia-cublas-cu12` / `nvidia-cudnn-cu12`），即使直接呼叫 `.venv/bin/python` 不經 wrapper 也能找到 `libcudnn_ops.so.9`。
2. **保留全部原始 MP3 音檔**：
   - 717 集 MP3 總量約 **34–36 GB**，含 venv / 模型 / 文字總計約 **45 GB**（本機尚有 172 GiB 空間）。預設全程保留音檔於 `data/audio/`（`--delete-audio` 改為選配）。
3. **辨識準確率升級（`faster-whisper` CUDA + 語言學修正）**：
   - 啟用 `large-v3` FP16 + `beam_size=5` + `patience=1.0` + `best_of=5` + Silero VAD + `word_timestamps=True` + `condition_on_previous_text=True`。
   - **停用 `hotwords`（實測避雷）**：單集消融實測發現 `faster-whisper` 傳入 `hotwords` 會覆蓋中文內部時間戳 token，導致每段拉長至 15–30 秒並觸發漏段（遺失約 10% 語音）；改以**年份分層 `initial_prompt` ＋ `beam_size=5`** 兼顧專有名詞辨識與 100% 完整語音覆蓋（`max_gap <= 2.6s`）。
   - **年份分層 `initial_prompt`**：依集數年份切換 `2020–2021`（疫情／QE／航運）、`2022–2023`（升息／通膨／AI 起步）、`2024+`（CoWoS／HBM／GB200／CPO／衛星），避免舊集數被未來名詞干擾。
   - **`OpenCC("s2tw")` 取代 `OpenCC("s2twp")`**：修掉 `s2twp` 過度替換導致的「設備股→裝置股」、「對象→物件」、「打開→開啟」、「循環→迴圈」與「只→隻」誤改，同時統一 `臺灣/臺幣→台灣/台幣` 與全形 `？`/`！`。
   - **詞級低信心標註**：改用 `word.probability < 0.25` 搭配 `avg_logprob < -0.45` 記錄 suspect 詞彙（實測標記約 10%–12% 最需複核段落），並直接餵給 Stage 4 LLM 輔助校對。
   - **音訊預處理預設純 16kHz mono PCM（`/dev/shm`）**：避免 single-pass `loudnorm` 動態泵浦放大底噪干擾 VAD，並提供 `--audio-filter {none,highpass,loudnorm}` 供單集 Benchmark 實測比較；啟動時自動清除死進程殘留的 `/dev/shm/gooaye_*.wav`。
4. **段落切分、下載完整性與品質驗收強化**：
   - `group_segments_into_paragraphs()` 加入強制上限（`hard_max_chars=380`、`hard_max_seconds=60`），徹底消除原先 `EP717` 長達 3,815 字（10 分鐘無時間戳）的巨型段落。
   - `src/fetch_rss.py` 忽略 SoundOn 假值 `length="1"`，新增 HTTP 指數退避重試與串流位元組完整性校驗，杜絕截斷壞 MP3。
   - `src/transcribe.py` / `src/pipeline.py` 新增原子寫入、時間覆蓋率／字數密度／連續重複幻覺檢查（`assess_transcript_quality`）、`--audit` 全集稽核、`--offline-manifest` 離線模式，以及 **背景預下載執行緒（`--prefetch`）＋ CUDA `spawn` 多 Worker**（含 `Ctrl+C` 優雅釋放 VRAM）。
5. **Stage 4 分析 (`src/analyze.py`) 升級**：
   - 支援 **Gemini API**（改用 `x-goog-api-key` header、關閉不必要安全攔截、429/503 重試）、**Codex CLI**（`--provider codex` 呼叫 `codex exec`）與 **OpenAI 相容端點**。
   - 修正 `--ep EP1` 子字串誤配、Markdown 表格 `|` 與換行跳脫（涵蓋 715 集含 `|` 標題）、新增 `--range START END` 區間批次與失敗日誌。
6. **靜態網站 (`src/build_web.py`) 升級為真正全集全文搜尋**：
   - 產出按年份切分的延遲載入索引 `site/data/ft_<year>.js`（同時支援 `http://` 與 `file://`），搜遍所有集數的**完整報告與每一段逐字稿**（支援空白多關鍵字 AND 搜尋），卡片內直接顯示命中摘要與 `▶ mm:ss` 深度跳轉連結（`?t=<sec>&q=<query>`）。
   - 首頁加入分頁／載入更多（取代原 120 集硬截斷）、精簡篩選標籤避免 717 集爆表、修正 `<audio preload="none">` 首次 seek 歸零、修正 HTML entity 高亮破壞、修復報告表格 `\|` 與逐字稿分頁切換連結。

---

## 2. 預估空間與執行時間（待單集 Benchmark 實測後精修）

### 2.1 硬碟空間估算（保留全部 717 集 MP3）
- `.venv` ＋ CUDA / cuDNN 套件：約 **3 – 5 GB**
- Whisper `large-v3` CTranslate2 權重：約 **3.1 GB**
- 717 集原始 MP3（平均 48 MB）：約 **34 – 36 GB**
- 717 集逐字稿（`.json` + `.md`）＋ 報告 ＋ `site/`（含年份全文索引）：約 **0.6 – 0.9 GB**
- **總計約 42 – 46 GB**（本機尚有 172 GiB 可用空間，充裕無虞）。

### 2.2 執行階段流程
1. 備份原 Mac 版 `EP1` 與 `EP717` 至 `data/logs/mac_baseline/`。
2. 執行單集 Benchmark（`EP717` 與 `EP1`），實測單／雙／三 Worker 的 GPU 利用率、VRAM、耗時與 `none` vs `highpass` 精準度對比，校準 717 集實際總 ETA。
3. 試跑 4 集多 Worker 壓力測試（`--range 2 5`）。
4. 啟動全集 `EP1`～`EP717` 重跑（`./scripts/run_3090.sh --force`），跑完後執行 `.venv/bin/python -m src.pipeline --audit` 驗證 717/717 集零缺漏、零異常。
5. 使用 Gemini 或 Codex CLI 執行 `src.analyze --all` 產出全部 717 集財經重點報告。
6. 執行 `.venv/bin/python -m src.build_web` 編譯全集全文搜尋靜態網站並驗證。
