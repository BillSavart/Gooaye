# 《Gooaye 股癌》全集轉錄與知識庫網站實作計畫（Ubuntu ＋ RTX 3090 24GB 接手版）

本文件為專案移轉至 **Ubuntu Linux（NVIDIA RTX 3090 24GB VRAM / 64GB System RAM）** 的接手規格與高精度升級實作計畫。目標是以**最高辨識精準度為優先**，利用 **方案 A（轉完驗證後自動刪除 MP3）** 從 `EP1` 到最新 `EP717` 全部重新轉錄、生成結構化財經分析報告，並編譯為可全文搜尋、可點擊時間軸跳轉原音的靜態網頁知識庫。

---

## 1. 目前專案進度與資產盤點（截至 2026-11-28）

專案前期已在 macOS（Apple Silicon M4 Pro 24GB）完成基礎架構、方案 A 批次流程與網頁原型驗證：

### 1.1 已完成程式與設定檔
- [requirements.txt](requirements.txt) / [pyproject.toml](pyproject.toml) / [.gitignore](.gitignore)：專案依賴（`mlx-whisper`、`opencc-python-reimplemented`、`feedparser`、`requests`、`pytest`）與測試設定。
- [glossary.json](glossary.json)：
  - 含《股癌》開場白引導句（`歡迎收聽股癌，我是謝孟恭。`）與財經名詞 `initial_prompt`。
  - 含確定性誤字替換表 `exact_replacements`（已納入 `OpenCC('s2twp')` 轉換後的 `臺/台` 變體、`黃文勳/黃瑞勳/黃雲勳 → 黃仁勳`，以及實測發現的 OpenCC `是只→是隻` 缺陷修補：`隻有 → 只有`、`隻是 → 只是`、`隻要 → 只要` 等）。
  - 含語意複核清單 `context_watch_terms`（如 `廣大/廣達`、`紅海/鴻海`、`奇宏/奇鋐` 等）。
- [src/config.py](src/config.py)：共用路徑（`data/audio`、`data/transcripts`、`data/reports`、`data/logs`、`site/`）與 SoundOn 官方 RSS URL。
- [src/fetch_rss.py](src/fetch_rss.py)：
  - RSS XML 解析、`<podcast:transcript>` 偵測（實測 SoundOn 無官方逐字稿）、安全 slug（例如 `EP1_2020-02-27`、`EP717_2026-11-25`）。
  - 精準集數比對（`extract_episode_number` 修掉 `EP1` 誤配 `EP717` 問題）、區間過濾（`filter_episodes_by_range`）、HTTP `Content-Length` 冪等檢查與 `.part` 原子寫入。
- [src/transcribe.py](src/transcribe.py)：
  - 目前綁定 macOS `mlx_whisper`（預設 `mlx-community/whisper-large-v3-mlx`，`word_timestamps=True`、`hallucination_silence_threshold=2.0`）。
  - 輸出 `.json`（保留細粒度 segment 時間戳與 `avg_logprob`）與 `.md`（依停頓 $\ge 1.5\text{s}$ 與句末標點合併成閱讀段落、半形逗號轉全形、`**[mm:ss]**` 時間標記）。
  - 含 `verify_transcript_outputs()` 與 `reprocess_transcript_json()`。
- [src/pipeline.py](src/pipeline.py) / [scripts/run_plan_a.sh](scripts/run_plan_a.sh)：
  - CLI 支援 `--list`、`--latest`、`--oldest`、`--range START END`、`--all`、`--ep`、`--manifest-only`、`--delete-audio`（方案 A）、`--force`、錯誤紀錄續傳（`data/logs/batch_failures.jsonl`）與進度 `ETA`。
- [src/analyze.py](src/analyze.py)：Stage 4 自動財經分析腳本，支援 Gemini REST API 與 OpenAI 相容端點（含本地 LLM Server）併發產出 `_report.json` 與 `_report.md`。
- [src/build_web.py](src/build_web.py)：編譯產生純靜態網站至 `site/`（全站關鍵字搜尋、年份/狀態/主題標籤篩選、EP1 正序/倒序切換、深淺色主題、以及利用 SoundOn `Accept-Ranges: bytes` 串流點擊 `▶ mm:ss` 直接跳轉播放原音）。
- [tests/test_pipeline.py](tests/test_pipeline.py)：7 項單元測試於移轉前已全數通過（`pytest -v`）。

### 1.2 目前已產出資料與基準數據
- **RSS 全集盤點結果**（已存於 [data/episodes_manifest.json](data/episodes_manifest.json)）：
  - 總集數：**717 集**（`EP1` `2020-02-27` ～ `EP717` `2026-11-25`）
  - 總節目時長：**566.84 小時**（平均每集 `47.43` 分鐘）
  - 單集 MP3 大小實測約 **45–53 MB**（EP1 `43.4 MiB`、EP359 `50.4 MiB`、EP717 `46.8 MiB`）
- **MacBook Pro M4 Pro 實測參考基準**（供後續 3090 對比用）：
  - `EP717`（`50:31`）：實際 GPU 轉錄 `382s`（`793.21 frames/s`，約 **7.93x 即時倍速**）；純文字產出（`.json` 305 KB + `.md` 57 KB + 報告 11 KB）合計 `373 KB`。
  - `EP1`（`23:43`）：實際 GPU 轉錄 `175.7s`（`820.92 frames/s`，約 **8.10x 即時倍速**），完成後已由方案 A 自動刪除 `43.4 MiB` MP3。
- **移轉重跑注意**：為確保 EP1～EP717 全部採用一致且更高精度的 RTX 3090 參數重跑，建議於 3090 驗證單集對比結果確認優於 Mac 版後，清空 `data/transcripts/*`（或執行 `--force`）從 EP1 重跑全集。

---

## 2. RTX 3090 (24GB VRAM) ＋ 64GB RAM 準確度升級設計

移轉至 RTX 3090 不只是為了加速，更能解鎖 **macOS `mlx-whisper` 目前缺乏的關鍵高精度功能**：

### 2.1 為什麼在 3090 上可以比 Mac 版更準？
1. **真正啟用 Beam Search（`beam_size=5` + `patience=1.0`）**：
   - `mlx-whisper 0.4.3` 的解碼器尚未實作 Beam Search（傳入 `beam_size` 會拋出 `NotImplementedError`），因此 Mac 版僅能使用 Greedy Decoding（`temperature=0` 單一路徑）。
   - 在 Ubuntu CUDA 改用 **`faster-whisper`（CTranslate2）** 執行 `large-v3`（`compute_type="float16"`）即可原生啟用 `beam_size=5`、`patience=1.0` 與 `best_of=5`（temperature fallback 時），在同音字密集的台股名詞與中英夾雜語句上能選出全域機率更高的序列。
2. **Silero VAD 前置語音偵測（`vad_filter=True`）＋ `hallucination_silence_threshold=2.0`**：
   - 在進入 Whisper 解碼前，先用 Silero VAD 切掉純音樂片頭、片尾與長停頓（建議參數：`min_silence_duration_ms=500`、`speech_pad_ms=300`），避免模型對音樂節拍產生幻覺字句；同時保留 `condition_on_previous_text=True` 以維持前後句語意連貫。
   - **重要取捨提醒**：`faster-whisper` 雖然有極快的 `BatchedInferencePipeline`，但它會切斷跨 VAD 區塊的 `condition_on_previous_text`。因為我們優先追求最高準確度，**建議保留單集循序 `WhisperModel.transcribe(..., beam_size=5, condition_on_previous_text=True, vad_filter=True, word_timestamps=True)`**，並改用「**單卡多行程並行處理不同集數**」來吃滿 3090 算力，兼顧速度與最高精度。
3. **`ffmpeg` 音訊正規化預處理（善用 64GB RAM）**：
   - 早期集數（2020–2021）與近期集數錄音設備及音量差異較大。轉錄前可先以 `ffmpeg` 將 MP3 解碼並套用動態響度正規化（例如單聲道 16kHz PCM WAV 搭配 `-af "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11"`）寫入 `/dev/shm`（Linux RAM disk，64GB RAM 綽綽有餘，每集 50 分鐘 16kHz mono WAV 約 96 MB），轉完隨即刪除，既避免 MP3 seek 解碼誤差，也零 SSD 寫入損耗。
4. **依時期動態微調 `initial_prompt`（嚴格控制 $\le 180$ 字）**：
   - Whisper 的 `initial_prompt` token 上限為 224 tokens（超過會從前面截斷）。可保留核心詞表，並依集數年份微調補充關鍵詞（例如 2020–2021 集數可微調加入 `新冠疫情、聯準會 QE、航運、台積電`；2023–2026 則側重 `CoWoS、HBM、GB200、ASIC、CPO`），或維持精簡通用版並持續將錯字補入 `glossary.json`。
5. **低信心片段（`avg_logprob`）自動標記與二次複核機制**：
   - 保留每個 segment 的 `avg_logprob`（以及可選的詞級最小 `probability`），當某段 `avg_logprob < -0.65` 時自動標註 `low_confidence: true` 並輸出到報告的「待複核清單」；後續若接多模態音訊模型（如 Gemini），只需截取該低信心段前後 10 秒音檔複聽即可，不需全集重聽。
6. **詞庫與 OpenCC 規則持續強化**：
   - 建議在重跑前，可先抽樣測試 `EP100`、`EP300`、`EP500` 各一集，將高頻新出現的固定誤辨（例如主持人姓氏、常見贊助商、固定口癖同音字）先補入 [glossary.json](glossary.json) 再啟動 717 集全跑。

---

## 3. RTX 3090 24GB ＋ 64GB RAM 執行時間與空間預估

> 以下基於已驗證的 RSS 總時長 **566.84 小時（717 集）** 與 Mac M4 Pro 實測基準推算；RTX 3090 實際倍速依系統 CPU/PCIe/驅動與 `beam_size` 設定會有差異，**務必於第 6 節先實測 1 集校準實際 ETA**。

### 3.1 轉錄階段時間預估（EP1 ～ EP717 全重跑）

| 執行策略 | 解碼設定 | VRAM / RAM 估計占用 | 預估等效倍速 | 566.84 小時預估總耗時 | 精準度評價 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **策略 1：單 Worker 最高精度循序** | `large-v3` FP16, `beam_size=5`, `vad_filter=True`, `word_timestamps=True`, `condition_on_previous_text=True` | ~3.5–4.5 GB VRAM / ~3 GB RAM | **~15x – 22x** | **約 26 – 38 小時**（約 1.1 – 1.6 天） | **最高（基準線）** |
| **策略 2：單卡 2–3 Workers 並行（最推薦）** | 同上完全相同參數，透過 `ProcessPoolExecutor` 同時處理 2–3 集（每 Worker 各自跑該集的循序辨識），搭配非同步預下載下一集 MP3 | ~9–13 GB VRAM / ~8–12 GB RAM（遠低於 24GB/64GB 上限） | **~28x – 42x** *(註：GPU SM 飽和後非線性翻倍，視實際測試決定開 2 或 3 workers)* | **約 13.5 – 20 小時**（一個晚上～一天內） | **與策略 1 完全相同（零妥協）** |
| **策略 3：單卡 `BatchedInferencePipeline`** | `batch_size=16` + VAD 切片 | ~6–8 GB VRAM | ~40x – 70x | ~8 – 14 小時 | 較低（切斷跨段 `condition_on_previous_text` 上下文） |

**建議選擇「策略 2（2 Workers 起跳，實測 GPU 利用率後決定 2 或 3 Workers）」**：完全不犧牲單集內部 `beam_size=5` 與前後文連貫性，把原本 Mac 上需要 3 天的全集重跑壓縮到 **約半天至一天內完成**。

### 3.2 Stage 4 分析報告與網頁建置時間預估
- **Stage 4 財經分析報告（717 集）**：
  - **外部 LLM API（`src/analyze.py --workers 8`）**：約 **1～2 小時**。
  - **純本機 GPU LLM（等 Whisper 全部跑完後，用 3090 24GB 跑 Qwen 2.5/3 32B Instruct Q4，例如 vLLM / Ollama）**：約 **8～18 小時**（零 API 費用）。
- **編譯靜態網頁（`src/build_web.py`）**：**< 1 分鐘**。

### 3.3 硬碟空間需求（方案 A）
- **Python 虛擬環境 ＋ CUDA / cuDNN 套件**：約 **4 – 6 GB**（PyTorch/CTranslate2 CUDA 函式庫比 Mac MLX 版大）
- **Whisper `large-v3` CTranslate2 模型權重**：約 **3.1 GB**
- **717 集純文字成果**（`.json` + `.md` + 報告 + `site/`）：約 **0.4 – 0.6 GB**
- **暫存音檔**（2–3 Workers 同時處理最多保留 3 集 MP3）：約 **150 – 200 MB**（於 `/dev/shm` 解碼 WAV 不佔硬碟）
- **總計磁碟占用**：**約 8 – 10 GB**。

---

## 4. Ubuntu 環境建置規格

### 4.1 系統檢查與基礎工具
```bash
nvidia-smi                     # 確認 RTX 3090 (24GB) 與 CUDA Driver 正常
python3 --version              # 建議 Python 3.11 或 3.12（與 CTranslate2 / CUDA wheels 相容性最佳）
ffmpeg -version                # 若未安裝：sudo apt update && sudo apt install -y ffmpeg
free -h && df -h /dev/shm .    # 確認 64GB RAM 與 /dev/shm 可用空間
```

### 4.2 建立獨立環境與 CUDA 版相依套件
新增 `requirements-cuda.txt`（保留原 `requirements.txt` 給 macOS 使用）：

```text
faster-whisper>=1.1.0
opencc-python-reimplemented
feedparser
requests
pytest
nvidia-cublas-cu12
nvidia-cudnn-cu12
```

安裝方式（需確認 PyTorch / CTranslate2 與本機 CUDA 12 runtime 相容）：
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-cuda.txt
```

> 若測試出現 `libcudnn_ops.so.9 not found` 等動態連結庫路徑問題，於執行前將 `.venv/lib/python3.*/site-packages/nvidia/*/lib` 加入 `LD_LIBRARY_PATH`（並寫入啟動腳本 `scripts/run_plan_a_3090.sh` 內自動偵測匯出）。

---

## 5. 各模組升級實作規格

### 5.1 `src/config.py`
- 新增後端與硬體相關預設常數：
  - `TRANSCRIBE_BACKENDS = ("auto", "mlx", "faster-whisper")`
  - `FASTER_WHISPER_DEFAULT_MODEL = "large-v3"`
  - `PREPROCESS_AUDIO_DEFAULT = True`（Ubuntu 預設先轉 16kHz mono WAV 到 `/dev/shm` 若空間足夠）

### 5.2 `src/transcribe.py`（核心雙後端重構）
1. **後端自動偵測 `detect_backend(backend="auto")`**:
   - 若指定 `"mlx"` 或 `"faster-whisper"` 則直接使用。
   - `"auto"`：若 `platform.system() == "Darwin"` 且 `mlx_whisper` 可匯入 $\rightarrow$ `"mlx"`；否則若 `faster_whisper` 可匯入 $\rightarrow$ `"faster-whisper"`。
2. **新增 `preprocess_audio_to_wav(audio_path: Path, work_dir: Path) -> Path`**:
   - 呼叫 `ffmpeg -y -i <mp3> -vn -ac 1 -ar 16000 -af "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11" <wav>`。
   - 若 `/dev/shm` 可用且剩餘空間 $\ge 1\text{ GB}$，優先寫在 `/dev/shm/gooaye_<pid>_<slug>.wav`，轉完用 `try...finally` 確保立即刪除。
3. **新增 `_transcribe_with_faster_whisper(...)`**:
   - 以快取單例管理 `WhisperModel(model_name, device="cuda", compute_type="float16")`（單行程內只載入一次模型）。
   - 參數配置：
     - `language="zh"`
     - `initial_prompt=glossary.initial_prompt`
     - `beam_size=5`、`patience=1.0`、`best_of=5`
     - `temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)`
     - `compression_ratio_threshold=2.4`
     - `log_prob_threshold=-1.0`
     - `no_speech_threshold=0.6`
     - `condition_on_previous_text=condition_on_previous_text`
     - `word_timestamps=word_timestamps`
     - `hallucination_silence_threshold=2.0`
     - `vad_filter=True`
     - `vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 300}`
   - 將產出的 `segments` generator 轉為統一格式 list：`{"start", "end", "text", "avg_logprob"}`，接回既有的 `postprocess_segments(...)`、`render_transcript_markdown(...)` 與 `.json` 寫檔，確保輸出結構與 Mac 版 100% 一致。
4. **低信心旗標統計**：
   - 在輸出 `.json` metadata 增加 `low_confidence_segments`（統計 `avg_logprob < -0.65` 的段落時間戳與文字，方便後續人工或 LLM 複核）。

### 5.3 `src/pipeline.py`（多 Worker ＋ 預下載並行）
1. 新增 CLI 參數：
   - `--backend {auto,mlx,faster-whisper}`（預設 `auto`）
   - `--beam-size INT`（`faster-whisper` 預設 `5`）
   - `--no-vad`（預設開啟 VAD，除錯用可關）
   - `--no-audio-norm`（預設開啟 `ffmpeg` 16kHz loudnorm 預處理）
   - `--workers INT`（預設 `1`；Ubuntu 3090 建議設為 `2` 或 `3`）
2. **多 Worker 架構設計（`--workers > 1`）**：
   - 使用 `concurrent.futures.ProcessPoolExecutor(max_workers=args.workers)`（重要：CUDA context 不能跨 `fork` 共用，**必須使用 `multiprocessing.get_context("spawn")`**！）。
   - 每個 worker process 各自初始化一次自己的 `WhisperModel`（常駐於該 worker 進程內重複處理分配到的集數），透過 `download_episode_audio(..., force=force)` 下載 $\rightarrow$ 轉錄 $\rightarrow$ 驗證 `.md/.json` $\rightarrow$ 若 `--delete-audio` 則刪除該集 MP3。
   - 主進程即時彙整完成數、失敗紀錄（寫入 `data/logs/batch_failures.jsonl` 需加檔案鎖或統一由主進程寫入避免競爭）與整體 `ETA`。

### 5.4 `scripts/run_plan_a_3090.sh`
- 建立 Ubuntu 專用啟動腳本：
  - 自動探測並設定 `.venv` 內的 NVIDIA `cublas`/`cudnn` `LD_LIBRARY_PATH`。
  - 預設執行：
    ```bash
    .venv/bin/python -u -m src.pipeline \
      --all --delete-audio --backend faster-whisper --workers 2 "$@"
    ```
  - 建議搭配 `tmux` 或 `nohup` 在背景穩定掛機。

### 5.5 `tests/test_pipeline.py`
- 補充測試：
  - `detect_backend` 邏輯測試（Mock `platform.system()` / 模組匯入）。
  - `faster-whisper` segment 轉換與 `low_confidence_segments` 計算測試（Mock generator，不需真下載模型即可跑 CI 測試）。
  - `ffmpeg` 預處理指令組裝與暫存清理測試。

---

## 6. Ubuntu 3090 接手後的驗證與執行清單

依序完成以下步驟，確認精度與效能皆達標後再啟動全集重跑：

1. **環境與 GPU 檢查**
   - 執行 `nvidia-smi`、`ffmpeg -version` 與 `python -c "import ctranslate2; print(ctranslate2.get_cuda_count())"` 確認 CUDA 可用。
2. **實作升級與單元測試**
   - 依第 5 節完成 `requirements-cuda.txt`、`src/transcribe.py`、`src/pipeline.py`、`scripts/run_plan_a_3090.sh` 與 `tests/test_pipeline.py`。
   - 執行 `.venv/bin/pytest -v` 確認全數測試通過。
3. **單集高精度對比 Benchmark（關鍵步驟）**
   - 先備份目前 Mac 產出的 `EP717` 與 `EP1` 逐字稿（例如複製一份到 `/tmp/mac_baseline/`）。
   - 於 3090 執行 `.venv/bin/python -m src.pipeline --ep EP717 --force --delete-audio --backend faster-whisper`。
   - 比對三件事：
     1. **單集耗時與 GPU 利用率**（開 `watch -n 1 nvidia-smi` 觀察單 worker 的 VRAM 與 GPU-Util%，決定 `--workers` 開 `2` 還是 `3`）。
     2. **準確度對比**：比對 Mac 版與 3090 `beam_size=5 + vad + loudnorm` 版在 `EP717` 與 `EP1` 的專有名詞、數字與同音字表現，若發現新的高頻固定誤辨，立刻補進 `glossary.json`。
4. **雙 Worker 壓力與速度測試（試跑 4 集）**
   - 在 `tmux` 中試跑 `./scripts/run_plan_a_3090.sh --range 2 5 --workers 2`，確認：
     - CUDA `spawn` 多進程正常不報 OOM 或 race condition
     - `/dev/shm` 暫存 WAV 皆有被確實清除
     - `data/audio/*.mp3` 皆在轉錄驗證後被自動刪除
5. **EP1 ～ EP717 全集重跑（方案 A）**
   - 確認設定無誤後，清掉測試集或加上 `--force`（重跑 EP1 與 EP717 以統一全集品質）：
     ```bash
     tmux new -s gooaye
     ./scripts/run_plan_a_3090.sh --force
     ```
   - 跑完後檢查 `data/logs/batch_failures.jsonl` 是否有任何失敗集數；若有，直接重跑 `./scripts/run_plan_a_3090.sh`（不加 `--force`）即可自動補齊缺漏集數。
6. **產出全集 Stage 4 報告並編譯網站**
   - 執行 `src/analyze.py --all --workers 8`（或本機 vLLM/Ollama）補齊所有 717 集的財經重點報告。
   - 執行 `.venv/bin/python -m src.build_web` 重新編譯 `site/`，確認首頁收錄 717/717 集且時間軸與搜尋皆正常運作。
