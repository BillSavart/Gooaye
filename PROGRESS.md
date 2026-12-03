# 《Gooaye 股癌》全系列轉錄、Stage 4 財經分析與知識庫進度與後續計畫

> **最後更新**：2026-12-03 (+08:00)  
> **🔄 進行中**：逐字稿全面修正計畫（修正紀錄層、全集字典、詞庫比對、Qwen 受限修正），**接手前請先讀 [HANDOFF_CORRECTIONS.md](HANDOFF_CORRECTIONS.md)**  
> **遠端同步狀態**：**719 集**逐字稿（`EP1`～`EP719`）與 **719 份** Stage 4 報告皆已推送至 `origin/main`（全歷史與本機設定均維持 GitHub noreply 隱私信箱，0 筆音檔）  
> **硬體與空間狀態**：RTX 3090 目前被其他 Qwen（ollama）工作佔用，需要 GPU 的步驟先等它跑完；本地 MP3 已清空，磁碟剩餘 **69.1 GiB**

---

## 1. 目前總體進度總覽

| 階段 | 完成進度 | 涵蓋範圍 | 狀態說明 |
| :--- | :---: | :--- | :--- |
| **環境與管線建設** | **100%** | 全模組＋14 項單元測試 | `uv` Python 3.12 `.venv`、`faster-whisper 1.2.1` + `ctranslate2 4.9.1`；含單次 `>=30s` 空白稽核、`--repair-warnings`、`--no-hallucination-skip`、多區間 `[mm:ss]` 時間戳正規化與跳轉按鈕 |
| **Stage 1–3 音檔下載與轉錄** | **719 / 719 集<br>（100.0%）** | `EP1`（2020-02-27）～ `EP719`（2026-12-02）全數連續無缺 | 總音長 **567.69 小時**、**1,076,713 段**、**13,931,911 字**、0 失敗；已完成首批校對回寫（`bc19257`）；本地 39 GB MP3 已清空釋放磁碟 |
| **Stage 4 財經分析報告** | **719 / 719 集<br>（100.0%）** | `EP1`～`EP719` 全系列 **100% 連續無缺**（含手寫原版 `EP1`、`EP717`） | 全部 719 份報告通過全量結構與品質終檢（0 缺漏、0 孤立檔、0 壞 JSON、0 表格錯位、0 未配對／巢狀時間戳） |
| **Stage 5 靜態網站與 GitHub Pages** | **已部署上線<br>（100.0%）** | 719 集逐字稿＋719 份報告（2020–2026 全 7 年全文搜尋） | 純文字版（驗證 0 筆 `<audio>` / `soundon.fm` / `.mp3`）；保留改版樣式（`src/web_assets/`），推送 `main` 即由 `.github/workflows/deploy-pages.yml` 自動編譯發佈至 <https://billsavart.github.io/Gooaye/> |
| **Git 隱私與版控清理** | **100%** | 全部 8 筆 Commit（`644ec70`～`bbb5c82`） | 已重寫全部 Commit 作者／提交者信箱為 `26144629+BillSavart@users.noreply.github.com`，並清理本機 reflog 與舊物件 |

---

## 2. Stage 1–3 語音轉錄成果摘要（已完成）

- **執行歷程**：
  - **Run #1（2026-11-28 01:39～13:02）**：`EP1`～`EP233` + `EP717`（234 集，穩定速率 13.7x，0 失敗）。
  - **Run #2（2026-11-28 15:37～11-29 22:21）**：`EP234`～`EP716`（483 集，穩定速率 13.3x，0 失敗）。
  - **新集補轉（2026-11-29 22:23～22:27）**：`EP718 | 🦝`（51:09，耗時 258.1s，1,746 段，0 警告）。
  - **新集補轉（2026-12-03，Windows RTX 3080 10GB）**：`EP719 | garmin run 21k 02:08:28`（50:37，耗時 542.4s，1,527 段，0 警告）。設定與 3090 相同（`large-v3` FP16、beam 5、VAD、年份 prompt），`--workers 1`。同設定在 3080 重轉 `EP718` 與 3090 版比對：去標點後 96.7% 字相同，差異多為標點與單字；3080 版最長空白 3.3s（3090 版 6.1s），而且沒有 3090 版 44:27 那段約 100 個「呃」的幻覺（正式版未取代）。Windows 需要：`uv pip install --python .venv "faster-whisper>=1.1.0" "av<17" nvidia-cublas-cu12 "nvidia-cudnn-cu12>=9,<10"`、`winget install Gyan.FFmpeg`；`transcribe.py` 會自動把 `site-packages/nvidia/*/bin` 加進 DLL 搜尋路徑。
  - **異常集中修復（2026-11-29 22:32～23:34）**：以 `--repair-warnings`（`condition_on_previous_text=False` + 關閉 `hallucination_silence_threshold`）雙 worker 重跑全系列 20 集品質警告集數（速率 15.8x，耗時 62 分鐘）：
    - 3 集長重複幻覺（`EP28`、`EP626`、`EP664`）100% 清除。
    - 16 集 `>=30s` 語音漏段全數救回（含 `EP681` 原漏掉的 419.6 秒／7 分鐘，救回 2,795 字、最大間隔降至 2.5 秒）。
    - 唯一留存的 `EP248`（`01:19–02:13`，55.1 秒空白）已以無濾鏡實測確認 `no_speech_prob=0.83–0.86`，屬片頭純音樂無人聲區段。
- **全系列品質指標**：時間軸覆蓋率中位數 **99.94%**（最低 **99.23%**，零截斷）、語速密度中位數 **409.7 字/分**、最大段間間隔中位數 **3.06 秒**。
- **已決議維持版本之微瑕疵**：全量深掃另發現 62 集存在單次 15–29.9 秒短空白（佔總時長 <0.07%，部分為靜音或停頓）及極少數 4–5 次短重複／2 集單句字幕幻覺詞，對閱讀與 AI 分析影響極微，已決議維持現有高品質版本不再全面重轉。

---

## 3. Stage 4 財經分析報告：做了什麼、怎麼做的

### 3.1 做了什麼（產出格式與內容規格）
針對每一集已完成轉錄的逐字稿，自動產出對應的兩份檔案（`EP1` 與 `EP717` 保留原本手寫高標報告）：
- `data/reports/<slug>_report.json`：嚴格符合 JSON Schema 的結構化資料（便於未來二次檢索、統計或重繪排版）。
- `data/reports/<slug>_report.md`：供閱讀與靜態網站編譯使用的完整財經報告，包含 **6 大標準章節**：
  1. **一句話總結、主題標籤與單集基本資訊**：40–90 字核心摘要、3–6 個族群／主題標籤，以及與逐字稿聯動的元資料表。
  2. **節目結構分段索引**：區分業配、生活閒聊、投資心法、正片、供應鏈、族群輪動、美股焦點、QA 等段落與時間區間。
  3. **總經、政策與大盤觀點**：逐條整理市場節奏、總經政策、地緣政治與資金控管觀點，並附 `[mm:ss]` 時間戳。
  4. **個股、產業與供應鏈拆解表**：列出本集提及的標的／產業、核心邏輯、多空立場／風險提示與對應時間戳。
  5. **QA 聽眾問答重點**：保留聽眾暱稱、提問主題與主持人回覆重點及時間區間。
  6. **語音辨識待複核清單**：結合 ASR 低信心訊號與財經上下文，自動標出同音誤辨與推測正確詞彙（例如 `M3E → M31 (6643)`、`茂聯 → 貿聯`、`優勢的劉董 → 優式資本劉董`、`在Type方面 → 在台股方面`）。

### 3.2 怎麼做的（技術架構、執行方式與防呆設計）
1. **雲端並行工作流架構（零 GPU 佔用）**：
   - 因本機環境未設定 `GEMINI_API_KEY` / `OPENAI_API_KEY`，我們採用 Antigravity 內建的 `run_workflow` 動態工作流（腳本位於本對話暫存區 `scratch/stage4_workflow.py`，與專案 [src/analyze.py](src/analyze.py) 採用完全一致的 Prompt 規範、JSON Schema 與 Markdown 渲染邏輯）。
   - 使用 **`model="flash"`**（Gemini Flash 等級輕中量雲端模型，消耗 Antigravity 帳號配額）搭配 `asyncio.Semaphore(8)` **8 路並行**，每 40 集切為一個階段，全程只使用網路與少量 CPU，**完全不碰本機 RTX 3090**。
2. **高精準度輸入組裝與強制 Schema 驗證**：
   - 直接讀取 `data/transcripts/<slug>.json`，以 `group_segments_into_paragraphs()` 壓縮成帶時間戳的自然段落。
   - 自動在 Prompt 內注入兩項高價值校對輔助資訊：
     - `context_watch_terms`（財經語境同音詞對照表，如廣大／廣達、紅海／鴻海、卸貨／現貨）。
     - **Top 30 最低信心 ASR 片段**（依 `min_word_prob` 與 `avg_logprob` 排序，附上詞級信心機率），讓模型能精準揪出潛在誤聽。
   - 透過工作流 `schema=STAGE4_SCHEMA` 強制代理在單一回合內直接以合法結構化 JSON 回傳（不呼叫額外讀檔或終端工具），並以原子寫入（暫存檔 + `os.replace`）即時保存 `.json` 與 `.md`。
3. **斷點續跑與 HTTP 429 自動停損**：
   - 每次啟動前會自動檢查既有 `_report.md` 與 `_report.json` 完整性，已完成的集數（含 `EP1`、`EP717` 與先前跑完的批次）一律自動跳過。
   - 加入 **429 / `RESOURCE_EXHAUSTED` 自動停損機制**：一旦任一並行 worker 撞到個人配額上限，立刻旗標停損、停止派發後續新集數且不重試浪費額度，同時讓已在執行中的同批集數安全寫檔收尾並記錄配額重置倒數；非配額偶發異常則單集自動重試 1 次並隔離記錄至 `data/logs/analyze_failures.jsonl`，不會拖垮整批。
4. **時間戳多格式修復與網站改版整合**：
   - 全量抽檢 501 份報告時，發現舊版時間戳正則遇到逗號多區間（如 `[23:05-23:30, 28:40-29:00]`）會產生巢狀括號（如 `[23:05-[23:30]`）。
   - 已於 [src/analyze.py](src/analyze.py)（及工作流腳本）改寫 `normalize_bracketed_timestamps()`，並直接由既有 499 份 `_report.json` **確定性重新渲染 331 份 `.md`**（0 額外 AI 成本），讓全 501 份報告未配對括號時間戳降為 **0 筆**。
   - 合併遠端網頁改版時完整保留 `src/web_assets/style.css`、`src/web_assets/app.js` 與 `.github/workflows/deploy-pages.yml`，並微調 [src/build_web.py](src/build_web.py) 的 `inject_timestamp_buttons()`，使單點、區間與逗號多區間方括號時間戳皆可轉為同頁逐字稿跳轉按鈕（`ts-btn`）。

### 3.3 已完成批次執行紀錄與品管驗證

| 批次 | 時間與耗時 | 涵蓋集數 | 完成數 / 非配額失敗 | 報告大小中位數（最小 ~ 最大） | 中位數（分段 / 總經 / 個股 / QA / 複核） |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **單集驗證** | 11-29 23:54（67s） | `EP2` | 1 / 0 | 14.8 KB | 6 / 5 / 10 / 5 / 4 |
| **Batch 1** | 11-29 23:57～00:31（34m） | `EP3`–`EP175` + `EP191` | 174 / 0 | **15.3 KB**（7.9 ~ 22.6 KB） | 6 / 5 / 10 / 8 / 11 |
| **Batch 2** | 11-30 10:31～11:05（33m） | `EP176`–`EP344` | 168 / 0（429 停損） | **16.1 KB**（11.6 ~ 23.5 KB） | 6 / 5 / 11 / 9 / 12 |
| **Batch 3** | 11-30 12:02～12:35（33m） | `EP345`–`EP500` | 156 / 0（無停損） | **16.4 KB**（12.5 ~ 23.6 KB） | 6 / 4 / 10 / 11 / 11 |
| **Batch 4** | 12-01 15:16～15:39（23m） | `EP501`–`EP600` | 100 / 0（無停損） | **17.4 KB**（11.2 ~ 24.5 KB） | 6 / 4 / 10 / 12 / 14 |
| **Batch 5** | 12-01 15:46～15:51（4.7m） | `EP601`–`EP617` | 17 / 0（無停損） | **17.3 KB**（14.9 ~ 20.8 KB） | 6 / 4 / 11 / 13 / 9 |
| **最新單集** | 12-01 15:54～15:56（103s） | `EP718` | 1 / 0（無停損） | **22.7 KB** | 7 / 6 / 13 / 13 / 15 |
| **Batch 6（最終收官）** | 12-01 23:15～23:39（24.2m） | `EP618`–`EP716` | 99 / 0（無停損） | **17.8 KB**（12.4 ~ 24.1 KB） | 6 / 4 / 11 / 12 / 14 |
| **最新單集補完** | 12-03 | `EP719` | 1 / 0 | **28.0 KB** | 6 / 6 / 12 / 12 / 19 |

- **全系列 719 / 719 份報告自動化終檢結果**：`EP1`～`EP719` 缺漏 **0 集**、孤立檔 **0 個**、損毀 JSON **0 筆**、AI 報告過短（`<6 KB` 或缺欄位）**0 筆**（全系列中位數 **15.5 KB**，僅 15 分鐘片長之手寫原版 `EP1` 為 5.7 KB）、Markdown 表格錯位 **0 筆**、未配對／巢狀括號時間戳 **0 筆**。

---

## 4. 目前空間與資源配置

- **RTX 3090**：完全閒置（0 運算進程），可隨時進行其他模型訓練。
- **專案磁碟占用**：
  - `data/audio/`：**0 GB**（718 集 MP3 已清空；所有原始連結仍保存於 `data/episodes_manifest.json`，需要時可單集重抓）
  - `data/transcripts/`（718 集 `.json` + `.md`）：**437.0 MiB**
  - `data/reports/`（718 份 `.md` + 716 份 `.json`）：**23.3 MiB**
  - `site/`（本機建置產物，已列入 `.gitignore`）：**116.9 MiB**
  - `.venv/`：`2.5 GB`、`~/.cache/huggingface`（`large-v3` 模型）：`2.9 GB`
  - **磁碟剩餘可用空間**：**69.1 GiB**

---

## 5. 後續執行計畫（Roadmap）

### Phase 1 & Phase 2（全系列 718 / 718 轉錄與 Stage 4 收官）— 已全數完成並推送上線
- 已完成全系列 **718 / 718 集（100.0%）** 語音轉錄與 Stage 4 深度財經分析報告。
- 已完成全量終檢、`.venv/bin/pytest -v`（**14 / 14 通過**）與 `.venv/bin/python -m src.build_web`（驗證 0 筆 `<audio>` / `soundon.fm` / `.mp3` 殘留）。
- 已提交並推送全系列 718 集報告與進度文件至 `origin/main`，由 `.github/workflows/deploy-pages.yml` 自動編譯發佈完整版至 <https://billsavart.github.io/Gooaye/>。

### Phase 3：長期每週新集數增量維護（`EP719+`）
《股癌》固定每週三、六更新，未來有新集數時僅需執行輕量增量流程（約 4–5 分鐘／集，不重跑舊集）：
```bash
# 1. 抓取並轉錄最新集數（加上 --delete-audio 可於品質驗證通過後自動刪除 MP3 省空間）
./scripts/run_3090.sh --delete-audio

# 2. 驗證最新集數品質（若出現警告，加跑 --repair-warnings --offline-manifest）
.venv/bin/python -m src.pipeline --audit --offline-manifest

# 3. 針對最新一集執行 Stage 4 報告分析（工作流或 src.analyze --ep EP719）

# 4. 推送至 main，GitHub Actions 自動編譯發佈 GitHub Pages
git add data/episodes_manifest.json data/transcripts/ data/reports/ PROGRESS.md
git commit -m "Add EP719 transcript and Stage 4 financial report"
git push origin main
```

### Phase 4（可選長期優化）
- **詞庫回饋強化**：從 Stage 4 報告第 6 節「語音辨識待複核清單」中挑出高頻穩定誤辨詞，定期補充進 [glossary.json](glossary.json)，持續提高未來 `EP719+` 的一次轉錄準確率。
- **他機同步備忘**：若在 Mac 或其他裝置開啟此 Repo，請先同步隱私信箱與重寫後的歷史，避免舊 Commit 或個人信箱回流：
  ```bash
  git config user.email "26144629+BillSavart@users.noreply.github.com"
  git fetch origin && git reset --hard origin/main
  ```
- **極致零漏段補跑（可選）**：未來若想把先前深掃出的 65 集微瑕疵（15–29 秒短空白等）也清零，可在 GPU 閒置時以 `--no-condition-on-prev --no-hallucination-skip --force` 針對性補跑（約 3.5 小時）。

### Phase 5：逐字稿全面修正（進行中，2026-12-02 起）
- 完整計畫、目前進度與接手規則見 **[HANDOFF_CORRECTIONS.md](HANDOFF_CORRECTIONS.md)**。
- 新增 `src/corrections.py`（修正紀錄層）與 `src/config.py` 的 `CORRECTIONS_DIR`。
- **第 1 步完成（2026-12-02，Windows）**：8,115 段人工校對轉成 `data/corrections/` 的 690 個檔案、8,750 筆修正；`transcribe.py` 的重建與重轉都會先套用修正紀錄，`rebuild --check` 0 變動、0 conflict，`pytest` 39 passed。現在修改逐字稿請寫進 `data/corrections/`，再執行 `python -m src.corrections rebuild`。
- **第 2 步完成（2026-12-03）**：全集字串規則已撤回（分不出「微影技術」和「緯穎」），改成 `src/qwen_judge.py` 用本機 Qwen 逐處判斷 6,098 處（第一輪 + 帶詞義提示的補問），Claude 抽查後在 687 集套用 5,978 處修正（`data/corrections/`，0 conflict）。另外：最近幾集的 Castle 改成 Kessel（NVIDIA × SpaceX 太空運算平台），轉錄提示詞也加了 Kessel。第二輪（2026-12-03）判主持人稱呼的變體 3,904 處（AIDA、愛大、艾大、矮大、Ida、A大、來大），Claude 抽查後駁回 52 處真詞（本來大家、我愛大家、Q&A大家…）、補改 11 處，在 573 集再套用 3,487 處（累計 18,195 筆修正，0 conflict）。細節見 HANDOFF 第 5 節第 2 步 4b。
