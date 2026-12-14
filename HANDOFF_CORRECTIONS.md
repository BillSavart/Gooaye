# 交接文件：逐字稿全面修正計畫（Transcript Corrections）

> **建立日期**：2026-12-02  
> **交接原因**：從 Ubuntu（RTX 3090，GPU 目前被別的 Qwen 工作佔用）換到 Windows（RTX 3080 + 32GB RAM，已裝 Qwen 27B q4_0）繼續做。  
> **給接手的 Claude / 開發者**：先讀完「1. 現況」與「2. 規則」再動手。程式碼的實際狀態以 `src/corrections.py` 為準。

---

## 0. 一句話目標

把 718 集逐字稿（1,390 萬字）裡的辨識錯誤系統性地修掉。原則是：**原始辨識結果（`raw_text`）永遠不動，每一筆修正都記成可以重播、可以撤銷的紀錄**。修正由便宜到貴分層進行：全集字典 → 外部詞庫加拼音比對 → Qwen 受限修正 → 回頭聽音檔 → 人工審核。

---

## 0.5 最新進度（2026-12-14）：接手先看這裡

> **單集新集數標準作業流程已獨立收錄於 [`WORKFLOW_NEW_EPISODE.md`](./WORKFLOW_NEW_EPISODE.md)，並正式實作三輪本機精修工具 [`src/episode_polish.py`](./src/episode_polish.py)。**

- **2026-12-10 ~ 2026-12-14 重大里程碑（全集 722 / 722 雙模型精修竣工）**：
  - **本機模型升級**：LM Studio 更新至 Bionic 1.2.5-3（`llama.cpp` CUDA12 2.86.1+），下載並切換至 **`qwen4-35b-a3b`**（`unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS`，33.82 GB，存放於 NVMe SSD `D:\Bill\LMModels\unsloth\Qwen4-35B-A3B-GGUF\`，開啟 Engram mmap + MTP，速度 10.9 tok/s 為舊版 27B 的 3.4 倍），刪除舊 `Qwen3.8-27B-GGUF` 釋放 17.74 GB；`src/qwen_judge.py` `DEFAULT_MODEL` 更新為 `"qwen4-35b-a3b"`。
  - **全庫 720 集 Dual-ASR（選項 B）100% 完工（`f0fab26c` + `85025ea6`）**：
    - 完成全庫 Breeze-ASR-25 轉錄（720/720）與 Qwen4 雙共識仲裁（10,921 / 10,925 塊，產出 7,158 筆候選＋人工補收最後 4 塊 error：`EP381`、`EP413`、`EP527`、`EP53`）。
    - 分兩波完成 100% 全量嚴格二審（Wave 1：16 個分片 2,701 筆由旗艦模型精審套用 2,127 項跨 340 集；Wave 2：剩餘 27 個分片 4,285 筆由本機 Qwen4 免費二審＋168 筆 HTTP 400 與 ~100 筆高風險標記人工精審，套用 2,779 項跨 373 集），徹底過濾換行注入、簡體字、回退既有人修與跨段重複貼上。
    - 修復 `src/dual_asr.py` 缺少 `load_hints(path)` 參數、長 prompt HTTP 400（裁切 Breeze 與上下文、`max_tokens=1024`）、Windows `Ctrl+C` 結束與同段多筆編輯未同步 `s["text"]` 衝突等問題。
  - **新集數一條龍完成**：
    - **`EP721 | 🌵`（2026-12-09，`f0fab26c`）**：雙模型轉錄＋266 筆精修＋Stage 4 報告＋清空音檔。
    - **`EP722 | 🦦`（2026-12-12，`86b9ea64`）**：雙模型轉錄＋本機 Qwen4 三輪反覆精修（241 筆）＋Stage 4 報告＋清空音檔。
  - **單集三輪精修工具正式化（2026-12-14）**：新增 `src/episode_polish.py`、`tests/test_episode_polish.py` 與 `WORKFLOW_NEW_EPISODE.md`。
  - **最新全庫健康指標**：**722 / 722 集**逐字稿與 Stage 4 報告齊全、累計 **`34,864` 筆** overlay 紀錄、`rebuild --check` **0 conflict**、`data/audio/` **0 檔**、`site/` **0 音檔外洩**（僅既有 `EP248` 55.1s 迷因歌靜音警告）。

### 歷史進度（2026-12-06 以前）

- **完成**：
  - 第 1 步：修正紀錄接進主程式。
  - 第 2 步：Qwen 逐處判斷，包含第 4b 輪和 CrowdStrike。
  - 第 3 步：外部詞庫加拼音比對的第一輪，以及「回答／回檔／輝達」補問。
  - **第 5A 步（2026-12-04，`d571a3b`）**：擴充 `src/qwen_judge.py --pairs-file`，完成高投資報酬率三批判斷（6,649 題、0 error），新增 288 筆覆寫至 `qwen_review.json`（總計 596 筆），寫入 4,257 處（涵蓋 672 集）。
  - **新集補轉與精修（2026-12-06，`594b0ae`）**：完成 `EP720 | 🌰`（2026-12-05，50:49）本地 RTX 3080 無幻覺重轉（0 警告）、269 筆 `source="review"` 逐字稿打磨與 Stage 4 報告，並清空 `data/audio/` 全部本地 MP3；已推送至 `origin/main`。
  - **第 5B 步（2026-12-06，`8d0edb0`＋error 區塊補收，`f13ba77`）**：實作 `src/qwen_correct.py`、`data/corrections/queue/step5b_extra_spots.jsonl` 與 `tests/test_qwen_correct.py`（`pytest` **79 passed**）；跑完 `--confirm --workers 2` 共 2,451 chunk（14 筆 JSON 截斷 error），套用 **1,267 處**（跨 537 集）＋ 14 筆 error 區塊補收 8 集 15 筆 `source="review"`。
  - **極致打磨計畫 Tier 1 → Tier 5（2026-12-06）**：
    - **Tier 1（幻覺／被拒候選／英文 OOV／回音重複）**：下載本機快取 `Breeze-ASR-25` FP16 進行 14 段音檔交叉實測，清理 18 集 46 處幻覺與跨語系亂碼（並確認 EP248 55.1s 空窗為〈單車變摩托〉迷因歌）；完整挖掘 Stage 5B 全部 794 筆被拒候選寫入 126 集 174 處；稽核全庫 1,461 個 OOV 英文詞修補 95 集 125 處（並音檔確認 EP351 英文段為真實 AI 配音展示）；刪除 142 集 205 處物理不可能的 Whisper 邊界回音重複段。
    - **Tier 2（OpenCC＋台灣正體＋贊助商全庫掃蕩）**：精準套用 605 集 2,037 處＋10 集 31 處贊助商補收（`掛號→括號` 687 處並保留全 6 處醫療掛號、`賬*→帳*`、`臺積→台積`、`網絡→網路`、`是隻*→是只*`、`報道→報導`、`裡麵/後麵/雙麵`、`為瞭/說明瞭/證明瞭`、`槓杆→槓桿`、`國外→股癌` 60 處業配、百靈果／犀牛盾／飛利浦／天賺法師／喬致庸／五倍魚油／森歐黎漾等）。
    - **Tier 3（Dual-ASR 管線＋全庫崩潰段音檔搶救）**：實作 `src/dual_asr.py` 與 `tests/test_dual_asr.py`（Breeze-ASR-25 串流轉錄即刪 MP3、Breeze 區段雙側錨點對齊 diff、Qwen 雙模型仲裁＋聲學背書驗證）；實測 `EP720` 全集 `20.0x RT`（2.54 分/集、24 高訊號區塊、救回 7 處漏句／誤聽）；另以 `avg_logprob < -0.5`＋重複迴圈掃描揪出並音檔救回 16 集 63 處重災區（含 `EP718` 30 秒 `呃呃呃` 迴圈完整還原、`EP536`/`EP529` 英文川普口音、`EP704 destin.me→曼報Pro`、`EP271` 西文幻覺、`EP239` 明鏡幻覺等）。
    - **Tier 4（全庫受限 LLM 掃描模式）**：擴充 `src/qwen_correct.py` 支援 `--mode low-conf`（23,109 區塊，自動濾除單字虛詞並標註低信心詞）與 `--mode full`（67,876 區塊，覆蓋 100% 全部 1,080,329 非空段落），附 `--ep-range`、`--newest-first` 與保護 2024–2026 新詞的 `SWEEP_SYSTEM_PROMPT`。
    - **Tier 5（`glossary.json` 升級＋全檢）**：新增 39 條零誤傷規則、2024+ `era_initial_prompts`／`era_hotwords` 與 `掛號→括號` 觀察詞；`pytest` **88 passed**，全 720 集累計 **29,825 筆** overlay 紀錄、`rebuild --check` **0 conflict**。
- **跳過**：第 4 步（評估基準）。使用者不想人工校對。
- **後續長時間 GPU 批次（皆支援斷點續跑，直接貼於 PowerShell 執行）**：
  1. **全庫 Dual-ASR（Breeze-ASR-25 串流轉錄＋自動刪 MP3，約 2.5 分/集，可分批跑）**：
     ```powershell
     $env:PYTHONUTF8="1"
     .venv\Scripts\python.exe -m src.dual_asr transcribe --newest-first --batch-size 16
     .venv\Scripts\python.exe -m src.dual_asr diff
     $env:LMSTUDIO_URL="http://localhost:1235/v1"
     .venv\Scripts\python.exe -m src.dual_asr arbitrate --confirm --workers 2
     lms unload --all
     .venv\Scripts\python.exe -m src.dual_asr apply --agreed-only --write
     .venv\Scripts\python.exe -m src.corrections rebuild
     ```
  2. **全庫低信心／全段落受限 LLM 掃描（`--mode low-conf` 23,109 塊，或 `--mode full` 67,876 塊）**：
     ```powershell
     $env:PYTHONUTF8="1"; $env:LMSTUDIO_URL="http://localhost:1235/v1"
     .venv\Scripts\python.exe -m src.qwen_correct run --mode low-conf --newest-first --confirm --workers 2
     lms unload --all
     .venv\Scripts\python.exe -m src.qwen_correct report --mode low-conf
     .venv\Scripts\python.exe -m src.qwen_correct apply --mode low-conf --only-agreed --min-confidence high --write
     .venv\Scripts\python.exe -m src.corrections rebuild
     ```
- **工作方式**：
  - 審核交給助手決定。使用者說過「我懶得審 你覺得是什麼就是什麼」。
  - 長時間的 Qwen 工作給使用者 PowerShell 指令，在自己的終端機跑。跑完一定要 `lms unload --all`。
  - commit 和 push 前先問。

---

## 1. 現況（2026-12-02 交接時）

### 1.1 已經確認的事實

| 項目 | 數值／說明 |
|---|---|
| 逐字稿總段數 | 1,076,713 段 |
| 已有人工修正的段落 | **8,115 段**，分布在 **690 集** |
| 轉成修正紀錄後 | **8,750 筆**，試跑重播 **0 失敗** |
| 修正來源（依 git commit） | `bc19257` 5,731 筆、`d43172a` 1,542 筆、`a4277a0` 1,477 筆（都是 Stage 4 校對回寫，沒有其他不明來源的差異） |
| Stage 4 報告裡還沒處理的待複核項目 | **3,591 筆**，分布在 707 集（`data/reports/*_report.json` 的 `review_terms`） |
| `.md` 和 `.json` 的一致性 | 內容完全一致；只有 26 集的「轉錄耗時」有小數點四捨五入差異（無害，重建後會自動統一） |

### 1.2 ~~最重要的風險~~（2026-12-02 第 1 步已解除）

人工修正原本只存在 `segments[].text`，`reprocess_transcript_json()` 或 `--force` 重轉會從 `raw_text` 重建而洗掉校對。**第 1 步完成後兩者都會先套用 `data/corrections/` 的修正紀錄**，前提是 `data/corrections/` 已經 commit／存在。

### 1.3 程式碼狀態

| 檔案 | 狀態 |
|---|---|
| `src/corrections.py` | ✅ 資料格式、diff 轉修正、套用修正、`migrate`、`rebuild`、`stats`。第 1 步修了兩個問題（見下方） |
| `src/config.py` | ✅ `CORRECTIONS_DIR = data/corrections` |
| `src/transcribe.py` | ✅ 新增 `rebuild_transcript_files()`；`reprocess_transcript_json()` 改呼叫它（**不再覆寫 `initial_prompt`**，只在內容變動時寫檔）；`transcribe_episode()` 在 `postprocess_segments()` 後套用修正紀錄，conflict 印到 stderr、紀錄保留 |
| `tests/test_corrections.py` | ✅ 25 項，含模擬 `--force` 重轉（全套 39 項通過） |
| `data/corrections/` | ✅ 690 個檔案、8,750 筆（`git:bc19257` 5,731、`git:d43172a` 1,542、`git:a4277a0` 1,477） |

第 1 步順手修掉的兩個 `corrections.py` 問題：

1. **Windows 上來源標錯**：git 預設把中文檔名轉成 `"\345\217..."`，Windows 的 `Path` 又把 `\` 當分隔符號，2,241 筆被標成 `pre-review`。改成 `git -c core.quotepath=false` 並用 `/` 切路徑
2. **子字串修正會重複套用**：EP256 真實的 `Marvel→Marvell`（在段尾，`after` 為空）在全集字典先把它改好之後重建，完整前後文仍然對得上而變成 `Marvelll`；`Ida→癌大` 放寬前後文後也會改到 `Florida`。現在比對不准從英文單字中間切開，而且「已經改好」（完整前後文）的檢查排在放寬前後文之前

---

## 2. 接手規則

1. **不要直接改 `data/transcripts/*.json` 的 `text`**。所有修正都要寫進 `data/corrections/EPxxx.jsonl`，再用 `rebuild` 重建。（過去 Stage 4 回寫是直接改 `text`，這個做法要停止。）
2. **GPU 是共用的**：動用 GPU 或 Qwen 前先跑 `nvidia-smi`，確認沒有別的工作在跑。CPU 工作加上 `CUDA_VISIBLE_DEVICES=""`，Linux 或 WSL 上再加 `nice -n 19`。
3. **Qwen 只提出修改，不准重寫全文**（理由見第 5 步）。
4. 推到 `main` 時，只要改到 `src/**`、`data/transcripts/**` 或 `data/reports/**`，就會觸發 GitHub Pages 重新部署。這沒有壞處，建置失敗時舊網站會保持上線；`data/corrections/` 不在觸發清單裡。
5. 依專案慣例，commit 和 push 前先問過使用者。

---

## 3. 修正紀錄（overlay）的設計

### 3.0 公式

```
segment.text = apply_edits( normalize_segment_text(raw_text, OpenCC, glossary), 該段的修正紀錄 )
```

`normalize_segment_text` 已經包含 OpenCC 簡轉繁、標點正規化和 `glossary.json` 的 `exact_replacements`。

### 3.1 檔案格式：`data/corrections/EP123.jsonl`

每一行是一筆修正（以下是 EP120 的真實例子，原句「然後因為我不知道先向老闆怎麼樣，」）：

```json
{"start": 2668.42, "pos": 8, "before": "我不知道", "from": "先向", "to": "鈊象", "after": "老闆怎麼", "source": "git:d43172a"}
```

| 欄位 | 意義 |
|---|---|
| `start` | 所屬段落的開始秒數，用來找回段落 |
| `pos` | `from` 在「套用當下」字串裡的位置，只用來提示（有多個相同字串時選最近的） |
| `before` | 左側最多 4 個字，**已修正**的文字（因為修正從左到右依序套用） |
| `after` | 右側最多 4 個字，**還沒修正**的原文 |
| `from` / `to` | 錯字 → 正確字。插入時 `from` 為空，刪除時 `to` 為空 |
| `source` | `git:<hash>`（轉移過來的歷史校對）、之後會有 `dict`、`lexicon`、`llm:<model>`、`human` |
| `note` | 選填 |

**同一段裡，檔案中的順序就是套用順序**（`save_edits` 只依 `start` 做穩定排序）。新的修正用 `record_change()` 附加在後面，像疊圖層一樣疊上去，不需要重算舊的。

### 3.2 套用結果的狀態（`apply_edit` 回傳）

| 狀態 | 意義 |
|---|---|
| `applied` | 完整前後文都對上，已套用 |
| `applied_relaxed` | 前後文縮短到 2、1、0 字才對上（例如 glossary 改了附近的字），而且位置要在 `pos` 附近 |
| `already` | 找不到錯字，但正確字已經在那裡（通常是新的全集字典已經修好了）→ 之後可以清掉 |
| `retimed` | 重轉後斷句不同，在 ±15 秒內的其他段落找到並套用 |
| `conflict` | 找不到。**不會亂改**，只回報，需要人工處理 |

---

## 4. Windows 上的環境準備

### 實際採用（2026-12-02）：Windows 原生 Python + LM Studio

- `uv venv --python 3.12 .venv` 後 `uv pip install --python .venv -r requirements-web.txt pytest`；指令一律加 `PYTHONUTF8=1`（Git Bash：`export PYTHONUTF8=1`；或 `setx PYTHONUTF8 1` 後重開終端機），執行檔在 `.venv/Scripts/python`
- 不需要 WSL，也不用另裝 ollama：Qwen 用已裝好的 **LM Studio**（模型 `qwen/qwen3.8-27b`，17.7 GB）。用 `lms server start` 開啟 OpenAI 相容 API（預設 `http://localhost:1234/v1`；這台機器實際開在 **1235**，`src/qwen_judge.py` 用環境變數 `LMSTUDIO_URL` 指定），第 5 步的「只輸出 JSON」用 `response_format: {"type": "json_schema", ...}`，對應 ollama 的 `format`
- LM Studio 載入模型時就會佔住約 9.5 GB 顯示記憶體；不用 Qwen 的時候可以 `lms unload --all` 釋放

### 替代方案：WSL2（Ubuntu）

- 在 WSL 裡 clone 到 Linux 檔案系統（例如 `~/Gooaye`），**不要放在 `/mnt/c/...`**，那裡讀寫上千個小檔案非常慢
- bash 腳本、`nice` 都能照常使用，也沒有編碼和換行的問題
- 從 WSL 連 Windows 上的 ollama：開啟 WSL 的 mirrored networking 就能用 `localhost:11434`；否則在 Windows 設 `OLLAMA_HOST=0.0.0.0`，WSL 改連 Windows 主機的 IP

### 如果直接用 Windows 的 Python

- 先執行 `setx PYTHONUTF8 1` 再重開終端機。否則 Python 預設用 cp950 讀寫檔案，遇到中文會出錯
- 不要把 Git for Windows 的 `core.autocrlf` 改成 `false`。Python 在 Windows 寫檔會產生 CRLF 換行，預設的 `true` 會在 commit 時轉回 LF；改成 `false` 的話，1,436 個資料檔都會變成被修改

### 共通

- `requirements.txt` 裡有 macOS 專用的 `mlx-whisper`，在 Windows／Linux 上裝不起來。CPU 工作只需要：
  ```bash
  pip install -r requirements-web.txt pytest
  # 第 2 步（src/mine_rules.py、src/qwen_judge.py）再加：wordfreq jieba；第 3 步再加 pypinyin
  ```
- Git 身分設定見 `PROGRESS.md` 的「他機同步備忘」（要用 noreply 信箱）

---

## 5. 接下來的步驟（依序）

### 第 1 步：把修正紀錄接進主程式（CPU，最優先）— ✅ 2026-12-02 完成

實際結果：`migrate` edits=8750、replay_failures=0；`rebuild --check` json=0、md=0、8,750 筆全部 `applied`、0 conflict；`pytest` 39 passed。另外跑了一次 `rebuild`，把 26 集 `.md` 的「轉錄耗時」統一成 JSON 的值（每集只改那一行）。`rebuild --check` 現在會同時檢查 `.md`，可以當成不變量檢查：任何人直接改了 `data/transcripts/` 的 `text`，它都會報出來。

原始規格（留作參考）：

1. 在 `src/transcribe.py` 新增：
   ```python
   def rebuild_transcript_files(json_path, md_path=None, glossary=None, converter=None,
                                corrections_dir=CORRECTIONS_DIR, write=True) -> dict:
       # 回傳 {"json_changed": bool, "md_changed": bool, "overlay": OverlayReport}
   ```
   流程：從 payload 的 `raw_text` 組出輸入 → `postprocess_segments()` → `corrections.apply_overlay(segments, load_edits(episode_key(slug)))` → `extract_low_confidence_segments()` → 更新 `text`、`segments`、`low_confidence_segments`、`context_watch_terms` → `render_transcript_markdown()` → 有變動才寫檔。
   - **不要覆寫 `initial_prompt`**。現在的 `reprocess_transcript_json()` 會用目前的 glossary 改掉它，但這個欄位記錄的是轉錄當時實際用的 prompt，改掉就失真了
2. 讓 `reprocess_transcript_json()` 改成呼叫上面的函式
3. 在 `transcribe_episode()` 的 `postprocess_segments()` 之後也套用修正紀錄，有 conflict 就印出來（紀錄保留，不刪）
4. 新增 `tests/test_corrections.py`，至少涵蓋：
   - diff → 修正 → 重播要能完全還原：相鄰的修正、插入、刪除、同一段出現多次相同字串、英文單字
   - 修正已經被套用過 → `already`
   - 原文對不上 → `conflict`（而且不能改到任何字）
   - 重轉後斷句改變 → `retimed`
   - `record_change()` 疊加第二層修正
5. 依序執行並確認數字：
   ```bash
   python -m src.corrections migrate          # 預期：edits=8750，replay_failures=0
   python -m src.corrections rebuild --check  # 預期：0 集變動、0 conflict
   python -m src.corrections stats
   pytest -q
   ```
6. 一起 commit：`data/corrections/`、`src/`、`tests/`

### 第 2 步：從歷史校對挖出全集字典（CPU，CP 值最高）— ✅ 改成「Qwen 逐處判斷」；第一輪 + 補問 6,098 處判完、Claude 抽查、2026-12-03 套用 5,978 處

**方向變更（2026-12-02，使用者指出）**：全集字串規則分不出上下文。例如「微影」在全集出現 47 次，46 次是緯穎（伺服器、6669），只有 EP333「半導體製程上的微影技術」是真的微影。原本挑出的 257 條規則也有同樣的風險（`龍眼→龍巖`、`智源→智原`、`Morata→Murata`）。所以：

- **257 條全域規則撤回，沒有寫進 glossary**：`glossary.json` 的 `word_replacements` 仍是空的，逐字稿也沒動。`word_replacements` 機制和重建時的 rebase 保留，留給以後確定「錯的那側永遠不會是正確詞」的規則
- 挖出的 `K→V` 配對改當**候選**：K 每出現一次，就把前約 90 字、後約 60 字交給 Qwen 判斷，選項是保留 K、改成 V，或 `unsure`。程式在 `src/qwen_judge.py`
- Qwen 只提議。結果先放在佇列，使用者在審核頁確認後才寫成 overlay 的逐處修正（`source: qwen:<model>`），不是全域規則

**小規模實測（答案由人工標註）**：微影 47 處 47 對；微創 20 處 19 對（錯的那處是「該改沒改」）。兩個做法實測後不採用：

- 一次問 10 處：同一批的上下文互相干擾，連 EP333 的「微影技術」都被改成緯穎
- 讓 Qwen 先寫理由：沒有比較準，而且每處慢一倍（7 秒對 3.3 秒）

**第一輪跑的指令**（2026-12-02 開始，2026-12-03 跑完）

```bash
export PYTHONUTF8=1 PYTHONPATH=. LMSTUDIO_URL=http://localhost:1235/v1
.venv/Scripts/python -m src.qwen_judge validate --pair 海大=癌大 && .venv/Scripts/python -m src.qwen_judge run --pair 海大=癌大
```

1. `validate`：抽 300 處人工修過的位置，還原成錯字後問 Qwen，看它會不會選人工改的答案 → `data/corrections/queue/qwen_validation.jsonl`。跑到 50 處時，44 處選對、4 處保留、2 處無法判斷
2. `run`：候選範圍是 auto、likely、redundant 規則，加上 `dict_review.json` 裡駁回和放行的配對，再加上 `海大=癌大`。共 573 組配對、**6,048 處**；同一位置的多個配對會合併成一題。結果寫到 `data/corrections/queue/qwen_judgments.jsonl`，每處 3–4 秒，全部約 6 小時

**2026-12-02 16:20 狀態**：驗證跑完了，300 處中 245 處選對（82%）、49 處保留、6 處無法判斷。漏掉的幾乎都是 Qwen 不認得的正確詞，例如冷門台股和「癌大」這類節目用語。`run` 跑到 **1,476 / 6,048** 時，因為系統記憶體不足被 Claude Code 中止。LM Studio 載入模型會吃掉約 20 GB 系統記憶體（顯示記憶體放不下的部分），機器只有 32 GB。檔案完整，可以直接續跑。前 1,476 處全是 `挨大→癌大`，判成保留的都判錯了，原因是 Qwen 不知道「癌大」是主持人的暱稱。所以計畫在 `run` 跑完後補問一輪：把詞義放進提示，只重問判成保留或無法判斷的。建議在自己的終端機跑 `run`，避免被 Claude Code 的記憶體回收中止；或者啟動 Claude Code 時設定 `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1`。

**2026-12-03 狀態**：使用者在自己的終端機把 `run` 跑完了，`qwen_judgments.jsonl` 共 6,048 列，0 筆損壞。結果是改 4,663、保留 1,313、無法判斷 72。保留或無法判斷的分布在 104 組，大宗是「癌大」的各種寫法（Aida、AIDA的、AIDA,、海大、挨大…）和 Qwen 不認得的專名（Mula→Miula、米紅→米鴻、艾謝→愛榭）。模型已經卸載。下一步是帶詞義提示的補問，要先重新載入模型；跑完記得 `lms unload --all`，否則 llama-server 會一直佔著約 20 GB 系統記憶體。

**2026-12-03 補問準備完成**：

- `src/qwen_judge.py` 新增 `recheck` 和 `validate --hints`。題目直接從第一輪的結果檔重建，id 和上下文都跟第一輪一樣，只多了「參考資料」。提示的來源有兩個：
  - `data/corrections/queue/qwen_hints.json`：手寫的詞義，共 85 條。詞出現在某個選項或它旁邊 4 個字內就放進去，所以「鴻【海大】漲」會帶出「鴻海」的說明。錯字那側如果也是真詞（微影、微創、莫德納），兩邊都寫
  - 那一集報告的 `tickers_and_sectors`：括號外有提到選項的名稱，例如「本集重點整理列出的標的：嘉澤 (3533)」
  - 沒有任何提示的題目不重問，因為題目跟第一輪一模一樣。補問的 1,385 處裡 1,358 處有提示；沒有的 27 處大多本來就不該改，例如「三教九流」
- **驗證（有提示）**：300 處裡選對的從 245 處升到 **299 處**。這次重問了有提示的 171 處：原本選對的 116 處全部維持，保留 48 處和無法判斷 6 處都改對了。結果在 `qwen_validation_hinted.jsonl`。**這個數字偏樂觀**：寫詞義檔時看過驗證漏掉的清單，所以只能說明「給了正確詞的說明，Qwen 會用」
- **對照題（本來就是對的字）**：15 處守住 14 處（EP333 微影技術、EP133 微創手術、鴻海大漲、鴻海大聯盟、莫德納、骨骸、壽星）。唯一被改錯的是 EP718「祝我的寶貝，東海大學…」，被改成「癌大」。補問改判的在審核頁要重點看
- 「癌大」的說明試了四種寫法。只要列出「海大」，「鴻海大漲」就會被改成癌大；完全不列錯字形式也一樣。最後的版本列出 AIDA、Aida、愛大、挨大，再加一句「只有在稱呼主持人的時候才是癌大；跟前後的字連起來本來就是別的詞就不是」。用 3 處對照加 21 處真的是癌大的測，結果 2/3、21/21
- `final_choices` 現在三層：第一輪 → 補問（覆蓋第一輪，第一輪的答案留在 `first_answer`）→ 使用者的 override。`apply` 會自動讀 `qwen_judgments_hinted.jsonl`
- `pytest` 59 passed

**中斷後怎麼續跑**：兩個指令都可以從中斷處接著跑。重跑同一行指令時，已經有答案的 id 會跳過；`error` 的那幾筆會重問。重跑前先確認：

```bash
nvidia-smi                       # GPU 是共用的，先確認沒有別人在用
lms server status                # 這台機器的 server 開在 1235 埠，不是 1234
lms ps                           # 沒有模型的話：lms load qwen/qwen3.8-27b --context-length 8192 --gpu max -y
wc -l data/corrections/queue/qwen_validation.jsonl data/corrections/queue/qwen_judgments.jsonl
```

注意：LM Studio 的 Qwen 預設會先思考，`/no_think` 沒用，要在請求裡帶 `"reasoning_effort": "none"`（`src/qwen_judge.py` 已經處理）。

**2026-12-03 Kessel**：使用者說明，最近幾集的「Castle」指的是 Kessel（NVIDIA 跟 SpaceX 的太空運算平台）。EP713–718 的 6 處（`CASL`、`Castle`）和 EP719 的 2 處 `Colon→Codename`（主持人在講 Kessel 是內部代號）都逐處看過前後文，直接寫成 overlay 修正（`source: user`），沒有用全集字串規則。`glossary.json` 2024 年起的 `initial_prompt` 加了 `Kessel`（186 token，上限 223），之後新集轉錄應該會直接寫對；`qwen_hints.json` 也加了 Kessel 的說明，以後新集如果又出現 Castle，可以用 `run --pair Castle=Kessel` 讓 Qwen 逐處判。沒有改的：EP713「不是兩點KESSEL」、EP714「KSS醫藥」（可能是主持人在拼字，沒有音檔無法確認）；EP713–719 的報告裡還把 Castle 列為「待確認」

**接下來要做的事（依序）**——重開 Claude Code 後從這裡接

0. **開工前**：`git pull`；用 `wc -l` 確認 `qwen_judgments.jsonl` 是 6,048 列（到補問準備為止的程式、測試、`data/corrections/queue/` 和文件已在 2026-12-03 推上 `main`）
1. **第一輪補跑 + 補問**：✅ 2026-12-03 使用者跑完。`qwen_judgments.jsonl` 6,098 列、`qwen_judgments_hinted.jsonl` 1,381 列，都沒有 `error`。合併後：改 6,008、保留 72、無法判斷 18；補問把 1,264 處保留和 54 處無法判斷改判成「改」
2. **抽查「改」的準確度**：✅ 2026-12-03 Claude 逐組看過 K 本身是真詞的配對（海大、骨骸、微影、瓶蓋、龍眼、竹尾、壽星、利基、星象、地寶、金財、九流、青黃、SARS 等），K 不是詞的配對（挨大、AIDA、偽創、Enthropic…）抽樣看。結論：
   - 大多數正確。錯的集中在兩種：K 和前後字合起來是別的詞（`股海大哉問`、`股海大怒神`、`東海大學`、`今彩539`、`末日地堡`、Fallout 的`撿瓶蓋`），以及**正確答案不在選項裡**：`骨骸` 很多其實是「股海」（股海茫茫、踏入股海、股海中的聖杯），Qwen 只有「股癌」可選
   - 保養品業配的「菜肌」（菜肌抗痘組、菜肌常鮮組）是產品名，要保留
   - 因此 `apply` 改成接受審核時填的任意文字（不只 Qwen 的選項），測試已補
3. **審核頁**：✅ 已發佈 https://claude.ai/artifact/PwXvsgQmWZoph2FYPh8obD （slug `b9c64651-d16b-4286-a918-8c9f88377350`，用 artifact 資料庫存選擇）。列出 138 處：84 處 Claude 標記（附建議和理由）、54 處 Qwen 保留／拿不準；另有 262 組、5,918 處「整組放行」可以整組退回。使用者沒動的項目用 Claude 的建議
   - 讀回：用 `db_list` 讀 `picks`（文件 `i<n>` 含 `choice`、`id`、`ids`）和 `rejects`（`g<n>` 含 `form`、`reject`）兩個集合，存成 `{"picks": {...}, "rejects": {...}}`，再用 scratchpad 的 `review_apply.py data.json group_ids.json <dump> --write` 寫出 `qwen_review.json`（scratchpad 被清掉的話，`review_build.py` 可以從佇列檔重建同樣的 data.json）
   - 預設選擇的試算：`apply` 會在 687 集寫 5,978 筆，40 處是同一位置的重複題目（overlap，自動略過），0 處 stale
4. **套用**：✅ 2026-12-03。使用者說「你覺得是什麼就是什麼」，所以全部照 Claude 的建議（審核頁上只有 EP127 填了自訂文字「股海大哉問」，照意思改成整詞修正）。`apply --write` 在 687 集寫入 5,978 處（40 處 overlap 略過），另外 4 處整詞修正（`source: review`：EP127 股海大哉問、EP478 股海大怒神、EP444 陳進財×2），因為錯字跨出 Qwen 題目的範圍。`rebuild --check`：14,715 筆全部套上、0 conflict；pytest 59 passed
   - 剩下的大宗是還沒進範圍的稱呼變體（審核分級 `review`）：`AIDA` 619 處／251 集、`愛大` 1,918、`艾大` 300、`矮大` 97、`A大` 79、`Ida` 138、`來大` 864。其中「愛大家」「未來大」這類是真詞，一定要逐處判。下一輪可以用 `run --pair AIDA=癌大 --pair 艾大=癌大 ...` 加進來
4b. **下一輪：主持人稱呼的變體**：✅ 2026-12-03 跑完並套用。`run --hints` 第一輪就附詞義說明（不用再補問；`recheck` 會跳過已經帶過說明的列）。`癌大` 的說明加了 Ida、A大、艾大、矮大（沒有加「來大」：「本來大家」「後來大家」很多，列出來怕像當初的海大一樣把真詞改掉）。`--dry-run` 算出 3,904 處沒判過，每處約 3.7 秒：
   ```powershell
   cd D:\Bill\BillSavart\Gooaye
   nvidia-smi
   lms load qwen/qwen3.8-27b --context-length 8192 --gpu max -y
   $env:PYTHONUTF8="1"; $env:PYTHONPATH="."; $env:LMSTUDIO_URL="http://localhost:1235/v1"
   # A 段：拉丁字母和少見寫法，約 1,180 處、75 分鐘
   .venv\Scripts\python -m src.qwen_judge run --hints --pair AIDA=癌大 --pair Aida=癌大 --pair Ida=癌大 --pair A大=癌大 --pair 艾大=癌大 --pair 矮大=癌大
   # B 段：愛大 1,913、來大 811，大多是「我愛大家」「本來大家」，約 2 小時 50 分鐘
   .venv\Scripts\python -m src.qwen_judge run --hints --pair 愛大=癌大 --pair 來大=癌大
   lms unload --all
   ```
   兩段都可以中斷後重跑同一行接著跑。跑完照這一輪的做法：Claude 抽查「改」（尤其「愛大家」「來大家」後面接的是不是真詞）→ 審核頁 → `apply --write` → `rebuild` → `rebuild --check` → pytest
   - **結果**：Qwen 對 3,904 處回答：愛大 1,913 全改、來大 811 改 446、AIDA 606 改 601、艾大 300 全改、Ida 138 改 137、矮大 97 全改、A大 36 改 31（另有上一輪剩下的 谷癌→股癌 ×2、肥累→匪類）
   - **抽查**（使用者說照 Claude 判斷，沒開審核頁）：`qwen_review.json` 多 63 筆覆寫，總數 203
     - 駁回 52 處，保留原字：主持人自己講的「本來大家」「原來大家」「看得出來大家」「講出來大家都聽得懂」「未來大家」「將來大家」「做出來大概」「出來大撒幣」「看來大獲全勝」，「我愛大家」「愛您愛大家」，`Q&A大家`、大A大V、「A大個人研究觀察記錄」（別人的部落格），「我叫Ida」，還有意思不明的幾處（接下來大家祝…、請關愛大愛…）
     - 補改 11 處 Qwen 沒改的：「請來大家祝我」「啃起來大截貨（懇請癌大解惑）」「想起來大家幫忙推廣」等 5 處→癌大；「AIDA知道…嗎」、推坑 AIDA ×3、「跟Ida多元的生活分享」→癌大；`AIDA Lovelace`→`Ada Lovelace`
     - 「愛大家一家平安」「來大家」大多是 ASR 把「癌大」後面多聽一個「家」，改成「癌大家」雖然多一個字但意思對了；早期聽眾叫「股癌大」（股來大、鼓來大大），改完是「股癌大」，正確
   - **套用**：`apply --write` 寫入 3,487 處（5,897 處上一輪已套用、121 stale），`rebuild` 改到 573 集，`rebuild --check`：18,195 筆全部套上、0 conflict；pytest 61 passed
   - **修了 `apply` 重跑的 bug**：新字包含舊字而且在段尾時（`Upstar→Upstart`），舊字還是比對得到，第二次 `apply` 會變成 `Upstartt`。現在先檢查答案是否已經在原位，是就算 `already`（`test_apply_twice_does_not_reapply_an_answer_that_extends_the_old_text`）。這輪寫入前就發現了，逐字稿裡沒有 `Upstartt`
5. **commit 和 push**：✅ 第一輪 `6125eec`、第 4b 輪 `47a4467`、CrowdStrike `cd1c336`、第 3 步工具與 Qwen 答案 `2f2018e`、第 3 步第一輪套用 `2315ced`、「回答／回檔」補問 `6d33e97`（都是 2026-12-04）
5b. **CrowdStrike**（2026-12-04，使用者提示「最近很多的錯誤是 crowdstrike」）：逐處看過上下文後改了 16 集 41 處（`source: user`）：CrossTrade（EP472 停機事件那集 13 處）、CrossStrike、CloudStrike、Cross Strike、Cross-Strike、CrossRide、CrossTrial、Crawl Strike、Cross track，以及 EP659 軟體股清單裡的 Crossfire。沒改：EP537 全大寫的 `CROWDSTRIKE`（那段整串都是大寫代號）、EP399 `Cross-Tracking`、EP405 `Crowd Work`、EP605 `Crovo`（意思不明）。2024 年以後的轉錄提示詞加了 CrowdStrike、Cloudflare（熱詞本來就有）。`rebuild --check`：18,235 筆、0 conflict
6. 使用者不想人工校對，所以跳過第 4 步、先做第 3 步（2026-12-04，✅ 第一輪和「回答／回檔」補問都已套用，見第 3 步）→ 第 5 步 → 第 6 步；第 4 步等有空再補

**之後可以擴大的範圍**：審核分級裡 `review` 的候選（例如 `AIDA/愛大→癌大`、`CPU→CPO`、`回答→輝達`、`Code→Call`），出現在 3 集以上的有 298 組，常見詞出現次數很多（例如「回答」1,081 處），全部跑大約要幾十個小時。要跑的話用 `--pair K=V` 逐組加入，或者在 `load_pairs` 加一個門檻

**舊流程（全域規則，已撤回，留作參考）**

- `python -m src.mine_rules` → `data/corrections/queue/dict_candidates.jsonl`：3,380 條候選，每條附統計、樣本和不通過的理由。曾挑出 257 條，其中 auto 129、likely 128
- 人工駁回 42 條，寫在 `data/corrections/queue/dict_review.json`。舊審核頁：<https://claude.ai/artifact/STm6abveKD4iQNoLVJa8Vz>
- 曾試算套用（沒有寫檔）：682 集、5,412 段，0 conflict

**和原計畫不同的地方（實測後的調整）**

1. **比例 ≥ 0.95 會失準**：Stage 4 只改了報告點名的地方，`PIMIC→PMIC`、`偽創→緯創` 這種根本不是詞的錯，比例也只有 0.3–0.6。所以只差這一條的規則列為 `likely`，不是直接丟掉
2. **前後文擴展會湊出跨詞的二字組**（`是假→是gay` 會改壞「是假設」），所以加了三道檢查：
   - 至少在 2 集修過
   - 只改一個字的規則，結果必須是已知詞
   - 逐處檢查全集，有一處會切開常用詞就不收
3. 「已知正確詞」來自 glossary 和報告的 `tickers_and_sectors`：要去掉括號內容，而且至少 2 份報告用過。`review_terms` 和括號裡常寫著 ASR 的錯字，不能當正確詞
4. **重建時，修正紀錄會先套用 glossary 規則再比對**（`corrections.rebase_edit`）：新規則改到某筆歷史修正的一部分時（`春田Morata`、`米`+`洪生意`），會整段套規則後重新對齊，而且人工改好的文字必須原封不動。沒有這一步會有 63 筆 conflict、3 段錯誤
5. 沒過的候選（`status: review`）**不寫進 `context_watch_terms`**，因為那個欄位會被寫進每一集的 JSON 和 `.md`。它們留在 `dict_candidates.jsonl`，給第 5 步的 Qwen 當輸入
6. `prune` 只刪「拿掉之後重建結果完全一樣」的修正。刪掉之後，那些修正就靠 glossary 規則維持，所以建議等規則穩定再 `--write`

**原始規劃（留作參考）**

歷史校對大多只修了 Stage 4 報告點名的那幾集，**其他集數裡還有一模一樣的錯**。從 `source` 為 `git:*` 的修正挖出規則，套用到全集。

**常見的錯誤組合**（從 git 紀錄粗略統計，數字是出現次數）：

- 英文專有名詞（最多）：`AIDA/Aida/Ida→癌大`(95/36/14)、`COWAS→CoWoS`(30)、`Marvel→Marvell`(27)、`PIMIC→PMIC`(26)、`Parentier/Pantheon/Pentier→Palantir`(18/16/14)、`Paliton→Peloton`(17)、`Estella→Astera`(17)、`Kager→CAGR`(13)、`Grak→Grok`(13)、`SARS→SaaS`(20)、`Frez→Threads`(20)
- 台股公司名同音：`文貌→穩懋`(17)、`奇蹟→啟碁`(19)、`微影→緯穎`(12)、`回答→輝達`(20)、`偽→緯`(17)
- 看上下文才能判斷（**不能做成全集規則**）：`CPU→CPO`(56)、`紅→鴻`(23)、`Code→Call`(20)、`Trading→Trailing`(14)、`Flat→Threat`(14)、`回答→輝達`

做法：

1. 把每筆修正向左右擴展 0–2 字，組成候選規則 `K→V`，中文要求 `len(K)≥2`，英文以整個單字為單位
2. 對每條規則統計：
   - `n_fixed`：歷史上被修過幾次、幾集
   - `ratio`：在有修過這個錯的集數裡，被修掉的次數 ÷（被修掉 + 還留著的 K）
   - `n_new`：套用到其他集數時會改到幾處
3. **自動套用的條件**（四個都要成立）：
   - `n_fixed ≥ 2`
   - `ratio ≥ 0.95`
   - K 不是常用詞：用 `wordfreq` 的 zipf < 3；英文另外查 `/usr/share/dict/words`
   - K 不是 V 的子字串（例如 `Marvel→Marvell`，重複套用會變成 `Marvelll`）
   
   其他的規則放進 `glossary.json` 的 `context_watch_terms`，留給 Qwen 判斷
4. **英文規則一定要檢查單字邊界**。`exact_replacements` 是單純的 `str.replace`，例如 `Ida→癌大` 會把 `Florida` 改成 `Flor癌大`。建議在 glossary 新增一個欄位（例如 `word_replacements`），在 `normalize_segment_text()` 裡用 `(?<![A-Za-z0-9])K(?![A-Za-z0-9])` 這種正規表示式比對
5. 輸出候選清單給使用者看，附上每條規則會改到的地方的前後文範例。使用者確認後寫進 glossary → `rebuild` → 再寫一個 `prune` 指令，把狀態變成 `already` 的多餘修正清掉

### 第 3 步：外部詞庫加拼音比對（CPU，產出待審清單，先不自動套用）

**實作（2026-12-04）**：`src/lexicon.py`，只產出待判清單，修正一樣走 Qwen → Claude 抽查 → `apply`

- **詞庫**：`python -I -X utf8 src/lexicon.py fetch` 再 `build`（只用標準函式庫，所以能在隔離模式解析下載檔），產生 `data/lexicon/companies.json`（進版控；原始下載在 `data/lexicon/raw/`，已 gitignore）
  - 台股：證交所 `t187ap03_L` 1,098 家 + 櫃買 `mopsfin_t187ap03_O` 900 家；簡稱的 `-KY`、`*`、`-創` 會去掉（貿聯-KY → 貿聯）
  - 美股：SEC 的 `company_tickers.json` 要求在 User-Agent 放聯絡信箱（403），不放個人資料，所以改用 Nasdaq Trader 的 `nasdaqlisted.txt`／`otherlisted.txt`：5,894 家，大小寫也是對的（CrowdStrike）。ETF、權證、特別股不收，ETF 代號另外記著用來排除
- **比對**：`python -m src.lexicon match`（約 4 分半）→ `data/corrections/queue/lexicon.jsonl`
  - 中文：2–4 字的視窗，不看聲調的拼音和台股簡稱或已知詞相同，並合併台灣口音的 zh/z、ch/c、sh/s、eng/en、ing/in
  - 英文：1–3 個字的片語，拼字加粗略的子音鍵和「這集報告提到的」美股名稱相近（`spelling_score ≥ 0.72`）
  - 排除：切到常用詞中間的位置（為什|麼→威盛、你們|公司→孟恭，用 jieba 斷詞判斷）、只差 臺/台 的寫法、本身包含正確名稱的片語（Agentic AI、CoWoS-S）、股票或 ETF 代號本身（MRVL、ARKW）
  - 證據是**這集的報告有沒有提到那家公司**；沒有任何報告佐證的組合直接丟掉。分層：`likely`（至少 2 集有佐證、大多出現在有佐證的集數、錯字本身罕見 zipf < 3）、`review`（錯字是一般詞 zipf < 4，或以前人工修過）、`common`（日常用語，只留參考不送 Qwen）
- **送 Qwen**：`qwen_judge run --hints --lexicon likely` 判全部出現位置；`--lexicon review` 只判報告有提到那家公司的集數，而且至少 2 集（`--min-support`）。題目會附上公司說明（「台股上市公司 6669 緯穎科技服務股份有限公司」）和這集報告列的標的
- **第一次比對結果（2026-12-04）**：1,198 組。likely 172 組、1,452 處；review 952 組，其中有報告佐證、而且至少 2 集的 182 組、2,520 處；common 74 組不送。likely 抽看品質不錯：臺子期→台指期、儲值股→處置股、市值型、茂聯→貿聯、文茂／穩茂→穩懋、Invidia→NVIDIA、Amthropic→Anthropic、PowerAuto Network→Palo Alto Networks、Plantier→Palantir、Cowas→CoWoS
- **抽查時要特別看的誤報**：SOIC→ASIC（SoIC 是台積電真的技術）、CoPoS→CoWoS（CoPoS 也是真的）、EP120 的 Navidia（主持人在講自己怎麼念）、成份股→成分股（只是寫法不同）、Agentive→Agentic；review 的 回答→輝達（634 處）和 未來→蔚來（98 處）大多是一般詞
- `qwen_hints.json` 補了 37 條說明（`_詞庫` 那段），沒有公司資料可附的正確詞都寫了，錯字本身也是常用詞的兩邊都寫。附上說明的題目：likely 1,351/1,452、review 2,378/2,520
- **第一輪結果（2026-12-04）**：使用者跑完兩段共 3,972 題（0 error）：改 3,172、保留 797、unsure 3。Claude 把錯字本身也是常用詞的組合逐筆看過，其他隨機抽 90 筆（只 2 筆有問題），`qwen_review.json` 加了 84 筆（共 287）：
  - 駁回、保留原字（62 筆）：在半年／在半導體→載板 ×5、好幾家／這幾家→技嘉、自家晶片→嘉晶、KURA Sushi、綠藤生機、雞生蛋蛋生雞、大腸哥（聽眾暱稱）、checklist、mRNA 疫苗、AWS 的 NeuronLink、Seth Klarman、SoIC ×4、CoPoS ×3、EP120 主持人講自己念 Navidia、EP614 聽眾更正 Maia 念法、「多軍猛攻」「再開始猛攻」、「每股一次買一百股」、回答→輝達 裡真的是「回答」的 12 處、成份股（只是寫法）
  - 改成選項以外的字（18 筆）：「回答」其實是「回檔」（股價回檔）的 10 處、緊縮星星→景碩欣興、權振臺紙旗→權證台指期、跟美德一樣→美德醫一樣、Agenti AI→Agentic AI ×3（只改成 Agentic 會把 AI 弄丟）、嘉義古埃→嘉義股癌、SK海力是→SK海力士
  - 「蟹夢工」4 處：同段的「夢工→孟恭」先套會變成「蟹孟恭」，所以那 4 個「夢工」設成保留，讓「蟹夢工→謝孟恭」生效
  - 「頂太風／點太風」7 處是鼎泰豐，Qwen 只能改【】裡的「太風」，另外用 `source: review` 整詞改
  - 套用：`apply --write` 寫入 3,085 處（另 23 處和同段答案重疊，結果相同，例如 生計／生計股），`rebuild --check`：21,318 筆全部套上、0 conflict；pytest 68 passed
- **補問「回答／回檔／輝達」（2026-12-04）**：第一輪只問「回答 or 輝達」，被保留的「回答」裡還有「回檔」。新增 `run --round NAME`：只重問 `--pair` 的組合（包含先前已經答過的位置），答案寫到 `qwen_judgments_round_NAME.jsonl`，套用時蓋過同 id 的舊答案（多輪依檔名排序，所以名稱用日期開頭），`qwen_review.json` 仍然最後決定。`qwen_hints.json` 補了「回檔」的說明
  - 指令：`run --hints --round 20261204-huidang --pair 回答=回檔 --pair 回答=輝達`，976 題（0 error），約 1 小時
  - Qwen 答：保留 933、回檔 15、輝達 27、1 題選了合併題的怪選項（EP296「回答回答」，等於保留）。Claude 看過全部 42 處「改」，保留的 933 處篩出沒有「回答一下／回答你／先回答…」這類搭配的 168 處和附近有股市用詞的 56 處逐筆看過，全部真的是「回答」
  - `qwen_review.json` 新增 21 筆、改 2 筆（共 308）：答錯的 17 處設成保留（15 處輝達，例如「上面回答過了」「不太喜歡回答小型的標的」「AI 回答的東西」；2 處回檔）；上一輪的 9 筆保留仍然有效（7 處輝達、2 處回檔）；改成「回檔」的 6 處：EP588「從上次的回檔之後把指數部位賣出」（前一集 EP587 一直在講週三下殺的回檔，上一輪存疑先保留的就是這處）、EP648「等他稍微有回檔再跟大家聊」（原本設成保留，改掉）、EP596「股價劇烈震盪…蠻多東西大家回檔」、EP623「梭哈一支標的…各種回檔」、EP571 同一句後兩處「我一直覺得要回檔…到現在都不會回檔」
  - 照 Qwen 的：回檔 11 處、輝達 2 處（EP364「發哥輝達合作」、EP717「對黃仁勳、輝達…調查」）
  - 套用：`apply --write` 寫入 18 處，`rebuild --check`：21,336 筆全部套上、0 conflict；pytest 69 passed
  - 存疑保留原字：EP497「你看，回答這個就是 overbooking」、EP718「把仁勳請回 回答 右手又舉起關稅大棒」、EP329「視為一包回答」，三個選項都不通，留給第 5 步

原始規劃：

1. 詞庫來源（都是公開資料，使用前先確認網址還有效）：
   - 證交所上市公司：TWSE OpenAPI `t187ap03_L`，或 `isin.twse.com.tw` 的 `C_public.jsp?strMode=2`
   - 上櫃公司：TPEx OpenAPI，或同一個 ISIN 頁面的 `strMode=4`
   - 美股公司：SEC 的 `company_tickers.json`（要設 User-Agent，用通用名稱，**不要放個人信箱**）
   - 下載的檔案視為不可信資料：放在獨立資料夾，用 `python -I` 解析
2. 用 `pypinyin`（不看聲調）找出「拼音跟詞庫吻合但字不同」的片段，例如 `文貌 wen mao ≈ 穩懋`、`微影 wei ying ≈ 緯穎`、`回答 hui da ≈ 輝達`。英文用發音或編輯距離比對，可以抓到 `Pentier→Palantir`
3. **最重要的參考**：每集報告的 `tickers_and_sectors` 已經列出這集談了哪些公司。詞庫裡有、而且這集報告也提到的公司，可信度大幅提高
4. 用常用詞頻率過濾誤報，例如 `同意 tong yi` 不應該被當成 `統一`
5. 輸出到 `data/corrections/queue/lexicon.jsonl`，交給第 5 步的 Qwen 或第 6 步的人工審核

### 第 4 步：建立評估基準（CPU 加網路，需要使用者人工校對）

- 從各個年份挑約 10 段，每段 5 分鐘，涵蓋 2020/2022/2024/2026、業配、QA、台語多的段落
- 只下載這幾集的音檔（`data/episodes_manifest.json` 有 `audio_url`），放在 `data/audio/` 底下（已在 `.gitignore`，**音檔不進版控**）
- 輸出對應時間範圍目前的逐字稿當草稿，讓使用者邊聽邊改成標準答案
- 寫評估腳本，計算兩個數字：字錯率，以及公司名、術語的錯誤率（對分析來說後者比較重要）
- **之後每一步都用這兩個數字確認是在進步，不是在改壞**

### 第 5 步：Qwen 受限修正（需要 GPU，先確認 GPU 空閒）

#### 第 5A 步：高 ROI 已知錯字對補齊（`src/qwen_judge.py`）— ✅ 2026-12-04 完成

在建構開放式 `qwen_correct.py` 之前，先沿用既有 `qwen_judge.py`（新增 `--pairs-file PATH`，支援 `K=V` 與可選 `\tEP1,EP2` 集數限定）批次處理高價值的已知錯字對，並把 `qwen_hints.json` 擴充到 346 條雙邊說明：

- **三批範圍與 Qwen 結果（共 6,649 題，0 error）**：
  - **5A-1**（`--lexicon review --min-support 1`，單集有報告佐證的台美股公司與術語）：1,202 題 → 改 1,024、保留 178
  - **5A-2a**（`step5a_finance_pairs.txt`，125 組財經／公司／半導體／交易高頻錯字對，如 `Marvel→Marvell`、`CPU→CPO`、`付委託→複委託`、`頭片→投片`、`全職→權值`、`Cloud→Claude`、`正惡／正額→正二`、`打抗→達康`、`未納量→胃納量` 等）：4,363 題 → 改 2,390、保留 1,969、unsure 4
  - **5A-2b**（`step5a_podcast_pairs.txt`，21 組節目／業配／主持人與寵物／Threads 錯字對，如 `秋口→Choco`、`古來→股癌`、`骨牌→股癌`、`Sally→Saily`、`棉豆腐→眠豆腐`、`遊戲網卡→遊戲王卡`、`福利聯→芙莉蓮`、`Fres/Fresh→Threads` 等）：1,084 題 → 改 1,069、保留 15
- **審核與覆寫**：全數檢查 5A-1／5A-2a／5A-2b 的變更項目、4 筆 `unsure` 與 31 處同段重疊，在 `qwen_review.json` 新增 **288 筆覆寫**（總數 308 → 596，含保留原文 231 筆、自訂修正 57 筆）：
  - 重大誤判攔截：主持人的外號梗「福利熊」（32 處保留，另 2 處改「芙莉蓮」）、華邦電 3D 記憶體「Cube」（11 處保留，非 Q布）、真實的「CPU」（28 處）、「Cloud / DGX Cloud / Neo Cloud / OpenClaw」（23 處保留，1 處 Cash `Cow`）、真實的「廣大／建設／泰國／全職／全聯／鬱金香／康有／長谷川昭雄／救國愛愛團／外加動能／C-Cradle(CXL)」等
  - 自訂補救（避免刪掉詞尾或改到第三個詞）：`Grog4/Grag4→Grok 4`（7 處）、`Gentic AI→Agentic AI`（2 處）、`GENETIC CPU→Agentic CPU`、`roaster→Roadster`（4 處）、`SPEX→SPAC`（3 處）、`SASI→SASE`、`Robotexy→Robotaxi`、`RAC→RAG`（2 處）、`編輯→邊緣`（6 處邊緣運算）、`事心→事興`（4 處家和萬事興）、`合幣→合璧`、`打抗→.com`、`古來古來古來→股癌股癌股癌`、`的利基店→的力積電` 等
  - 同段重疊解耦（11 處）：保留較短候選（如 `臺子`、`臺紙`、`直立`、`利基`）與 `Marvel CPU`，讓較長詞（`臺子啟→台指期`、`直立率→殖利率`、`利基店→力積電`）或拆分詞（`Marvell CPO`）無衝突生效
- **套用與驗證**：`qwen_judge apply --write` 寫入 4,257 處（0 overlap、新項目 0 stale）；`rebuild` 更新 672 集 JSON 與 `.md`；`rebuild --check` 回報 `json=0 md=0`、總計 **25,575 筆**（涵蓋全部 719 集，淨增 4,239 筆 overlay 紀錄）、**0 conflict**；`pytest` **70 passed**。

#### 第 5B 步：受限自由修正（`src/qwen_correct.py`）— ✅ 2026-12-06 完成並套用

**實作（2026-12-04～12-06）**：`src/qwen_correct.py`、`data/corrections/queue/step5b_extra_spots.jsonl`、`tests/test_qwen_correct.py`（9 項單元測試，全套 `pytest` 79 passed）：

- **候選切塊（`build_chunks`）**：
  - 掃描 `data/reports/EP*_report.json` 尚存於現行逐字稿的 `review_terms`（精準排除聽眾 ID／暱稱類備註，保留 QA 內容中的真實財經／專有名詞錯字），依報告時間戳 ±120 秒精準定位（避免命中同集其他已被修過的常見詞），若屬罕見詞且全集 ≤12 處則自動展開同集全部出現位置；並納入 `step5b_extra_spots.jsonl`（EP497/EP718/EP329 存疑「回答」）。
  - 每個命中段前後各擴 1 段為「可修改段落」，相近（≤6 段且 ≤45 秒）合併為單一 chunk（上限 20 段），另附前 6 段／後 4 段「僅供上下文，勿改」段落、集數日期、`tickers_and_sectors`、`context_watch_terms`、`qwen_hints.json` 說明與報告備註。
  - `run --dry-run` 實測：**2,465 個 chunk**（679 集、8,669 可修改段落、prompt 長度 525–2,147 字、中位數 820 字）。
- **嚴格驗證（`validate_edit`）**：
  - 拒絕：非可修改段落、空／無變化、純臺/台異體字、純標點空白、超過長度上限或核心長度變化過大、找不到原文或切斷英文／數字詞邊界、刪除或替換髒話（幹／他媽／靠北／三小等）、刪改語助詞／填充詞、核心讀音不相似（中文字母聲母＋韻母逐音節相似度 ≥ 0.55、英文拼字＋子音鍵、中文口語數字展開如 `200億↔210`、`55↔550`、跨語系拼音／縮寫首字母 ≥ 0.50）、同段重疊。
  - 通過與被拒項目（含 `reject_reason` 與 `similarity`）一併寫入 `data/corrections/queue/qwen_correct.jsonl`（可續跑）。
- **兩次驗證（`--confirm` / `--passes 2`）**：`--confirm` 先以 `temperature=0` 跑 Pass 1，有提出 ≥1 筆通過驗證的修改時才以 `temperature=0.3` 跑 Pass 2 標記 `agreed: true/false`，省去空白段重複推論約 35–40% 時間，並以 `edit_core_key()` 正規化兩次比對（避免 `文件→穩健` 與 `文件的→穩健的` 被誤判為不一致）。
- **全量執行與審核套用（2026-12-06）**：
  - **執行結果**：`qwen_correct.jsonl` 完成 **2,451 chunks**（14 筆 JSON 截斷 error），接受 **1,344 筆**（`agreed=1,114`、`disagreed=230`；high 1,092 / medium 246 / low 6），自動拒絕 **819 筆**（`not_similar_sound` 772、`punct_only` 11、`length_ratio` 9、`not_editable_segment` 9 等）。
  - **全量人工＋查證覆核**：逐筆讀完全部 1,344 筆接受修改，於 `data/corrections/queue/qwen_correct_review.json` 寫入 **132 筆覆寫**（**75 筆駁回**＋**57 筆修正**）：
    - 重大誤改攔截：EP353 `辛耘→星雲`（辛耘 3583 為真實 CoWoS 設備股；並同步抓出 3 處 Qwen 幻覺代號 `6183`）、EP699 `宙斯→週四`（實為奧德賽宙斯法則）、EP599 `打羊蹄山戰鬼→玩羊蹄山之魂`（台灣官方譯名本為《羊蹄山戰鬼》）、EP312 `N3B→N3E`（蘋果實為 N3B）、EP2 `買回來→賣出來`（極性反轉 ×2）、EP30 `鹿→肉`（好市多大玩偶鹿）、EP88 `富士康→富世康`（實為台灣富士康廣告吸金案）、EP426 `八點傳感→八點觸感`、EP302 `秋→強`、EP326 `奇蒙子→氣悶子`、EP507 `黑菇→黑狗`、EP699 `做八大→做八代`、EP416/419 `AP5`、以及含 `...`／`XX` 佔位符等。
    - 查證後精準正名覆寫：節目經典梗 `汁男`（6 處，原被改為吃瓜／直男／宅男／紙男）、`黑屌T`（EP98 ×3，Cyberpunk 2077 聯名周邊）、`喬致庸`（EP384/408/433/442 ×4）、`林智勝`（EP590 ×3）、`肖楠資本／肖楠`（EP584/586/703 ×4）、`佳銥國際`（EP626 ×2）、`時晴`（EP710）、`杯狗遊戲`（EP681）、`樹仔下`（EP668 宜蘭農場）、`宙斯`（EP696）、`捏軟陣線`（EP696）、`國際四和弦`（EP103/399 ×2）、`K砲`（EP260 ×2）、`騎馬與`（EP92 騎馬與砍殺）、`Marc Andreessen`（EP571）、`Fluidstack`（EP618）、`Perplexity Computer`（EP646）、`Anduril的Red Hat`（EP521）、`VIAV、TER`（EP673）、`8、90奈米`（EP445）、`優式資本`（EP559）、`堵麥`（EP560）、`選股`（EP581）、`孟恭你老公`（EP588）、`債蛙亡魂`（EP535）、`甘之如飴`（EP211）、`荷葉`（EP356 修正簡體字）、`雞雞`（EP444）等。
  - **套用與驗證**：`qwen_correct apply --write` 寫入 **1,267 處**（`already: 2`、0 stale、0 overlap）；`rebuild` 更新 **537 集** JSON 與 `.md`；`rebuild --check` 回報 `json=0 md=0`、全 720 集累計 **27,122 筆** overlay 紀錄、**0 conflict**。

原始規劃（留作參考）：

**不能讓 Qwen 整段重寫**：它會把口語順成書面語、刪掉「他媽」「幹」、自己修文法，而且你分不出哪裡被改過。

- **輸入**：每次約 30 段，加上前後文、集數日期、第 3 步的候選詞、glossary 的 `context_watch_terms`、這集報告的 `tickers_and_sectors`
- **輸出**：只輸出修改清單 JSON（ollama 的 `format` 參數可以指定 JSON schema）：`[{"start":..., "from":..., "to":..., "confidence":..., "type":...}]`
- **程式驗證每一筆，不通過就拒絕**：
  - `from` 必須真的出現在那一段
  - `from` 和 `to` 的拼音（英文看發音）要夠像，辨識錯誤一定是聽起來像的
  - 不准改髒話和語助詞（他媽、幹、啦、嘛、欸）
  - 長度變化要有上限
- **同一段跑兩次**（不同溫度或不同模型），結果一致又通過驗證，才用 `source="llm:<model>"` 寫入修正紀錄；其他的進審核清單
- **硬體注意**：
  - 3080 的顯示記憶體是 10GB（或 12GB），27B q4_0 大約 15–16GB，ollama 會把一部分放到 CPU 跑，每秒只有幾個字。**在 3080 上只拿它判斷第 2、3 步篩出來的候選片段，不要跑全集**
  - 要跑全集，可以換一個塞得進顯示記憶體的 8B 或 14B Q4 模型，或者等 3090（24GB）空出來
  - 每次給模型的上下文保持短（2–4k tokens），避免快取吃掉顯示記憶體
- 先在第 4 步的評估基準上比較加 Qwen 前後的數字，確認有改善再擴大

### 第 6 步：Dual-ASR 交叉比對與全庫掃描 — ✅ 管線實作完成＋重災區已音檔修復（2026-12-06）

- **`src/dual_asr.py`（Breeze-ASR-25 vs Whisper large-v3）**：
  - 使用 MediaTek Research 針對台灣中文＋中英夾雜特化的 `Breeze-ASR-25`（CTranslate2 FP16，已快取於本機 HuggingFace cache），單集串流下載→批次推論（RTX 3080 實測 `20.0x RT`、約 2.5 分/集）→立刻刪除暫存 MP3，磁碟零累積。
  - 採用 Breeze 區段 1:1 時間對齊＋雙側 4 字錨點保護演算法，並自動跳過已經過人工 overlay 校對的詞彙；`EP720` 實測將差異從 124 處濃縮為 24 個高訊號區塊，並成功抓出 7 處連 269 筆人工精修都無法察覺的漏詞／誤聽（含漏字 `data center`、`你出場不了` 與 `我家隊友→我現在對他`、`當然→癌大`）。
  - 內建 `arbitrate`（雙模型並列交由本機 Qwen 仲裁，僅在有 Breeze 聲學背書時放寬同音門檻以支援漏句還原與幻覺清除）與 `apply`（支援 `dual_asr_review.json` 覆寫）。
  - 單集可先以 `--ep EP719` 或 `--range 600 720` 分批執行，支援斷點續跑（已完成之 `data/corrections/queue/breeze_asr/EP*.json` 已列於 `.gitignore`）。
- **`src/qwen_correct.py --mode low-conf | full`（Tier 4 全庫受限掃描）**：
  - `--mode low-conf`：鎖定全庫 Whisper `min_word_prob < 0.05`（自動濾除單字虛詞）或 `avg_logprob < -0.45` 之高風險區段（23,109 chunks / 88,300 段），並將低信心詞直接作為備註提示給 Qwen。
  - `--mode full`：以 16 段為單位滑動掃描全庫 100% 非空段落（67,876 chunks / 1,080,329 段），搭配 `--ep-range`、`--newest-first`、`--confirm` 與 `SWEEP_SYSTEM_PROMPT`。
- **原本機審核頁規劃（保留參考）**：若有需要人工逐句聽審，可再加本機審核頁（`audio_url#t=開始,結束`），**公開網站維持純文字、不嵌入音檔**的既有原則。

### 長期選項

累積足夠多確認過的修正後，可以拿股癌的聲音微調 Whisper（LoRA）。這是單一講者、567 小時的同領域資料，對 EP719 之後的新集數效果會很明顯。

---

## 6. 優先順序與取捨

- **一定要先做第 1 步**，在那之前任何重建或重轉都會洗掉現有校對
- 之後的順序：第 2 步 → 第 4 步 → 第 3 步 → 第 5 步 → 第 6 步
- 不追求 100% 正確：這份資料主要拿來做投資分析，**公司名、代號、術語對了最重要**；台語和語助詞錯了影響很小
