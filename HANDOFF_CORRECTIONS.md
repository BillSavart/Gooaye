# 交接文件：逐字稿全面修正計畫（Transcript Corrections）

> **建立日期**：2026-12-02  
> **交接原因**：從 Ubuntu（RTX 3090，GPU 目前被別的 Qwen 工作佔用）換到 Windows（RTX 3080 + 32GB RAM，已裝 Qwen 27B q4_0）繼續做。  
> **給接手的 Claude / 開發者**：先讀完「1. 現況」與「2. 規則」再動手。程式碼的實際狀態以 `src/corrections.py` 為準。

---

## 0. 一句話目標

把 718 集逐字稿（1,390 萬字）裡的辨識錯誤系統性地修掉。原則是：**原始辨識結果（`raw_text`）永遠不動，每一筆修正都記成可以重播、可以撤銷的紀錄**。修正由便宜到貴分層進行：全集字典 → 外部詞庫加拼音比對 → Qwen 受限修正 → 回頭聽音檔 → 人工審核。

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
- 不需要 WSL，也不用另裝 ollama：Qwen 用已裝好的 **LM Studio**（模型 `qwen/qwen3.8-27b`，17.7 GB）。用 `lms server start` 開啟 OpenAI 相容 API（`http://localhost:1234/v1`），第 5 步的「只輸出 JSON」用 `response_format: {"type": "json_schema", ...}`，對應 ollama 的 `format`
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
  # 第 2、3 步再加：pypinyin wordfreq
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

### 第 2 步：從歷史校對挖出全集字典（CPU，CP 值最高）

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

### 第 6 步：回到音檔，加上人工審核介面

- **第二個辨識模型交叉比對**（需要 GPU）：用另一個中文強的模型重轉全集，兩個模型結果不同的地方，就是最可能出錯的地方。這比 `min_word_prob` 可靠得多：抽樣看到「告訴你沒有一個是絕對對或錯的」完全正確，`min_word_prob` 卻是 0.0。要用哪個模型，先在第 4 步的評估基準上比
- 純同音字（捅羊 vs 統洋）聽音檔也分不出來，只能靠上下文；亂碼、漏字、台語和英文名，回去聽很有用
- **本機審核頁面**：
  - 待審項目依重要性排序：公司名 > 術語 > 一般字詞
  - 每一筆顯示前後文和候選詞
  - 播放那幾秒的音檔，可以直接用 `audio_url#t=開始,結束`
  - 用鍵盤接受、拒絕或改寫
  - 每個決定用 `record_change(source="human")` 寫入修正紀錄，同時回饋到第 2 步的字典
- 第一批工作清單可以直接用報告裡那 3,591 筆 `review_terms`
- 這個頁面只在本機使用，**公開網站維持純文字、不嵌入音檔**的既有原則

### 長期選項

累積足夠多確認過的修正後，可以拿股癌的聲音微調 Whisper（LoRA）。這是單一講者、567 小時的同領域資料，對 EP719 之後的新集數效果會很明顯。

---

## 6. 優先順序與取捨

- **一定要先做第 1 步**，在那之前任何重建或重轉都會洗掉現有校對
- 之後的順序：第 2 步 → 第 4 步 → 第 3 步 → 第 5 步 → 第 6 步
- 不追求 100% 正確：這份資料主要拿來做投資分析，**公司名、代號、術語對了最重要**；台語和語助詞錯了影響很小
