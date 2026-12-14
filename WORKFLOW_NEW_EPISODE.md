# 新集數標準作業流程（EP723+ 一條龍 SOP）

> **適用對象**：任何新對話的 AI 助手或本機操作者。  
> **一句話喚起**：以後只要新集數上架，直接說「**照 `WORKFLOW_NEW_EPISODE.md` 處理最新一集**」即可 100% 沿用本套零妥協精度流程。

---

## 1. 本機環境與模型配置

- **工作目錄**：`D:\Bill\BillSavart\Gooaye`（`main` 分支，Windows PowerShell 5.1，Python 3.12 `.venv\Scripts\python.exe`）
- **硬體**：NVIDIA GeForce RTX 3080（10 GB VRAM）、32 GB RAM、`WD_BLACK SN750 SE 1TB` NVMe SSD（C/D 槽皆為 SSD）
- **ASR 雙模型**（皆已本機快取，離線 `$env:HF_HUB_OFFLINE="1"` 執行）：
  - **Model A**：`faster-whisper` `large-v3`（CUDA float16，`beam=5`，`--no-condition-on-prev --no-hallucination-skip`）
  - **Model B**：`MediaTek-Research/Breeze-ASR-25`（CUDA float16，`batch-size 16`，台灣口音與中英夾雜特化）
- **本機精修 LLM**：LM Studio（Bionic 1.2.5-3+，`llama.cpp` CUDA12 2.86.1+），模型 `qwen4-35b-a3b`（`unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS`，33.82 GB，位於 `D:\Bill\LMModels\unsloth\Qwen4-35B-A3B-GGUF\`，透過 NVMe mmap + MTP 推論）
  - **全力模式**（約 10–11 tok/s，單集三輪約 25–30 分鐘）：
    ```powershell
    lms server start --port 1235
    lms load qwen4-35b-a3b --gpu max -c 6144 --parallel 2 --speculative-draft-mtp -y
    ```
  - **輕量背景多工模式**（不干擾日常工作，單工 `--workers 1`）：
    ```powershell
    lms server start --port 1235
    lms load qwen4-35b-a3b --gpu 0.12 -c 4096 --parallel 1 --speculative-draft-mtp -y
    Get-Process | Where-Object { $_.ProcessName -match 'llama|llmster' } | ForEach-Object {
        $_.PriorityClass = 'Idle'; $_.ProcessorAffinity = 0x3FF
    }
    ```
  - **跑完務必釋放記憶體／VRAM**：
    ```powershell
    lms unload --all
    ```

---

## 2. 嚴格鐵則（不可違反）

1. **絕對不要直接修改 `data/transcripts/*.json` 或 `.md`**：所有逐字稿修正一律透過 `src.corrections.record_change()` 寫入 `data/corrections/EPxxx.jsonl`，再由 `python -m src.corrections rebuild --ep EPxxx` 重建。
2. **轉錄前 GPU 必須空閒**：跑 Whisper / Breeze 前若 LM Studio 載著模型，必須先 `lms unload --all`（確認 `nvidia-smi` 顯存空閒）。
3. **本機音檔處理完即刪**：確認精修與報告皆完成後刪除 `data/audio/EPxxx_*.mp3`，確保 `data/audio/` 永遠為 **0 檔**，且靜態網站 `site/` 必須為 **0 音檔外洩**（不可含 `<audio`、`soundon.fm`、`.mp3`）。
4. **不要把 queue 暫存檔納入 git**：`data/corrections/queue/` 屬本機中介檔（已於 `.gitignore` 排除）；commit 時僅加入 manifest、該集 `corrections/EPxxx.jsonl`、`transcripts/EPxxx_*`、`reports/EPxxx_*` 與程式碼變動。
5. **台灣正體中文規範**：逐字稿與報告一律使用台灣慣用正體中文（用「台」不用「臺」，不可含簡體字與換行符），保留原音髒話與自然口語，無法 100% 確定的疑難詞放入報告的 `review_terms`。
6. **PowerShell 5.1 注意事項**：不可用 `&&` 或 `||`，改用 `;` 並檢查 `$LASTEXITCODE`；設定 `$env:PYTHONUTF8="1"`；多行或含複雜引號的 Python 邏輯一律寫小腳本執行，避免 `-c` 跳脫錯誤。

---

## 3. 單集完整執行步驟（以 `EP723` 為例）

### 步驟 1：檢查 GPU、更新 RSS 清單並下載音檔
```powershell
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
$env:PYTHONUTF8="1"
.venv\Scripts\python.exe -m src.pipeline --manifest-only
```
查看 `data/episodes_manifest.json` 第一筆取得最新集數的 `slug`（如 `EP723_2026-12-16`）與 `audio_url`，下載至 `data/audio/<slug>.mp3`：
```powershell
$env:PYTHONUTF8="1"
.venv\Scripts\python.exe -c "import json, requests; from pathlib import Path; ep=json.loads(Path('data/episodes_manifest.json').read_text(encoding='utf-8'))[0]; out=Path('data/audio')/(ep['slug']+'.mp3'); out.parent.mkdir(parents=True, exist_ok=True); r=requests.get(ep['audio_url'], timeout=120); r.raise_for_status(); out.write_bytes(r.content); print('Downloaded:', out, out.stat().st_size)"
```

### 步驟 2：Whisper `large-v3` ＋ Breeze-ASR-25 雙模型離線轉錄（約 11–13 分鐘）
```powershell
$env:PYTHONUTF8="1"; $env:HF_HUB_OFFLINE="1"
.venv\Scripts\python.exe -m src.pipeline --offline-manifest --ep EP723 --no-condition-on-prev --no-hallucination-skip
if ($LASTEXITCODE -eq 0) {
    .venv\Scripts\python.exe -m src.dual_asr transcribe --ep EP723 --batch-size 16 --audio-dir data/audio --keep-audio
}
```

### 步驟 3：本機 `qwen4-35b-a3b` 三輪反覆精修（0 雲端 token，約 25–30 分鐘）
`src.episode_polish` 會自動完成：
- **Round 1**：Dual-ASR 差異塊雙共識仲裁（`--confirm`）
- **Round 2**：全集 ~2,200 段滑動視窗掃描（附對齊之 Breeze-ASR-25 聽寫）
- **Round 3**：合併 Round 1 + Round 2 候選並執行嚴格二審（`keep / fix / reject`），產出精簡檢閱表 `data/corrections/queue/episode_polish/EP723/EP723_r3_report.txt`

```powershell
lms server start --port 1235
lms load qwen4-35b-a3b --gpu max -c 6144 --parallel 2 --speculative-draft-mtp -y

$env:PYTHONUTF8="1"; $env:LMSTUDIO_URL="http://localhost:1235/v1"
.venv\Scripts\python.exe -m src.episode_polish --ep EP723 --workers 2

lms unload --all
```

### 步驟 4：人工／AI 助手終校與實體核實（高性價比 1 輪）
1. 完整檢視 `data/corrections/queue/episode_polish/EP723/EP723_r3_report.txt`（約 180–250 行），攔截少數誤判（如 `費半`誤作`廢辦`、跨段重複貼上、聽眾暱稱誤刪、`台`變`臺`），將修正寫入 `overrides.json`（格式：`{"編號": null}` 代表拒修，`{"編號": "精確字串"}` 代表覆寫）。
2. 套用至覆蓋檔並重建逐字稿：
   ```powershell
   $env:PYTHONUTF8="1"
   .venv\Scripts\python.exe -m src.episode_polish --ep EP723 --apply --write --overrides overrides.json
   .venv\Scripts\python.exe -m src.corrections rebuild --ep EP723
   ```
3. 通讀重建後的 `data/transcripts/<slug>.md` 一遍（此步驟同時服務下方的 Stage 4 報告），對新出現的 2026 品牌／業配／人物／AI 產品／公司事件進行網搜核實，補上最後漏網之魚（透過 `record_change` 寫入 `data/corrections/EP723.jsonl`）後再次執行 `python -m src.corrections rebuild --ep EP723`，確認 `conflicts: 0`。

### 步驟 5：產出 Stage 4 投資分析報告
- 參照 `data/reports/EP722_2026-12-12_report.json` 的精準欄位結構（`one_liner`、`tags`、`sections`、`macro_views`、`tickers_and_sectors`、`qa_items`、`review_terms`），寫入 `data/reports/<slug>_report.json`。
- 務必使用 `src.analyze.render_report_markdown` 渲染 Markdown 以確保表格管線跳脫與 `[MM:SS]` 時間戳格式 100% 一致：
  ```powershell
  $env:PYTHONUTF8="1"
  .venv\Scripts\python.exe -c "import json; from pathlib import Path; from src.analyze import render_report_markdown; t=json.loads(Path('data/transcripts/EP723_YYYY-MM-DD.json').read_text(encoding='utf-8')); a=json.loads(Path('data/reports/EP723_YYYY-MM-DD_report.json').read_text(encoding='utf-8')); Path('data/reports/EP723_YYYY-MM-DD_report.md').write_text(render_report_markdown(t, a), encoding='utf-8')"
  ```

### 步驟 6：刪除本機音檔與 4 項強制驗證
```powershell
Remove-Item -LiteralPath 'D:\Bill\BillSavart\Gooaye\data\audio\EP723_YYYY-MM-DD.mp3' -Force
Get-ChildItem -LiteralPath 'D:\Bill\BillSavart\Gooaye\data\audio' -File  # 必須為 0 檔

$env:PYTHONUTF8="1"
.venv\Scripts\python.exe -m src.corrections rebuild --check               # 必須 json=0 md=0 conflicts: 0
.venv\Scripts\python.exe -m pytest -q                                    # 必須全部 passed
.venv\Scripts\python.exe -m src.build_web
Select-String -Path 'site\*.html','site\episodes\*.html','site\*.json','site\*.js' -Pattern '<audio|soundon\.fm|\.mp3' -ErrorAction SilentlyContinue  # 必須 0 筆
.venv\Scripts\python.exe -m src.pipeline --audit --offline-manifest      # 僅容許既有 EP248 靜音警告
```

### 步驟 7：Commit 與 Push
```powershell
git add data/episodes_manifest.json data/corrections/EP723.jsonl data/transcripts/EP723_* data/reports/EP723_*
git commit -m "Add EP723 transcript, 3-round Qwen4+Breeze polish, and Stage 4 report"
git push origin main
```
