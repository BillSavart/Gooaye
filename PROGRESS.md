# 《Gooaye 股癌》RTX 3090 轉錄與知識庫建置進度紀錄

> **最後更新**：2026-11-30 17:27 (+08:00)  
> **目前狀態**：**全系列 718 / 718 集轉錄完成；Stage 4 財經分析完成 501 / 718 集（69.8%）**（GitHub Pages 已部署上線，RTX 3090 與 `/dev/shm` 完全釋放）

---

## 1. 總體進度總覽

| 階段 | 目前進度 | 涵蓋範圍 | 備註 |
| :--- | :--- | :--- | :--- |
| **環境與管線升級** | **100% 完成** | 全模組 + 14 項單元測試 | `uv` Python 3.12 `.venv`、`faster-whisper 1.2.1` + `ctranslate2 4.9.1`；含單次 `>=30s` 空白稽核、`--repair-warnings`、`--no-hallucination-skip`、多區間 `[mm:ss]` 時間戳正規化與跳轉按鈕支援 |
| **Stage 1–3 音檔下載與轉錄** | **718 / 718 集（100.0%）**<br>`567.69 / 567.69 小時` | `EP1`（2020-02-27）～ `EP718`（2026-11-28）全數連續無缺 | 全程 0 失敗；總計 **1,076,713 段**、**13,931,911 字** |
| **Stage 4 財經分析報告** | **501 / 718 集（69.8%）** | 已完成：`EP1`～`EP500`（連續無缺）＋ `EP717`<br>剩餘：`EP501`～`EP716` ＋ `EP718`（217 集） | 全部 501 份報告驗證有效、0 筆壞檔、0 筆表格錯位、0 筆非配額錯誤；含 429 自動停損機制，可隨時從 `EP501` 續跑 |
| **Stage 5 全文搜尋靜態網站 & GitHub Pages** | **已部署至 GitHub Pages** | 2020–2026 全 7 年（718 集逐字稿＋501 份報告） | 純文字版（驗證 0 筆 `<audio>` / `soundon.fm` / `.mp3` 殘留）；由 `.github/workflows/deploy-pages.yml` 於推送 `main` 時自動編譯發佈至 `https://billsavart.github.io/Gooaye/` |

---

## 2. 執行紀錄與最終統計

### 批次執行摘要
- **Run #1（2026-11-28 01:39 ～ 13:02）**：`EP1`～`EP233` + `EP717`（234 集，速率 13.7x，0 失敗）。
- **Run #2（2026-11-28 15:37 ～ 2026-11-29 22:21）**：`EP234`～`EP716`（483 集，約 30 小時 44 分，穩定速率 **13.3x**，0 失敗），日誌：[batch_3090_20261128_153729.log](data/logs/batch_3090_20261128_153729.log)。
- **最新集補轉（2026-11-29 22:23 ～ 22:27）**：`EP718 | 🦝`（51:09，耗時 258.1s，1,746 段，覆蓋率 99.9%，0 警告）。
- **異常集數集中修復（2026-11-29 22:32 ～ 23:34）**：以 `--repair-warnings`（`condition_on_previous_text=False` + `hallucination_silence_threshold=None`）雙 worker 重跑全部 20 集異常/漏段集數（耗時約 62 分鐘，速率 **15.8x**，0 失敗），日誌：[repair_warnings_20261129.log](data/logs/repair_warnings_20261129.log)。

### 全系列 718 集品質指標
- **總音訊時長**：**567.69 小時**
- **總語音分段 / 總字數**：**1,076,713 段** / **13,931,911 字**
- **時間軸覆蓋率**：中位數 **99.94%**（第 5 百分位 **99.88%**、最低 **99.23%**，零截斷）
- **語速密度（字/分）**：中位數 **409.7**（274.3 ~ 461.3）
- **低信心段落比例**：中位數 **10.3%**（第 95 百分位 **31.7%**）
- **最大段間間隔**：中位數 **3.06 秒**
- **品質修復成果**：
  - 全部 3 集重複幻覺（`EP28`、`EP626`、`EP664`）已 100% 清除。
  - 全部 16 集確認為語音漏段的 `>=30s` 集數（含 `EP681` 原漏掉的 419.6 秒／7 分鐘，救回 2,795 字、最大間隔降至 2.5 秒；以及 `EP572`、`EP392`、`EP515`、`EP631`、`EP384`、`EP531` 等）已 100% 修復歸零警告。
  - 唯一留存的稽核提示 `EP248_2022-05-28`（`01:19–02:13`，55.1 秒空白）：已以無濾鏡／不限語言實測確認 `no_speech_prob=0.83–0.86`，該段為節目開頭業配後的純音樂無人聲區段，非漏段。

---

## 3. 硬碟與硬體狀態

- **RTX 3090**：已完全釋放（`330 MiB / 24576 MiB`，無任何計算進程，溫度 48°C，功耗 36.7W）
- **`/dev/shm`**：已清空（0 筆殘留暫存檔）
- **硬碟占用**：
  - `.venv/`：`2.5 GB`
  - `~/.cache/huggingface`（`large-v3` 模型）：`2.9 GB`
  - `data/audio/`（718 集完整 MP3，已設 `.gitignore` 絕不入庫）：`39 GB`
  - `data/transcripts/`（718 集 `.json` + `.md`）：`440 MB`
  - `site/`（純文字靜態網站＋718 集分年全文索引）：`89 MB`
  - **磁碟剩餘可用空間**：**34 GB**

---

## 4. 後續步驟參考指令

### 4.1 推送最新 718 集成果至 GitHub（不含音檔）
```bash
git status
git add -A
git commit -m "Complete full-series transcription (EP1-EP718) and rebuild 718-episode site"
git push origin main
```

### 4.2 Stage 4 批次產出剩餘 716 集財經分析報告
```bash
# 方案 A：Gemini API（速度最快）
export GEMINI_API_KEY="your-key"
.venv/bin/python -m src.analyze --all --provider gemini --workers 8

# 方案 B：本機 Codex CLI
.venv/bin/python -m src.analyze --all --provider codex --workers 4
```

### 4.3 未來有新集數上架時（例如 EP719+）一鍵增量更新
```bash
./scripts/run_3090.sh
.venv/bin/python -m src.pipeline --audit --offline-manifest
.venv/bin/python -m src.build_web
```
