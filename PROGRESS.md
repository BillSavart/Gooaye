# 《Gooaye 股癌》RTX 3090 轉錄與知識庫建置進度紀錄

> **最後更新**：2026-11-28 13:03 (+08:00)  
> **目前狀態**：**已安全暫停**（RTX 3090 VRAM 與 `/dev/shm` 皆已完全釋放，隨時可無縫續跑）

---

## 1. 總體進度總覽

| 階段 | 目前進度 | 涵蓋範圍 | 備註 |
| :--- | :--- | :--- | :--- |
| **環境與管線升級** | **100% 完成** | 全模組 + 14 項單元測試 | `uv` Python 3.12 `.venv`、`faster-whisper 1.2.1` + `ctranslate2 4.9.1` |
| **Stage 1–3 音檔下載與轉錄** | **234 / 717 集（32.6%）**<br>`158.52 / 566.84 小時` | 已完成：`EP1`～`EP233`（連續無缺）＋ `EP717`<br>待處理：`EP234`～`EP716`（483 集，`408.31` 小時） | 本輪 0 次失敗；`EP234`～`EP237` MP3 已預下載完成 |
| **Stage 4 財經分析報告** | **2 / 717 集** | `EP1`、`EP717` | 預計轉錄完成後用 Gemini API 或 Codex CLI 批次補齊 |
| **Stage 5 全文搜尋靜態網站** | **已同步更新至 234 集** | 2020 全年、2021 全年、2022 Q1、EP717 | 純文字版（不放音檔、不引流，報告時間戳改跳轉至同頁逐字稿段落）；索引：`ft_2020.js`～`ft_2026.js` |

---

## 2. 本輪執行實測數據（Run #1：2026-11-28 01:39 ～ 13:02）

- **執行時間**：約 **11 小時 23 分**（完成 `EP6`～`EP233` 共 228 集，加上先前基準測試的 `EP1`～`EP5`、`EP717` 合計 234 集）
- **轉錄參數**：`large-v3` FP16、`beam_size=5`、`patience=1.0`、`best_of=5`、Silero VAD、`word_timestamps=True`、`OpenCC('s2tw')`、年份分層 `initial_prompt`、關閉 `hotwords`、保留所有 MP3
- **實測穩定速率**：**13.7x**（雙 Worker 並行，GPU 使用率 99%–100%，VRAM 8.6–9.7 GB，溫度 69°C，功耗 ~295–300W）
- **剩餘預估時間（483 集 / 408.31 小時）**：以 13.7x 換算約 **29 小時 50 分**
- **執行日誌**：[data/logs/batch_3090_20261128_013931.log](data/logs/batch_3090_20261128_013931.log)（0 筆失敗）

---

## 3. 品質稽核與待處理事項

- **品質告警（僅 1 / 234 集）**：
  - `EP28_2020-04-20_面對中國數據真假如何解讀`（`27:17`）：偵測到連續重複幻覺段落（連續 7 段相同）。
  - **修復指令**（約 1.5 分鐘，利用本地已留存 MP3）：
    ```bash
    .venv/bin/python -m src.pipeline --ep EP28 --backend faster-whisper --no-condition-on-prev --force --offline-manifest
    ```
- **其餘 233 集**：時間軸覆蓋率、字數密度、長空白間隔與重複率稽核全數通過。
- **Mac 基準備份**：保留於 `data/logs/mac_baseline/`（未修改）。

---

## 4. 硬碟與硬體狀態（暫停檢查點）

- **RTX 3090**：已完全釋放（`476 MiB / 24576 MiB`，無任何計算進程，功耗 46.7W）
- **`/dev/shm`**：已清空（無殘留 `gooaye_*.wav`）
- **硬碟占用**：
  - `.venv/`：`2.5 GB`
  - `~/.cache/huggingface`（`large-v3` 模型）：`2.9 GB`
  - `data/audio/`（238 集 MP3）：`16 GB`
  - `data/transcripts/`（234 集 `.json` + `.md`）：`119 MB`
  - `site/`（靜態網站＋234 集全文索引）：`25 MB`
  - **磁碟剩餘可用空間**：**150 GB**

---

## 5. 下次恢復與後續執行指令

### 5.1 繼續轉錄剩餘 483 集（`EP234`～`EP716`，自動續傳）
```bash
./scripts/run_3090.sh
```
*(會自動跳過已完成的 234 集，並直接沿用本地已預下載的 `EP234`～`EP237` MP3 接續轉錄。)*

### 5.2 修復 `EP28` 重複幻覺並稽核全集
```bash
.venv/bin/python -m src.pipeline --ep EP28 --backend faster-whisper --no-condition-on-prev --force --offline-manifest
.venv/bin/python -m src.pipeline --audit
```

### 5.3 Stage 4 批次產出財經分析報告
```bash
# 使用 Gemini API
export GEMINI_API_KEY="your-key"
.venv/bin/python -m src.analyze --all --provider gemini --workers 8

# 或使用本機 Codex CLI
.venv/bin/python -m src.analyze --all --provider codex --workers 4
```

### 5.4 重新編譯與預覽全集全文搜尋網站
```bash
.venv/bin/python -m src.build_web --serve --port 8080
```
