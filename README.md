# 《Gooaye 股癌》全集逐字稿與財經知識庫

自動抓取《Gooaye 股癌》SoundOn 官方 RSS 全系列集數（`EP1`～最新集），利用本機 GPU（Ubuntu RTX 3090 `faster-whisper` CUDA 或 macOS Apple Silicon `mlx-whisper`）轉錄為高精準度繁體中文逐字稿、本機保留原始 MP3 音檔（不納入版控），透過 Gemini / Codex / OpenAI 產出結構化財經分析報告，並編譯為支援**全集全文搜尋**與**報告時間軸跳轉逐字稿段落**的純文字靜態知識庫網站（不嵌入任何外部音檔串流）。

## 快速開始（Ubuntu + RTX 3090）

### 1. 使用 `uv` 建立 Python 3.12 虛擬環境
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-cuda.txt
```

### 2. 執行測試
```bash
.venv/bin/pytest -v
```

### 3. 轉錄指令範例（預設保留所有 MP3 音檔於 `data/audio/`）
```bash
# 單集測試／重跑
.venv/bin/python -m src.pipeline --ep EP717 --force --backend faster-whisper

# 區間測試（雙 Worker + 背景預下載）
./scripts/run_3090.sh --range 2 5 --workers 2

# 全集重跑 EP1 ~ 最新集（可隨時 Ctrl+C，重跑自動續傳）
./scripts/run_3090.sh --force

# 稽核全集完成度、音檔留存與品質警告
.venv/bin/python -m src.pipeline --audit
```

### 4. Stage 4 財經分析報告（Gemini / Codex / OpenAI）
```bash
# 使用 Gemini API
export GEMINI_API_KEY="your-key"
.venv/bin/python -m src.analyze --all --provider gemini --workers 8

# 或使用本機 Codex CLI
.venv/bin/python -m src.analyze --all --provider codex --workers 4
```

### 5. 編譯並預覽全集全文搜尋靜態網站
```bash
.venv/bin/python -m src.build_web --serve --port 8080
```

### 6. 部署至 GitHub Pages
`site/` 是建置產物（已列入 `.gitignore`），不需提交。推送到 `main` 時若 `data/transcripts/`、`data/reports/`、`data/episodes_manifest.json` 或 `src/` 有變動，`.github/workflows/deploy-pages.yml` 會自動以 `requirements-web.txt` 的輕量依賴重新編譯網站並發佈；也可在 GitHub Actions 頁面手動執行（workflow_dispatch）。

首次設定：Repo → Settings → Pages → Build and deployment → Source 選擇 **GitHub Actions**。

網站網址：<https://billsavart.github.io/Gooaye/>
