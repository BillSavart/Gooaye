#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/logs
LOG_FILE="data/logs/plan_a_$(date +%Y%m%d_%H%M%S).log"

echo "開始執行方案 A 批次轉錄（結束自動刪除 MP3）"
echo "Log 檔案: $LOG_FILE"
echo "可隨時按 Ctrl+C 中斷，下次重跑會自動續傳跳過已完成集數。"

exec caffeinate -dims .venv/bin/python -u -m src.pipeline --all --delete-audio "$@" 2>&1 | tee -a "$LOG_FILE"
