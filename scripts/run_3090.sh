#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/logs
LOG_FILE="data/logs/batch_3090_$(date +%Y%m%d_%H%M%S).log"

# Auto-export pip-installed NVIDIA cuBLAS/cuDNN shared library paths
NVIDIA_LIBS=""
for dir in .venv/lib/python*/site-packages/nvidia/*/lib; do
  if [ -d "$dir" ]; then
    NVIDIA_LIBS="${NVIDIA_LIBS:+$NVIDIA_LIBS:}$(cd "$dir" && pwd)"
  fi
done
if [ -n "$NVIDIA_LIBS" ]; then
  export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

echo "開始執行 RTX 3090 高精度批次轉錄（保留全部本地 MP3 音檔）"
echo "Log 檔案: $LOG_FILE"
echo "可隨時按 Ctrl+C 安全中斷，下次重跑會自動續傳跳過已完成集數。"

# Default to --all unless caller passes another target mode (--range / --ep / --latest / --oldest / --audit)
HAS_MODE=0
for arg in "$@"; do
  case "$arg" in
    --all|--range|--ep|--latest|--oldest|--list|--manifest-only|--audit|--repair-warnings)
      HAS_MODE=1
      break
      ;;
  esac
done

DEFAULT_MODE=()
if [ "$HAS_MODE" -eq 0 ]; then
  DEFAULT_MODE=(--all)
fi

.venv/bin/python -u -m src.pipeline \
  "${DEFAULT_MODE[@]}" \
  --backend faster-whisper \
  --workers 2 \
  "$@" 2>&1 | tee -a "$LOG_FILE"
