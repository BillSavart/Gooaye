"""CLI entrypoint for fetching and transcribing Gooaye podcast episodes."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from src.config import (
    AUDIO_DIR,
    DEFAULT_MODEL,
    LOGS_DIR,
    MANIFEST_PATH,
    RSS_FEED_URL,
    TRANSCRIPTS_DIR,
)
from src.fetch_rss import (
    Episode,
    download_episode_audio,
    download_rss_transcript,
    fetch_episodes,
    filter_episodes_by_keyword,
    filter_episodes_by_range,
    parse_duration_seconds,
    save_episodes_manifest,
)
from src.transcribe import transcribe_episode, verify_transcript_outputs


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m src.pipeline",
        description="《Gooaye 股癌》Podcast RSS 下載與 MLX Whisper 繁中轉錄工具",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--list",
        type=int,
        metavar="N",
        help="列出最新 N 集資訊而不下載或轉錄",
    )
    mode.add_argument(
        "--latest",
        type=int,
        metavar="N",
        help="下載並轉錄最新 N 集",
    )
    mode.add_argument(
        "--oldest",
        type=int,
        metavar="N",
        help="從 EP1 起下載並轉錄最舊 N 集",
    )
    mode.add_argument(
        "--range",
        type=float,
        nargs=2,
        metavar=("START_EP", "END_EP"),
        help="下載並轉錄指定集數區間（例如 --range 1 50）",
    )
    mode.add_argument(
        "--all",
        action="store_true",
        help="依序處理全系列所有集數（預設從最舊 EP1 開始往最新推進）",
    )
    mode.add_argument(
        "--ep",
        type=str,
        metavar="KEYWORD",
        help="依集數編號或標題關鍵字（例如 EP1 或 EP510）搜尋並下載轉錄",
    )
    mode.add_argument(
        "--manifest-only",
        action="store_true",
        help="只更新本地集數清單 data/episodes_manifest.json 而不下載轉錄",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"MLX Whisper 模型名稱或路徑（預設：{DEFAULT_MODEL}）",
    )
    parser.add_argument(
        "--no-condition-on-prev",
        action="store_true",
        help="關閉 condition_on_previous_text（排查片頭音樂重複跳針幻覺時使用）",
    )
    parser.add_argument(
        "--no-word-timestamps",
        action="store_true",
        help="關閉字詞級對齊與靜音幻覺跳過（可略為加速，但時間軸與防幻覺保護較弱）",
    )
    parser.add_argument(
        "--delete-audio",
        action="store_true",
        help="方案 A 模式：轉錄輸出驗證成功後自動刪除本地 MP3 音檔以節省硬碟空間",
    )
    parser.add_argument(
        "--newest-first",
        action="store_true",
        help="搭配 --all 時改為由最新一集往舊集處理",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="批次模式遇到單集錯誤時立即中止（預設為記錄錯誤並繼續下一集）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="強制重新下載/轉錄，即使檔案已存在",
    )
    parser.add_argument(
        "--all-matches",
        action="store_true",
        help="搭配 --ep 時轉錄所有符合的集數（預設只處理最新 1 集符合者）",
    )
    parser.add_argument(
        "--feed-url",
        type=str,
        default=RSS_FEED_URL,
        help="自訂 RSS Feed URL",
    )
    return parser


def print_episode_list(episodes: list[Episode]) -> None:
    """Print formatted episode metadata table to stdout."""
    for idx, ep in enumerate(episodes, start=1):
        has_rss_transcript = "Yes" if ep.transcript_url else "No"
        print(f"[{idx}] {ep.published} | {ep.duration} | {ep.title}")
        print(f"    slug: {ep.slug}")
        print(f"    podcast:transcript: {has_rss_transcript}")
        print(f"    audio: {ep.audio_url}")


def _cleanup_episode_audio(slug: str, audio_dir: Path = AUDIO_DIR) -> list[Path]:
    """Delete downloaded audio files matching episode slug after transcript verification."""
    removed: list[Path] = []
    if not audio_dir.exists():
        return removed
    for ext in (".mp3", ".m4a", ".wav", ".aac", ".ogg"):
        candidate = audio_dir / f"{slug}{ext}"
        if candidate.exists():
            candidate.unlink()
            removed.append(candidate)
    return removed


def _record_failure(episode: Episode, error: Exception, log_dir: Path = LOGS_DIR) -> Path:
    """Append a failed episode entry to JSONL log for later retry."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "batch_failures.jsonl"
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "slug": episode.slug,
        "title": episode.title,
        "published": episode.published,
        "audio_url": episode.audio_url,
        "error": repr(error),
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return log_path


def _format_eta(seconds: float) -> str:
    """Format estimated remaining seconds cleanly."""
    if seconds <= 0:
        return "0m"
    total_mins = int(seconds // 60)
    hours, mins = divmod(total_mins, 60)
    if hours:
        return f"{hours}h {mins:02d}m"
    return f"{mins}m"


def process_episodes(
    episodes: list[Episode],
    model: str,
    condition_on_previous_text: bool,
    word_timestamps: bool,
    force: bool,
    delete_audio: bool = False,
    fail_fast: bool = False,
) -> int:
    """Download audio (or RSS transcript) and transcribe each episode."""
    total = len(episodes)
    processed_audio_secs = 0.0
    processed_wall_secs = 0.0
    failures = 0

    for idx, ep in enumerate(episodes, start=1):
        print(f"\n=== ({idx}/{total}) {ep.title} ({ep.published} | {ep.duration}) ===")
        try:
            if ep.transcript_url:
                rss_t_path = download_rss_transcript(ep, output_dir=TRANSCRIPTS_DIR)
                print(f"[RSS Transcript] 偵測到官方逐字稿並已下載：{rss_t_path}")

            md_target = TRANSCRIPTS_DIR / f"{ep.slug}.md"
            json_target = TRANSCRIPTS_DIR / f"{ep.slug}.json"
            if verify_transcript_outputs(md_target, json_target) and not force:
                print(f"[Skip] 逐字稿已存在：{md_target}（如需重跑請加 --force）")
                if delete_audio:
                    for removed in _cleanup_episode_audio(ep.slug):
                        print(f"[Cleanup] 已移除音檔：{removed}")
                continue

            ep_started = time.perf_counter()
            audio_path, audio_skipped = download_episode_audio(
                ep,
                output_dir=AUDIO_DIR,
                force=force,
            )
            audio_status = "已存在且大小相符，跳過下載" if audio_skipped else "下載完成"
            print(f"[Audio] {audio_status}：{audio_path}")

            print(
                f"[Transcribe] 開始轉錄（model={model}, "
                f"condition_on_previous_text={condition_on_previous_text}）..."
            )
            md_path, json_path, t_skipped = transcribe_episode(
                audio_path=audio_path,
                episode=ep,
                output_dir=TRANSCRIPTS_DIR,
                model=model,
                condition_on_previous_text=condition_on_previous_text,
                word_timestamps=word_timestamps,
                force=force,
            )
            if t_skipped:
                print(f"[Skip] 逐字稿已存在：{md_path}")
            else:
                print(f"[Done] Markdown: {md_path}")
                print(f"[Done] JSON:     {json_path}")

            if delete_audio and verify_transcript_outputs(md_path, json_path):
                size_mb = audio_path.stat().st_size / (1024 * 1024) if audio_path.exists() else 0.0
                removed = _cleanup_episode_audio(ep.slug)
                if removed:
                    free_gb = shutil.disk_usage(TRANSCRIPTS_DIR).free / (1024**3)
                    print(
                        f"[Cleanup] 方案 A 已刪除音檔（釋放 {size_mb:.1f} MiB，"
                        f"剩餘空間 {free_gb:.1f} GiB）"
                    )

            ep_wall = time.perf_counter() - ep_started
            ep_dur = float(parse_duration_seconds(ep.duration))
            if ep_dur > 0 and not t_skipped:
                processed_audio_secs += ep_dur
                processed_wall_secs += ep_wall
                remaining_audio_secs = sum(
                    parse_duration_seconds(rem.duration) for rem in episodes[idx:]
                )
                ratio = processed_wall_secs / processed_audio_secs
                eta = _format_eta(remaining_audio_secs * ratio)
                print(f"[Progress] 本集耗時 {ep_wall:.1f}s | 剩餘 {total - idx} 集預估 ETA: {eta}")

        except Exception as exc:
            failures += 1
            log_path = _record_failure(ep, exc)
            print(f"[Error] 處理 {ep.slug} 失敗：{exc}（已記錄於 {log_path}）", file=sys.stderr)
            if fail_fast:
                raise

    if failures:
        print(f"\n[Summary] 完成，但有 {failures} 集失敗，請檢查 {LOGS_DIR / 'batch_failures.jsonl'}。")
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run CLI pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)

    all_episodes = fetch_episodes(feed_url=args.feed_url)
    if not all_episodes:
        print("RSS Feed 中沒有找到任何集數。", file=sys.stderr)
        return 1
    save_episodes_manifest(all_episodes, path=MANIFEST_PATH)

    if args.manifest_only:
        print(f"[Manifest] 已更新 {len(all_episodes)} 集清單至 {MANIFEST_PATH}")
        return 0

    if args.list is not None:
        if args.list <= 0:
            parser.error("--list 必須為正整數")
        print_episode_list(all_episodes[: args.list])
        return 0

    if args.latest is not None:
        if args.latest <= 0:
            parser.error("--latest 必須為正整數")
        targets = all_episodes[: args.latest]
    elif args.oldest is not None:
        if args.oldest <= 0:
            parser.error("--oldest 必須為正整數")
        targets = list(reversed(all_episodes))[: args.oldest]
    elif args.range is not None:
        targets = filter_episodes_by_range(all_episodes, args.range[0], args.range[1], ascending=True)
        if not targets:
            print(
                f"找不到 EP{args.range[0]:g} 到 EP{args.range[1]:g} 區間內的集數。",
                file=sys.stderr,
            )
            return 1
    elif args.all:
        targets = all_episodes if args.newest_first else list(reversed(all_episodes))
    elif args.ep is not None:
        matches = filter_episodes_by_keyword(all_episodes, args.ep)
        if not matches:
            print(f"找不到標題符合關鍵字 '{args.ep}' 的集數。", file=sys.stderr)
            return 1
        targets = matches if args.all_matches else matches[:1]
    else:
        return 0

    return process_episodes(
        episodes=targets,
        model=args.model,
        condition_on_previous_text=not args.no_condition_on_prev,
        word_timestamps=not args.no_word_timestamps,
        force=args.force,
        delete_audio=args.delete_audio,
        fail_fast=args.fail_fast,
    )


if __name__ == "__main__":
    raise SystemExit(main())
