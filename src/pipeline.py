"""CLI entrypoint for fetching and transcribing Gooaye podcast episodes."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import shutil
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import requests

from src.config import (
    AUDIO_DIR,
    AUDIO_PREPROCESS_FILTERS,
    DEFAULT_AUDIO_PREPROCESS_FILTER,
    FASTER_WHISPER_DEFAULT_BEAM_SIZE,
    LOGS_DIR,
    MANIFEST_PATH,
    RSS_FEED_URL,
    TRANSCRIBE_BACKENDS,
    TRANSCRIPTS_DIR,
)
from src.fetch_rss import (
    Episode,
    download_episode_audio,
    download_rss_transcript,
    fetch_episodes,
    filter_episodes_by_keyword,
    filter_episodes_by_range,
    load_episodes_manifest,
    parse_duration_seconds,
    save_episodes_manifest,
)
from src.transcribe import (
    assess_transcript_quality,
    cleanup_stale_shm_wavs,
    detect_backend,
    resolve_default_model,
    transcribe_episode,
    verify_transcript_outputs,
)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m src.pipeline",
        description="《Gooaye 股癌》Podcast RSS 下載與雙後端 Whisper 繁中轉錄工具",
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
        help="依集數編號或標題關鍵字（例如 EP1 或 EP717）搜尋並下載轉錄",
    )
    mode.add_argument(
        "--manifest-only",
        action="store_true",
        help="只更新本地集數清單 data/episodes_manifest.json 而不下載轉錄",
    )
    mode.add_argument(
        "--audit",
        action="store_true",
        help="稽核所有集數的轉錄完成度、音檔留存與品質警告",
    )
    mode.add_argument(
        "--repair-warnings",
        action="store_true",
        help="自動重新轉錄所有 --audit 品質警告集數（關閉前文依賴與靜音跳段並強制覆寫）",
    )

    parser.add_argument(
        "--backend",
        choices=list(TRANSCRIBE_BACKENDS),
        default="auto",
        help="轉錄後端（auto / faster-whisper / mlx，預設 auto）",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Whisper 模型名稱或路徑（預設依後端自動選擇 large-v3 / whisper-large-v3-mlx）",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=FASTER_WHISPER_DEFAULT_BEAM_SIZE,
        help=f"faster-whisper beam search 寬度（預設 {FASTER_WHISPER_DEFAULT_BEAM_SIZE}）",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="關閉 Silero VAD 語音偵測（除錯用）",
    )
    parser.add_argument(
        "--no-audio-preprocess",
        action="store_true",
        help="關閉轉錄前 ffmpeg 16kHz mono WAV (/dev/shm) 預處理",
    )
    parser.add_argument(
        "--audio-filter",
        choices=list(AUDIO_PREPROCESS_FILTERS),
        default=DEFAULT_AUDIO_PREPROCESS_FILTER,
        help=f"預處理音訊濾鏡（none / highpass / loudnorm，預設 {DEFAULT_AUDIO_PREPROCESS_FILTER}）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="faster-whisper 推論裝置（cuda / cpu，預設 cuda）",
    )
    parser.add_argument(
        "--compute-type",
        type=str,
        default="float16",
        help="faster-whisper 計算精度（預設 float16）",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="並行轉錄 Worker 數量（RTX 3090 建議 2 或 3，預設 1）",
    )
    parser.add_argument(
        "--prefetch",
        type=int,
        default=2,
        help="背景預先下載緩衝集數（避免 GPU 等待網路，預設 2）",
    )
    parser.add_argument(
        "--no-condition-on-prev",
        action="store_true",
        help="關閉 condition_on_previous_text（排查片頭音樂重複跳針幻覺時使用）",
    )
    parser.add_argument(
        "--no-word-timestamps",
        action="store_true",
        help="關閉字詞級對齊、詞級低信心標註與靜音幻覺跳過",
    )
    parser.add_argument(
        "--no-hallucination-skip",
        action="store_true",
        help="關閉 hallucination_silence_threshold（保留字詞時間戳記但避免誤判跳過 30 秒視窗）",
    )
    parser.add_argument(
        "--delete-audio",
        action="store_true",
        help="選配：轉錄品質驗證通過後自動刪除本地音檔（預設保留音檔）",
    )
    parser.add_argument(
        "--newest-first",
        action="store_true",
        help="搭配 --all 時改為由最新一集往舊集處理",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="批次模式遇到單集錯誤時立即中止（預設記錄錯誤並繼續）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="強制重新轉錄（音檔若已存在且完整仍會重用，除非手動刪除）",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="強制重新下載音檔，即使本地已存在完整檔案",
    )
    parser.add_argument(
        "--all-matches",
        action="store_true",
        help="搭配 --ep 時轉錄所有符合的集數（預設只處理最新 1 集符合者）",
    )
    parser.add_argument(
        "--offline-manifest",
        action="store_true",
        help="直接讀取本地 data/episodes_manifest.json 而不重新抓取 RSS",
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


def _record_failure(episode: Episode, error: Exception | str, log_dir: Path = LOGS_DIR) -> Path:
    """Append a failed episode entry to JSONL log for later retry."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "batch_failures.jsonl"
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "slug": episode.slug,
        "title": episode.title,
        "published": episode.published,
        "audio_url": episode.audio_url,
        "error": error if isinstance(error, str) else repr(error),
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


def audit_episodes(
    episodes: list[Episode],
    transcripts_dir: Path = TRANSCRIPTS_DIR,
    audio_dir: Path = AUDIO_DIR,
) -> int:
    """Audit manifest episodes against transcripts and local audio files."""
    missing: list[Episode] = []
    warned: list[tuple[Episode, list[str]]] = []
    completed = 0
    audio_present = 0

    for ep in episodes:
        if any((audio_dir / f"{ep.slug}{ext}").exists() for ext in (".mp3", ".m4a", ".wav")):
            audio_present += 1
        md_p = transcripts_dir / f"{ep.slug}.md"
        js_p = transcripts_dir / f"{ep.slug}.json"
        if not verify_transcript_outputs(md_p, js_p):
            missing.append(ep)
            continue
        completed += 1
        q = assess_transcript_quality(js_p, parse_duration_seconds(ep.duration))
        if not q.ok:
            warned.append((ep, q.warnings))

    print(f"=== 稽核報告（共 {len(episodes)} 集） ===")
    print(f"  已完成逐字稿：{completed} / {len(episodes)}")
    print(f"  本機留存音檔：{audio_present} / {len(episodes)}")
    print(f"  尚未完成集數：{len(missing)}")
    print(f"  品質警告集數：{len(warned)}")

    if warned:
        print("\n[品質警告清單]")
        for ep, warns in warned[:30]:
            print(f"  - {ep.slug} ({ep.duration}): {'；'.join(warns)}")
        if len(warned) > 30:
            print(f"  ...（另 {len(warned) - 30} 集）")

    if missing:
        print("\n[缺漏前 20 集]")
        for ep in missing[:20]:
            print(f"  - {ep.slug} | {ep.title}")
        if len(missing) > 20:
            print(f"  ...（共缺 {len(missing)} 集）")

    return 0 if (not missing and not warned) else 1


def _worker_transcribe_task(task: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker function for ProcessPoolExecutor (spawn context)."""
    ep = Episode(**task["episode"])
    audio_path = Path(task["audio_path"])
    started = time.perf_counter()
    try:
        md_path, json_path, t_skipped = transcribe_episode(
            audio_path=audio_path,
            episode=ep,
            output_dir=Path(task["transcripts_dir"]),
            model=task["model"],
            backend=task["backend"],
            condition_on_previous_text=task["condition_on_previous_text"],
            word_timestamps=task["word_timestamps"],
            hallucination_silence_threshold=task["hallucination_silence_threshold"],
            beam_size=task["beam_size"],
            vad_filter=task["vad_filter"],
            preprocess_audio=task["preprocess_audio"],
            audio_filter=task["audio_filter"],
            device=task["device"],
            compute_type=task["compute_type"],
            force=task["force"],
        )
        expected_dur = parse_duration_seconds(ep.duration)
        quality = assess_transcript_quality(json_path, expected_duration_seconds=expected_dur)
        deleted_mb = 0.0
        if task["delete_audio"] and verify_transcript_outputs(
            md_path, json_path, check_quality=True, expected_duration_seconds=expected_dur
        ):
            if audio_path.exists():
                deleted_mb = audio_path.stat().st_size / (1024 * 1024)
            _cleanup_episode_audio(ep.slug, Path(task["audio_dir"]))

        return {
            "ok": True,
            "slug": ep.slug,
            "title": ep.title,
            "duration": ep.duration,
            "md_path": str(md_path),
            "json_path": str(json_path),
            "skipped": t_skipped,
            "elapsed": round(time.perf_counter() - started, 2),
            "quality": asdict(quality),
            "deleted_mb": round(deleted_mb, 2),
            "pid": os.getpid(),
        }
    except Exception as exc:
        return {
            "ok": False,
            "slug": ep.slug,
            "title": ep.title,
            "error": repr(exc),
            "elapsed": round(time.perf_counter() - started, 2),
            "pid": os.getpid(),
        }


def _download_for_episode(
    ep: Episode,
    audio_dir: Path,
    transcripts_dir: Path,
    force_download: bool,
) -> tuple[Episode, Path, bool]:
    """Download optional RSS transcript and episode MP3 in a background thread."""
    if ep.transcript_url:
        download_rss_transcript(ep, output_dir=transcripts_dir)
    with requests.Session() as sess:
        audio_path, skipped = download_episode_audio(
            ep,
            output_dir=audio_dir,
            force=force_download,
            session=sess,
        )
    return ep, audio_path, skipped


def process_episodes(
    episodes: list[Episode],
    model: str | None = None,
    backend: str = "auto",
    condition_on_previous_text: bool = True,
    word_timestamps: bool = True,
    hallucination_silence_threshold: float | None = 2.0,
    beam_size: int = FASTER_WHISPER_DEFAULT_BEAM_SIZE,
    vad_filter: bool = True,
    preprocess_audio: bool = True,
    audio_filter: str = DEFAULT_AUDIO_PREPROCESS_FILTER,
    device: str = "cuda",
    compute_type: str = "float16",
    workers: int = 1,
    prefetch: int = 2,
    force: bool = False,
    force_download: bool = False,
    delete_audio: bool = False,
    fail_fast: bool = False,
    audio_dir: Path = AUDIO_DIR,
    transcripts_dir: Path = TRANSCRIPTS_DIR,
    logs_dir: Path = LOGS_DIR,
) -> int:
    """Download audio (with prefetching) and transcribe episodes across 1 or more workers."""
    cleanup_stale_shm_wavs()
    resolved_backend = detect_backend(backend)
    resolved_model = resolve_default_model(resolved_backend, model)
    worker_count = max(1, workers)
    prefetch_ahead = max(1, prefetch)

    pending: list[Episode] = []
    pre_skipped = 0
    for ep in episodes:
        md_target = transcripts_dir / f"{ep.slug}.md"
        json_target = transcripts_dir / f"{ep.slug}.json"
        if not force and verify_transcript_outputs(md_target, json_target):
            pre_skipped += 1
            if delete_audio:
                expected_dur = parse_duration_seconds(ep.duration)
                if verify_transcript_outputs(
                    md_target, json_target, check_quality=True, expected_duration_seconds=expected_dur
                ):
                    _cleanup_episode_audio(ep.slug, audio_dir=audio_dir)
            continue
        pending.append(ep)

    if pre_skipped:
        print(f"[Skip] 略過已完成且驗證通過的 {pre_skipped} 集（如需重跑請加 --force）")
    if not pending:
        print("[Done] 所有目標集數皆已完成，無需處理。")
        return 0

    total = len(pending)
    total_pending_audio_secs = sum(parse_duration_seconds(ep.duration) for ep in pending)
    print(
        f"[Config] 待處理 {total} 集（總時長 {total_pending_audio_secs / 3600:.2f} 小時）| "
        f"backend={resolved_backend} | model={resolved_model} | workers={worker_count} | "
        f"beam={beam_size} | vad={vad_filter} | filter={audio_filter if preprocess_audio else 'raw'} | "
        f"keep_audio={not delete_audio}"
    )

    failures = 0
    done_count = 0
    completed_audio_secs = 0.0
    batch_started = time.perf_counter()

    def _report_result(ep: Episode, res: dict[str, Any]) -> None:
        nonlocal failures, done_count, completed_audio_secs
        done_count += 1
        if not res["ok"]:
            failures += 1
            log_path = _record_failure(ep, res["error"], log_dir=logs_dir)
            print(
                f"[Error] ({done_count}/{total}) {ep.slug} 失敗：{res['error']}（已記錄於 {log_path}）",
                file=sys.stderr,
            )
            if fail_fast:
                raise RuntimeError(f"Episode {ep.slug} failed: {res['error']}")
            return

        ep_dur = float(parse_duration_seconds(ep.duration))
        completed_audio_secs += ep_dur
        wall_elapsed = time.perf_counter() - batch_started
        eff_speed = (completed_audio_secs / wall_elapsed) if wall_elapsed > 0 else 0.0
        rem_audio = max(0.0, total_pending_audio_secs - completed_audio_secs)
        eta_str = _format_eta(rem_audio / eff_speed) if eff_speed > 0 else "計算中"

        q = res["quality"]
        warn_tag = f" | ⚠️ 品質警告: {'；'.join(q['warnings'])}" if not q["ok"] else ""
        del_tag = f" | 已刪音檔 {res['deleted_mb']:.1f} MiB" if res["deleted_mb"] > 0 else ""
        print(
            f"[Done] ({done_count}/{total}) {ep.slug} ({ep.duration}) | "
            f"轉錄 {res['elapsed']:.1f}s | {q['segment_count']} 段 | "
            f"低信心 {q['low_confidence_count']} 段 | 整體速率 {eff_speed:.1f}x | "
            f"預估 ETA: {eta_str}{del_tag}{warn_tag}"
        )

    def _make_task(ep: Episode, audio_path: Path) -> dict[str, Any]:
        return {
            "episode": asdict(ep),
            "audio_path": str(audio_path),
            "transcripts_dir": str(transcripts_dir),
            "audio_dir": str(audio_dir),
            "model": resolved_model,
            "backend": resolved_backend,
            "condition_on_previous_text": condition_on_previous_text,
            "word_timestamps": word_timestamps,
            "hallucination_silence_threshold": hallucination_silence_threshold,
            "beam_size": beam_size,
            "vad_filter": vad_filter,
            "preprocess_audio": preprocess_audio,
            "audio_filter": audio_filter,
            "device": device,
            "compute_type": compute_type,
            "force": force,
            "delete_audio": delete_audio,
        }

    if worker_count == 1:
        # Single worker: run transcription in-process while prefetching next MP3 on a background thread
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as dl_pool:
            next_dl: concurrent.futures.Future[tuple[Episode, Path, bool]] | None = None
            try:
                for idx, ep in enumerate(pending):
                    print(f"\n=== ({idx + 1}/{total}) {ep.title} ({ep.published} | {ep.duration}) ===")
                    try:
                        if next_dl is not None:
                            _, audio_path, audio_skipped = next_dl.result()
                            next_dl = None
                        else:
                            _, audio_path, audio_skipped = _download_for_episode(
                                ep, audio_dir, transcripts_dir, force_download
                            )
                        audio_status = "已存在且完整，沿用本地檔" if audio_skipped else "下載完成"
                        print(f"[Audio] {audio_status}：{audio_path}")

                        # Start prefetching next episode while GPU works on the current one
                        if idx + 1 < total:
                            next_dl = dl_pool.submit(
                                _download_for_episode,
                                pending[idx + 1],
                                audio_dir,
                                transcripts_dir,
                                force_download,
                            )

                        res = _worker_transcribe_task(_make_task(ep, audio_path))
                        _report_result(ep, res)
                    except Exception as exc:
                        failures += 1
                        done_count += 1
                        log_path = _record_failure(ep, exc, log_dir=logs_dir)
                        print(
                            f"[Error] ({done_count}/{total}) {ep.slug} 失敗：{exc}（已記錄於 {log_path}）",
                            file=sys.stderr,
                        )
                        if fail_fast:
                            raise
            except KeyboardInterrupt:
                print("\n[Interrupt] 收到中斷訊號，正在停止預下載並清理暫存...", file=sys.stderr)
                dl_pool.shutdown(wait=False, cancel_futures=True)
                cleanup_stale_shm_wavs()
                return 130
    else:
        # Multi-worker CUDA spawn pool with bounded background prefetch
        mp_ctx = multiprocessing.get_context("spawn")
        max_inflight_dl = min(worker_count + prefetch_ahead, total)
        next_idx = 0
        dl_futures: dict[concurrent.futures.Future[tuple[Episode, Path, bool]], Episode] = {}
        gpu_futures: dict[concurrent.futures.Future[dict[str, Any]], Episode] = {}

        dl_pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(3, worker_count + 1))
        gpu_pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=mp_ctx,
        )
        try:
            def _top_up_downloads() -> None:
                nonlocal next_idx
                while next_idx < total and (len(dl_futures) + len(gpu_futures)) < max_inflight_dl:
                    ep = pending[next_idx]
                    next_idx += 1
                    fut = dl_pool.submit(
                        _download_for_episode,
                        ep,
                        audio_dir,
                        transcripts_dir,
                        force_download,
                    )
                    dl_futures[fut] = ep

            _top_up_downloads()
            while dl_futures or gpu_futures:
                wait_set: set[concurrent.futures.Future[Any]] = set(dl_futures) | set(gpu_futures)
                done_futs, _ = concurrent.futures.wait(
                    wait_set,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for fut in done_futs:
                    if fut in dl_futures:
                        ep = dl_futures.pop(fut)
                        try:
                            _, audio_path, audio_skipped = fut.result()
                            tag = "沿用本地檔" if audio_skipped else "下載完成"
                            print(f"[Audio] {ep.slug} ({tag}) -> 送入 GPU 佇列")
                            g_fut = gpu_pool.submit(_worker_transcribe_task, _make_task(ep, audio_path))
                            gpu_futures[g_fut] = ep
                        except Exception as exc:
                            failures += 1
                            done_count += 1
                            log_path = _record_failure(ep, exc, log_dir=logs_dir)
                            print(
                                f"[Error] ({done_count}/{total}) {ep.slug} 下載失敗：{exc}（已記錄於 {log_path}）",
                                file=sys.stderr,
                            )
                            if fail_fast:
                                raise
                    elif fut in gpu_futures:
                        ep = gpu_futures.pop(fut)
                        try:
                            res = fut.result()
                        except Exception as exc:
                            res = {"ok": False, "slug": ep.slug, "title": ep.title, "error": repr(exc)}
                        _report_result(ep, res)

                _top_up_downloads()
        except KeyboardInterrupt:
            print("\n[Interrupt] 收到中斷訊號，正在終止 GPU Worker 並釋放 VRAM...", file=sys.stderr)
            dl_pool.shutdown(wait=False, cancel_futures=True)
            gpu_pool.shutdown(wait=False, cancel_futures=True)
            # Ensure child processes are terminated so VRAM is released immediately
            for proc in getattr(gpu_pool, "_processes", {}).values():
                if proc.is_alive():
                    proc.terminate()
            cleanup_stale_shm_wavs()
            return 130
        finally:
            dl_pool.shutdown(wait=True, cancel_futures=True)
            gpu_pool.shutdown(wait=True, cancel_futures=True)
            cleanup_stale_shm_wavs()

    if failures:
        print(f"\n[Summary] 完成，但有 {failures} 集失敗，請檢查 {logs_dir / 'batch_failures.jsonl'}。")
        return 1
    free_gb = shutil.disk_usage(audio_dir if audio_dir.exists() else transcripts_dir).free / (1024**3)
    print(f"\n[Summary] 全部 {total} 集處理完成！（剩餘磁碟空間 {free_gb:.1f} GiB）")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run CLI pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.offline_manifest or args.audit:
        all_episodes = load_episodes_manifest(MANIFEST_PATH)
        if not all_episodes and not args.offline_manifest:
            all_episodes = fetch_episodes(feed_url=args.feed_url)
            if all_episodes:
                save_episodes_manifest(all_episodes, path=MANIFEST_PATH)
    else:
        all_episodes = fetch_episodes(feed_url=args.feed_url)
        if all_episodes:
            save_episodes_manifest(all_episodes, path=MANIFEST_PATH)

    if not all_episodes:
        print("找不到任何集數清單（RSS 與本地 manifest 皆為空）。", file=sys.stderr)
        return 1

    if args.audit:
        return audit_episodes(all_episodes)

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
    elif args.repair_warnings:
        ordered = all_episodes if args.newest_first else list(reversed(all_episodes))
        targets = []
        for ep in ordered:
            md_p = TRANSCRIPTS_DIR / f"{ep.slug}.md"
            js_p = TRANSCRIPTS_DIR / f"{ep.slug}.json"
            if verify_transcript_outputs(md_p, js_p):
                q = assess_transcript_quality(js_p, parse_duration_seconds(ep.duration))
                if not q.ok:
                    targets.append(ep)
        if not targets:
            print("[Repair] 所有已完成集數皆通過品質稽核，無需修復。")
            return 0
        print(f"[Repair] 偵測到 {len(targets)} 集品質警告，將關閉前文依賴與靜音跳段強制重跑：")
        for ep in targets:
            print(f"  - {ep.slug} ({ep.duration})")
    elif args.ep is not None:
        matches = filter_episodes_by_keyword(all_episodes, args.ep)
        if not matches:
            print(f"找不到標題符合關鍵字 '{args.ep}' 的集數。", file=sys.stderr)
            return 1
        targets = matches if args.all_matches else matches[:1]
    else:
        return 0

    cond_prev = False if args.repair_warnings else (not args.no_condition_on_prev)
    hst: float | None = (
        None if (args.repair_warnings or args.no_hallucination_skip) else 2.0
    )
    force_flag = True if args.repair_warnings else args.force

    return process_episodes(
        episodes=targets,
        model=args.model,
        backend=args.backend,
        condition_on_previous_text=cond_prev,
        word_timestamps=not args.no_word_timestamps,
        hallucination_silence_threshold=hst,
        beam_size=args.beam_size,
        vad_filter=not args.no_vad,
        preprocess_audio=not args.no_audio_preprocess,
        audio_filter=args.audio_filter,
        device=args.device,
        compute_type=args.compute_type,
        workers=args.workers,
        prefetch=args.prefetch,
        force=force_flag,
        force_download=args.force_download,
        delete_audio=args.delete_audio,
        fail_fast=args.fail_fast,
    )


if __name__ == "__main__":
    raise SystemExit(main())
