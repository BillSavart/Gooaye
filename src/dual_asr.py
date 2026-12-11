"""Dual-ASR audio cross-check and arbitration (Tier 3 / handoff step 6).

Compares existing Whisper ``large-v3`` transcripts (Model A, post-overlay) against an
independent Taiwanese-Mandarin + English code-switching ASR model — MediaTek Research's
``Breeze-ASR-25`` (Model B, fine-tuned on Whisper-large-v2) — to catch errors that
text-only LLMs cannot reliably infer without audio:
  - dropped speech / missed sentences / Whisper hallucinations
  - non-homophone acoustic mishearings & multilingual meltdowns
  - Taiwanese accent, Hokkien terms, and garbled English proper nouns

Pipeline (resumable at every stage, minimal disk footprint):
  1. ``transcribe``: streams/downloads one episode MP3 at a time, runs Breeze-ASR-25
     (CUDA float16/int8_float16, optional BatchedInferencePipeline), saves compact JSON
     to ``data/corrections/queue/breeze_asr/EPxxx.json``, and deletes the MP3 immediately.
  2. ``diff``: aligns Model A and Model B by timestamp, filters trivial homophones /
     punctuation / already-curated glossary differences, and emits high-signal
     disagreement chunks to ``data/corrections/queue/dual_asr_diffs.jsonl``.
  3. ``arbitrate``: shows local Qwen BOTH Model A and Model B side-by-side with context
     and hints; enforces strict JSON edit-list output + programmatic validation
     (relaxing phonetic similarity ONLY when supported by Model B's acoustic text).
  4. ``report`` / ``apply``: summarizes results, merges optional overrides from
     ``data/corrections/queue/dual_asr_review.json``, and writes overlay edits
     (``source="dual_asr:breeze25+qwen"``) to ``data/corrections/EP*.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Sequence

from opencc import OpenCC

from src.config import (
    AUDIO_DIR,
    CORRECTIONS_DIR,
    MANIFEST_PATH,
    OPENCC_CONFIG,
    REPORTS_DIR,
    TRANSCRIPTS_DIR,
)
from src.corrections import episode_key, load_edits, record_change, save_edits
from src.fetch_rss import download_episode_audio, extract_episode_number, load_episodes_manifest
from src.mine_rules import QUEUE_DIR
from src.qwen_correct import (
    CTX_AFTER_SEGS,
    CTX_BEFORE_SEGS,
    EDIT_RESPONSE_SCHEMA,
    FILLERS,
    MAX_CTX_AFTER_CHARS,
    MAX_CTX_BEFORE_CHARS,
    MAX_HINTS_IN_PROMPT,
    MAX_TICKERS_IN_PROMPT,
    PARTICLES,
    PASS1_TEMP,
    PASS2_TEMP,
    PROFANITY_WORDS,
    _PUNCT_WS_RE,
    _exact_matches_with_boundary,
    phonetic_similarity,
    strip_cjk_affixes,
)
from src.qwen_judge import DEFAULT_MODEL, DEFAULT_URL, HINTS, core_bounds, load_hints, load_report_tickers, read_rows
from src.transcribe import _atomic_write_text, preload_nvidia_cuda_libs

BREEZE_DIR = QUEUE_DIR / "breeze_asr"
DIFFS_FILE = QUEUE_DIR / "dual_asr_diffs.jsonl"
ARBITRATED_FILE = QUEUE_DIR / "dual_asr_arbitrated.jsonl"
REVIEW_FILE = QUEUE_DIR / "dual_asr_review.json"
DEFAULT_BREEZE_REPO = "shdennlin/breeze-asr-25-ct2"
DEFAULT_BREEZE_SUBDIR = "float16"

# Disagreement detection thresholds
GAP_RECOVERY_MIN_SEC = 6.0
GAP_RECOVERY_MIN_BREEZE_CHARS = 12
ACOUSTIC_DIVERGENCE_MAX_SIM = 0.45
LOW_CONF_WORD_PROB = 0.20
LOW_CONF_MAX_SIM = 0.72
LOW_LOGPROB_THRESHOLD = -0.45
LOW_LOGPROB_MAX_SIM = 0.80
ANCHOR_MIN_CHARS = 4
MIN_DROP_CHARS = 8
MIN_EXTRA_CHARS = 10
MERGE_GAP_SEGS = 4
MERGE_GAP_SEC = 30.0
MAX_CHUNK_SEGS = 12

# Validation bounds (generous for dropped-speech recovery when backed by Model B)
MAX_NORMAL_FROM_LEN = 40
MAX_NORMAL_TO_LEN = 60
MAX_RECOVERY_TO_LEN = 320

_PUNCT_SPACE_RE = re.compile(r"[\s,，。、？！?!；;：:「」『』（）()【】《》\"'—…\-·•・]+")
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'-]*")

# Normalized homophone equivalences ignored when deciding whether Model A & B acoustically agree
_TRIVIAL_CHAR_MAP = str.maketrans(
    {
        "臺": "台",
        "她": "他",
        "它": "他",
        "牠": "他",
        "祂": "他",
        "得": "的",
        "地": "的",
        "裡": "里",
        "裏": "里",
        "喔": "哦",
        "嘛": "嗎",
        "阿": "啊",
        "啦": "拉",
        "咧": "呢",
        "囉": "咯",
        "麼": "嗎",
        "佈": "布",
        "佔": "占",
        "賬": "帳",
        "週": "周",
        "線": "線",
        "妳": "你",
    }
)

ARBITRATION_SYSTEM = (
    "你是台灣財經 Podcast《Gooaye 股癌》（主持人：謝孟恭）的雙語音辨識仲裁校對員。\n"
    "你會同時看到兩份來自不同語音辨識模型的逐字稿：\n"
    "  - [現行逐字稿 (Whisper large-v3)]：已經過 2.9 萬筆專有名詞與詞庫人工校對，可修改。\n"
    "  - [對照聽寫 (Breeze-ASR-25)]：台灣口音與中英夾雜特化模型，未經詞庫校對，僅供比對語音真相。\n\n"
    "仲裁原則（嚴格遵守）：\n"
    "1. 只在「現行逐字稿明顯聽錯、漏句、或出現幻覺」且「對照聽寫加上前後文能確認原音」時才提出修改。\n"
    "2. 現行逐字稿已校對好的專有名詞（如股癌、癌大、謝孟恭、台股／美股公司名、CoWoS、CPO、AVL、Bianca 等）"
    "如果已經正確，絕對不要改回對照聽寫裡的錯字（例如古i、夢工、扣瓦斯）。\n"
    "3. 只修錯字、漏句與幻覺；不要順修口語文法、不要把口語改成書面語、不要刪改髒話（幹、他媽、靠北、三小等）或語助詞。\n"
    "4. 若現行逐字稿原本就正確、或兩邊差異只是同音異字／無關緊要的口語微差，回傳空的 edits: []。\n"
    "5. 每筆修改的 start 必須對應可修改段落的精準秒數，from 必須是現行逐字稿的精準子字串。\n"
    "   若整段是純幻覺（例如「請不吝點讚」「謝謝觀看」），可將 from 設為整段文字、to 設為空字串或補回對照聽寫還原的真實語句。"
)


# ---------------------------------------------------------------------------
# Breeze-ASR-25 model resolution & streaming transcription
# ---------------------------------------------------------------------------


def resolve_breeze_model_path(
    model_path: str | Path | None = None,
    repo_id: str = DEFAULT_BREEZE_REPO,
    subdir: str = DEFAULT_BREEZE_SUBDIR,
) -> str:
    """Resolve local cached Breeze-ASR-25 CTranslate2 folder (works offline once downloaded)."""
    if model_path:
        p = Path(model_path)
        if p.exists():
            return str(p)
        return str(model_path)

    # Check standard HuggingFace hub cache directly so sandboxed runs work without network
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    repo_cache = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if repo_cache.is_dir():
        snaps = sorted(repo_cache.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
        for snap in snaps:
            cand = snap / subdir if subdir else snap
            if (cand / "model.bin").is_file():
                return str(cand)

    # Fall back to huggingface_hub local cache lookup
    from huggingface_hub import snapshot_download

    snap_dir = snapshot_download(repo_id, allow_patterns=[f"{subdir}/*"] if subdir else None, local_files_only=True)
    return str(Path(snap_dir) / subdir if subdir else Path(snap_dir))


def load_breeze_model(
    model_path: str | Path | None = None,
    device: str = "cuda",
    compute_type: str = "float16",
    batch_size: int = 16,
) -> tuple[Any, Any]:
    """Load Breeze-ASR-25 WhisperModel and optional BatchedInferencePipeline."""
    preload_nvidia_cuda_libs()
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    resolved = resolve_breeze_model_path(model_path)
    model = WhisperModel(resolved, device=device, compute_type=compute_type, local_files_only=True)
    pipeline = BatchedInferencePipeline(model=model) if batch_size and batch_size > 1 else None
    return model, pipeline


def transcribe_audio_breeze(
    audio_path: Path,
    model: Any,
    pipeline: Any | None = None,
    batch_size: int = 16,
    beam_size: int = 5,
    cc: OpenCC | None = None,
) -> list[dict[str, Any]]:
    """Run Breeze-ASR-25 on an audio file and return OpenCC-converted segments."""
    converter = cc or OpenCC(OPENCC_CONFIG)
    if pipeline is not None:
        seg_iter, _ = pipeline.transcribe(
            str(audio_path),
            language="zh",
            beam_size=beam_size,
            batch_size=batch_size,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )
    else:
        seg_iter, _ = model.transcribe(
            str(audio_path),
            language="zh",
            beam_size=beam_size,
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )

    out: list[dict[str, Any]] = []
    for seg in seg_iter:
        txt = converter.convert(str(seg.text or "").strip())
        if not txt:
            continue
        out.append(
            {
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": txt,
            }
        )
    return out


def select_manifest_episodes(
    manifest_path: Path = MANIFEST_PATH,
    ep_keys: Sequence[str] = (),
    ep_range: tuple[float, float] | None = None,
    limit: int = 0,
    newest_first: bool = False,
) -> list[Any]:
    """Load episodes from manifest filtered by explicit keys or numeric range."""
    episodes = load_episodes_manifest(manifest_path)
    if ep_keys:
        wanted = {k.upper() for k in ep_keys}
        episodes = [e for e in episodes if episode_key(e.slug).upper() in wanted]
    elif ep_range is not None:
        lo, hi = ep_range
        filtered = []
        for e in episodes:
            num = extract_episode_number(e.title)
            if num is not None and lo <= num <= hi:
                filtered.append(e)
        episodes = filtered
    episodes.sort(key=lambda e: extract_episode_number(e.title) or 0.0, reverse=newest_first)
    if limit > 0:
        episodes = episodes[:limit]
    return episodes


def run_transcribe(
    episodes: Sequence[Any],
    breeze_dir: Path = BREEZE_DIR,
    model_path: str | Path | None = None,
    compute_type: str = "float16",
    batch_size: int = 16,
    beam_size: int = 5,
    keep_audio: bool = False,
    force: bool = False,
    audio_dir: Path | None = None,
) -> dict[str, int]:
    """Stream-download, transcribe with Breeze-ASR-25, save JSON, and immediately delete MP3."""
    breeze_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for ep in episodes:
        key = episode_key(ep.slug)
        out_path = breeze_dir / f"{key}.json"
        if not force and out_path.is_file():
            continue
        todo.append((key, ep, out_path))

    if not todo:
        print(f"All {len(episodes)} selected episodes already transcribed in {breeze_dir}.")
        return {"done": 0, "skipped": len(episodes), "failed": 0}

    print(
        f"Loading Breeze-ASR-25 ({compute_type}, batch_size={batch_size}, beam={beam_size}) "
        f"for {len(todo)} episodes...",
        flush=True,
    )
    t_load = time.time()
    model, pipeline = load_breeze_model(model_path=model_path, compute_type=compute_type, batch_size=batch_size)
    cc = OpenCC(OPENCC_CONFIG)
    print(f"Model loaded in {time.time() - t_load:.1f}s", flush=True)

    done = failed = 0
    t_batch_start = time.time()
    tmp_audio_root = Path(tempfile.mkdtemp(prefix="gooaye_breeze_"))

    try:
        for idx, (key, ep, out_path) in enumerate(todo, 1):
            t0 = time.time()
            target_audio_dir = audio_dir if audio_dir is not None else (AUDIO_DIR if keep_audio else tmp_audio_root)
            existing_audio = next(
                (p for p in target_audio_dir.glob(f"{ep.slug}.*") if p.suffix.lower() in {".mp3", ".m4a", ".wav"} and p.stat().st_size > 0),
                None,
            ) if target_audio_dir.exists() else None
            pre_existed = existing_audio is not None
            audio_path: Path | None = None
            try:
                if pre_existed:
                    audio_path = existing_audio
                else:
                    audio_path, _ = download_episode_audio(ep, output_dir=target_audio_dir)
                t_dl = time.time() - t0
                t_asr0 = time.time()
                segs = transcribe_audio_breeze(
                    audio_path, model=model, pipeline=pipeline, batch_size=batch_size, beam_size=beam_size, cc=cc
                )
                t_asr = time.time() - t_asr0
                last_end = segs[-1]["end"] if segs else 0.0
                rt = (last_end / t_asr) if t_asr > 0 else 0.0
                payload = {
                    "episode": key,
                    "slug": ep.slug,
                    "title": ep.title,
                    "published": ep.published,
                    "model": "Breeze-ASR-25",
                    "compute_type": compute_type,
                    "batch_size": batch_size,
                    "beam_size": beam_size,
                    "elapsed_seconds": round(t_asr, 2),
                    "segment_count": len(segs),
                    "segments": segs,
                }
                _atomic_write_text(out_path, json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
                done += 1
                avg_per_ep = (time.time() - t_batch_start) / done
                eta_min = avg_per_ep * (len(todo) - idx) / 60.0
                print(
                    f"[{idx}/{len(todo)}] {key}: {len(segs)} segs | dl={t_dl:.1f}s asr={t_asr:.1f}s "
                    f"({rt:.1f}x RT) | ETA={eta_min:.1f}m",
                    flush=True,
                )
            except KeyboardInterrupt:
                print("\nInterrupted cleanly; completed episodes are saved.", flush=True)
                break
            except Exception as exc:
                failed += 1
                print(f"[{idx}/{len(todo)}] {key} FAILED: {exc}", file=sys.stderr, flush=True)
            finally:
                if not keep_audio and not pre_existed and audio_path is not None and audio_path.exists():
                    audio_path.unlink(missing_ok=True)
    finally:
        if not keep_audio and tmp_audio_root.exists():
            for leftover in tmp_audio_root.glob("*"):
                leftover.unlink(missing_ok=True)
            try:
                tmp_audio_root.rmdir()
            except OSError:
                pass

    return {"done": done, "skipped": len(episodes) - len(todo), "failed": failed}


# ---------------------------------------------------------------------------
# Alignment & High-Signal Disagreement Detection (Model A vs Model B)
# ---------------------------------------------------------------------------


def _norm_compare(text: str) -> str:
    """Normalize text to focus on genuine acoustic/semantic disagreements."""
    s = _PUNCT_SPACE_RE.sub("", text).translate(_TRIVIAL_CHAR_MAP).lower()
    return s


def _overlapping_breeze_text(
    breeze_segs: Sequence[dict[str, Any]],
    start: float,
    end: float,
    pad: float = 1.0,
) -> str:
    """Collect Breeze-ASR-25 text overlapping [start - pad, end + pad]."""
    lo, hi = start - pad, end + pad
    parts = [s["text"] for s in breeze_segs if s["end"] >= lo and s["start"] <= hi]
    return " ".join(parts).strip()


def compute_span_disagreements(
    a_text: str,
    b_text: str,
    max_sim: float = ACOUSTIC_DIVERGENCE_MAX_SIM,
    require_anchors: bool = False,
) -> list[dict[str, Any]]:
    """Find non-homophone acoustic disagreements between aligned Model A and Model B text."""
    na, nb = _norm_compare(a_text), _norm_compare(b_text)
    if not na or not nb or na == nb:
        return []

    sm = SequenceMatcher(None, na, nb, autojunk=False)
    ops = sm.get_opcodes()
    divs: list[dict[str, Any]] = []
    for k, (tag, i1, i2, j1, j2) in enumerate(ops):
        if tag == "equal":
            continue
        left_anchor = k > 0 and ops[k - 1][0] == "equal" and (ops[k - 1][2] - ops[k - 1][1]) >= ANCHOR_MIN_CHARS
        right_anchor = (
            k + 1 < len(ops) and ops[k + 1][0] == "equal" and (ops[k + 1][2] - ops[k + 1][1]) >= ANCHOR_MIN_CHARS
        )
        if require_anchors and not (left_anchor and right_anchor):
            continue

        sa, sb = na[i1:i2], nb[j1:j2]
        if tag == "replace":
            # Trim padded Breeze text at block edges so boundary padding doesn't create false diffs
            if i1 == 0 and j1 == 0 and len(sb) > len(sa) + 4:
                sb = sb[-max(len(sa), 1) :]
            elif i2 == len(na) and j2 == len(nb) and len(sb) > len(sa) + 4:
                sb = sb[: max(len(sa), 1)]
            if sa == sb:
                continue
            if len(sa) < 2 and len(sb) < 2:
                continue
            if len(sa) > 25 or len(sb) > 25:
                continue
            sim = phonetic_similarity(sa, sb)
            if sim < max_sim:
                divs.append({"kind": "acoustic_diff", "a": sa, "b": sb, "sim": round(sim, 3), "i1": i1, "i2": i2})
        elif tag == "insert" and len(sb) >= (MIN_DROP_CHARS if require_anchors else 6):
            if (left_anchor and right_anchor) or (not require_anchors and i1 > 0 and i2 < len(na)):
                divs.append({"kind": "possible_drop", "a": "", "b": sb[:60], "sim": 0.0, "i1": i1, "i2": i2})
        elif tag == "delete" and len(sa) >= MIN_EXTRA_CHARS and left_anchor and right_anchor:
            divs.append({"kind": "possible_extra", "a": sa[:60], "b": "", "sim": 0.0, "i1": i1, "i2": i2})
    return divs


def _group_breeze_windows(b_segs: Sequence[dict[str, Any]], target_sec: float = 20.0) -> list[dict[str, Any]]:
    """Merge tiny unbatched Breeze segments into ~20s windows while keeping batched ~24s segments intact."""
    windows: list[dict[str, Any]] = []
    for s in b_segs:
        st, en, txt = float(s["start"]), float(s["end"]), str(s.get("text", "")).strip()
        if not txt:
            continue
        if windows and (en - windows[-1]["start"]) <= target_sec and (st - windows[-1]["end"]) <= 2.0:
            windows[-1]["end"] = en
            windows[-1]["text"] += " " + txt
        else:
            windows.append({"start": st, "end": en, "text": txt})
    return windows


def _offset_to_seg_idx(char_pos: int, seg_bounds: Sequence[tuple[int, int, int]]) -> int:
    """Map normalized character offset back to the exact Model A segment index."""
    for idx, lo, hi in seg_bounds:
        if lo <= char_pos < hi:
            return idx
    if seg_bounds:
        if char_pos <= seg_bounds[0][1]:
            return seg_bounds[0][0]
        return seg_bounds[-1][0]
    return 0


@dataclass
class DiffChunk:
    id: str
    ep: str
    date: str
    editable_indices: list[int]
    editable_segments: list[dict[str, Any]]
    ctx_before: list[dict[str, Any]]
    ctx_after: list[dict[str, Any]]
    breeze_segments: list[dict[str, Any]]
    triggers: list[dict[str, Any]]
    tickers: list[str] = field(default_factory=list)


def build_episode_diff_chunks(
    ep: str,
    transcript_payload: dict[str, Any],
    breeze_payload: dict[str, Any],
    tickers: list[str] | None = None,
    edited_starts: set[float] | None = None,
) -> list[DiffChunk]:
    """Detect all high-signal Model A vs Model B disagreement chunks for one episode."""
    a_segs = transcript_payload.get("segments", [])
    b_segs = breeze_payload.get("segments", [])
    if not a_segs or not b_segs:
        return []

    date = str(transcript_payload.get("published") or "")
    curated_starts = edited_starts or set()
    flagged: dict[int, list[dict[str, Any]]] = defaultdict(list)

    # Pass 1: Detect gaps in Model A where Model B hears fluent speech
    for i in range(1, len(a_segs)):
        prev_end = float(a_segs[i - 1]["end"])
        cur_start = float(a_segs[i]["start"])
        gap = cur_start - prev_end
        if gap >= GAP_RECOVERY_MIN_SEC:
            b_mid = [s for s in b_segs if s["start"] >= prev_end + 0.5 and s["end"] <= cur_start - 0.5]
            b_text = "".join(s["text"] for s in b_mid)
            if len(_norm_compare(b_text)) >= GAP_RECOVERY_MIN_BREEZE_CHARS:
                flagged[i - 1].append(
                    {"kind": "gap_recovery", "gap_sec": round(gap, 1), "b_chars": len(b_text), "b_sample": b_text[:60]}
                )
                flagged[i].append({"kind": "gap_boundary", "gap_sec": round(gap, 1)})

    # Pass 2: Breeze-window anchored alignment (exact 1:1 timestamp window match)
    for bw in _group_breeze_windows(b_segs):
        b0, b1, b_text = bw["start"], bw["end"], bw["text"]
        matched_a = [
            (i, s)
            for i, s in enumerate(a_segs)
            if b0 - 0.5 <= (float(s["start"]) + float(s["end"])) / 2.0 <= b1 + 0.5
        ]
        if not matched_a:
            continue

        # Track normalized char ranges for each Model A segment so diffs map to exact indices
        seg_bounds: list[tuple[int, int, int]] = []
        a_parts: list[str] = []
        cursor = 0
        for idx, s in matched_a:
            norm_t = _norm_compare(s.get("text", ""))
            seg_bounds.append((idx, cursor, cursor + len(norm_t)))
            a_parts.append(norm_t)
            cursor += len(norm_t)
        a_concat = "".join(a_parts)

        # Run permissive anchor-protected diff first, then filter per-segment confidence/curation
        raw_divs = compute_span_disagreements(
            a_concat, b_text, max_sim=LOW_LOGPROB_MAX_SIM, require_anchors=True
        )
        for d in raw_divs:
            target_idx = _offset_to_seg_idx(d["i1"], seg_bounds)
            seg = a_segs[target_idx]
            seg_st = round(float(seg["start"]), 2)
            seg_curated = seg_st in curated_starts or (
                seg.get("raw_text") is not None and seg.get("text") != seg.get("raw_text")
            )
            if d["kind"] == "acoustic_diff":
                sim = d["sim"]
                if seg_curated and sim >= 0.30:
                    continue
                mp = float(seg["min_word_prob"]) if seg.get("min_word_prob") is not None else 1.0
                lp = float(seg["avg_logprob"]) if seg.get("avg_logprob") is not None else 0.0
                keep = (
                    (lp < LOW_LOGPROB_THRESHOLD and sim < LOW_LOGPROB_MAX_SIM)
                    or (mp < LOW_CONF_WORD_PROB and sim < LOW_CONF_MAX_SIM)
                    or (sim < ACOUSTIC_DIVERGENCE_MAX_SIM and max(len(d["a"]), len(d["b"])) >= 3)
                )
                if not keep:
                    continue
            clean_d = {k: v for k, v in d.items() if k not in ("i1", "i2")}
            flagged[target_idx].append(clean_d)

    if not flagged:
        return []

    # Merge nearby flagged indices into clean chunks
    sorted_idxs = sorted(flagged.keys())
    groups: list[list[int]] = [[sorted_idxs[0]]]
    for idx in sorted_idxs[1:]:
        prev_idx = groups[-1][-1]
        gap_segs = idx - prev_idx
        gap_sec = float(a_segs[idx]["start"]) - float(a_segs[prev_idx]["end"])
        span_len = idx - groups[-1][0] + 1
        if gap_segs <= MERGE_GAP_SEGS and gap_sec <= MERGE_GAP_SEC and span_len <= MAX_CHUNK_SEGS:
            groups[-1].append(idx)
        else:
            groups.append([idx])

    chunks: list[DiffChunk] = []
    for g_idx, g in enumerate(groups):
        lo = max(0, g[0] - 1)
        hi = min(len(a_segs) - 1, g[-1] + 1)
        if hi - lo + 1 > MAX_CHUNK_SEGS:
            hi = lo + MAX_CHUNK_SEGS - 1
        edit_idxs = list(range(lo, hi + 1))
        edit_segs = [
            {"start": a_segs[i]["start"], "end": a_segs[i]["end"], "text": a_segs[i]["text"]}
            for i in edit_idxs
        ]
        # Context before / after
        ctx_b: list[dict[str, Any]] = []
        chars = 0
        for i in range(lo - 1, max(-1, lo - 1 - CTX_BEFORE_SEGS), -1):
            t = a_segs[i]["text"]
            if chars + len(t) > MAX_CTX_BEFORE_CHARS and ctx_b:
                break
            ctx_b.append({"start": a_segs[i]["start"], "end": a_segs[i]["end"], "text": t})
            chars += len(t)
        ctx_b.reverse()

        ctx_a: list[dict[str, Any]] = []
        chars = 0
        for i in range(hi + 1, min(len(a_segs), hi + 1 + CTX_AFTER_SEGS)):
            t = a_segs[i]["text"]
            if chars + len(t) > MAX_CTX_AFTER_CHARS and ctx_a:
                break
            ctx_a.append({"start": a_segs[i]["start"], "end": a_segs[i]["end"], "text": t})
            chars += len(t)

        t_lo = float(a_segs[lo]["start"]) - 2.0
        t_hi = float(a_segs[hi]["end"]) + 2.0
        b_aligned = [s for s in b_segs if s["end"] >= t_lo and s["start"] <= t_hi]
        triggers = []
        for i in g:
            triggers.extend(flagged[i])

        chunks.append(
            DiffChunk(
                id=f"{ep}:dual:{g_idx:04d}:{a_segs[lo]['start']:.2f}",
                ep=ep,
                date=date,
                editable_indices=edit_idxs,
                editable_segments=edit_segs,
                ctx_before=ctx_b,
                ctx_after=ctx_a,
                breeze_segments=b_aligned,
                triggers=triggers[:10],
                tickers=(tickers or [])[:MAX_TICKERS_IN_PROMPT],
            )
        )
    return chunks


def run_diff(
    breeze_dir: Path = BREEZE_DIR,
    transcripts_dir: Path = TRANSCRIPTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    corrections_dir: Path = CORRECTIONS_DIR,
    out_path: Path = DIFFS_FILE,
    ep_keys: Sequence[str] = (),
) -> list[DiffChunk]:
    """Compare all available Breeze-ASR-25 outputs against current transcripts."""
    t_files = {p.stem.split("_")[0]: p for p in transcripts_dir.glob("EP*.json")}
    b_files = sorted(breeze_dir.glob("EP*.json"))
    if ep_keys:
        wanted = {k.upper() for k in ep_keys}
        b_files = [p for p in b_files if p.stem.upper() in wanted]

    tickers_by_ep = load_report_tickers(reports_dir)
    all_chunks: list[DiffChunk] = []
    for bf in b_files:
        ep = bf.stem
        tf = t_files.get(ep)
        if tf is None:
            continue
        t_payload = json.loads(tf.read_text(encoding="utf-8"))
        b_payload = json.loads(bf.read_text(encoding="utf-8"))
        edited_starts = {round(float(e.start), 2) for e in load_edits(ep, corrections_dir)}
        ep_chunks = build_episode_diff_chunks(
            ep, t_payload, b_payload, tickers=tickers_by_ep.get(ep, []), edited_starts=edited_starts
        )
        all_chunks.extend(ep_chunks)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(c), ensure_ascii=False) for c in all_chunks]
    _atomic_write_text(out_path, "\n".join(lines) + ("\n" if lines else ""))
    print(f"Dual-ASR diff: {len(all_chunks)} chunks across {len(b_files)} episodes -> {out_path}")
    return all_chunks


# ---------------------------------------------------------------------------
# Dual-Hypothesis Arbitration with Qwen + Acoustic-Aware Validation
# ---------------------------------------------------------------------------


def _select_hints(text: str, hints: dict[str, str], limit: int = MAX_HINTS_IN_PROMPT) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for term, desc in hints.items():
        if term.startswith("_") or not term:
            continue
        if term in text:
            out.append((term, desc))
            if len(out) >= limit:
                break
    return out


def _trim_breeze_for_prompt(
    breeze_segs: Sequence[dict[str, Any]],
    edit_segs: Sequence[dict[str, Any]],
    max_chars: int = 1000,
) -> list[dict[str, Any]]:
    """Keep Breeze segments overlapping the editable window and cap extraneous margin text."""
    if not breeze_segs:
        return []
    if edit_segs:
        e_lo = float(edit_segs[0]["start"]) - 0.5
        e_hi = float(edit_segs[-1].get("end", edit_segs[-1]["start"])) + 0.5
        tight = [s for s in breeze_segs if float(s["end"]) >= e_lo and float(s["start"]) <= e_hi]
        segs = tight or list(breeze_segs)
    else:
        segs = list(breeze_segs)

    total = sum(len(s.get("text", "")) for s in segs)
    if total <= max_chars or not edit_segs:
        return segs

    # Trim only extraneous leading/trailing margin of first/last Breeze segments by timestamp ratio
    e_lo = float(edit_segs[0]["start"])
    e_hi = float(edit_segs[-1].get("end", edit_segs[-1]["start"]))
    out: list[dict[str, Any]] = []
    for idx, s in enumerate(segs):
        txt = s.get("text", "")
        st, en = float(s["start"]), float(s["end"])
        dur = max(0.1, en - st)
        if idx == 0 and st < e_lo - 2.0 and len(txt) > 120:
            frac = max(0.0, min(0.85, (e_lo - 2.0 - st) / dur))
            cut = int(len(txt) * frac)
            txt = "…" + txt[cut:]
        if idx == len(segs) - 1 and en > e_hi + 2.0 and len(txt) > 120:
            frac = max(0.15, min(1.0, (e_hi + 2.0 - st) / dur))
            cut = int(len(txt) * frac)
            txt = txt[:cut] + "…"
        out.append({"start": st, "end": en, "text": txt})

    # Hard cap fallback if still over budget
    budget = max_chars
    capped: list[dict[str, Any]] = []
    for s in out:
        if budget <= 0:
            break
        txt = s["text"]
        if len(txt) > budget:
            txt = txt[:budget] + "…"
        capped.append({**s, "text": txt})
        budget -= len(txt)
    return capped


def build_arbitration_prompt(chunk: dict[str, Any], hints: dict[str, str]) -> str:
    """Build side-by-side Model A vs Model B prompt for Qwen arbitration."""
    parts = [f"集數：{chunk['ep']}" + (f"（{chunk['date']}）" if chunk.get("date") else "")]
    if chunk.get("tickers"):
        parts.append("本集報告提及標的：" + "、".join(chunk["tickers"][:MAX_TICKERS_IN_PROMPT]))

    edit_segs = chunk.get("editable_segments", [])
    breeze_segs = _trim_breeze_for_prompt(chunk.get("breeze_segments", []), edit_segs)

    combined_text = " ".join([s["text"] for s in edit_segs] + [s["text"] for s in breeze_segs])
    prompt_hints = _select_hints(combined_text, hints, limit=MAX_HINTS_IN_PROMPT)
    if prompt_hints:
        parts.append("詞彙提示：\n" + "\n".join(f"- {k}：{v}" for k, v in prompt_hints))

    if chunk.get("ctx_before"):
        ctx_b_lines = [f"[{s['start']:.2f}] {s['text']}" for s in chunk["ctx_before"]]
        ctx_b_txt = "\n".join(ctx_b_lines)
        if len(ctx_b_txt) > 300:
            ctx_b_txt = "…" + ctx_b_txt[-300:]
        parts.append("[前文（僅供理解上下文，不可修改）]\n" + ctx_b_txt)

    parts.append(
        "[現行逐字稿 (Whisper large-v3) — 僅此區段可修改]\n"
        + "\n".join(f"[{s['start']:.2f}] {s['text']}" for s in edit_segs)
    )

    parts.append(
        "[對照聽寫 (Breeze-ASR-25 台灣口音模型) — 僅供參考比對語音真相，勿照抄錯字]\n"
        + "\n".join(f"[{s['start']:.2f}-{s['end']:.2f}] {s['text']}" for s in breeze_segs)
    )

    if chunk.get("ctx_after"):
        ctx_a_lines = [f"[{s['start']:.2f}] {s['text']}" for s in chunk["ctx_after"]]
        ctx_a_txt = "\n".join(ctx_a_lines)
        if len(ctx_a_txt) > 240:
            ctx_a_txt = ctx_a_txt[:240] + "…"
        parts.append("[後文（僅供理解上下文，不可修改）]\n" + ctx_a_txt)

    parts.append("請先在 check 簡述判斷（50字內），再於 edits 列出應修正項目；若現行逐字稿已正確或無把握，回傳 edits: []。")
    return "\n\n".join(parts)


def _dual_edit_key(edit: dict[str, Any]) -> tuple[float, str, str]:
    old, new = edit["from"], edit["to"]
    p, s = core_bounds(old, new)
    return (round(float(edit["start"]), 2), old[p : len(old) - s], new[p : len(new) - s])


def _call_lmstudio_arbitrate(
    prompt: str,
    url: str = DEFAULT_URL,
    model: str = DEFAULT_MODEL,
    temperature: float = PASS1_TEMP,
    timeout: float = 600.0,
) -> tuple[str, list[dict[str, Any]]]:
    body = {
        "model": model,
        "temperature": temperature,
        "max_tokens": 1024,
        "reasoning_effort": "none",
        "messages": [
            {"role": "system", "content": ARBITRATION_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "dual_asr_edits", "strict": True, "schema": EDIT_RESPONSE_SCHEMA},
        },
    }
    request = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")[:240]
        raise RuntimeError(f"HTTP {exc.code}: {detail or exc.reason}") from exc
    content = payload["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    edits = parsed.get("edits")
    if not isinstance(edits, list):
        raise ValueError(f"expected list for edits, got {type(edits).__name__}")
    return str(parsed.get("check", ""))[:200], edits


def is_backed_by_breeze(new_text: str, breeze_text: str) -> bool:
    """Check whether proposed replacement `new_text` is acoustically supported by Breeze-ASR-25."""
    nt = _norm_compare(new_text)
    bt = _norm_compare(breeze_text)
    if not nt or not bt:
        return False
    if nt in bt:
        return True
    # Check best sliding window phonetic/character similarity against Breeze text
    n = len(nt)
    if n <= 3:
        return nt in bt
    best = 0.0
    step = max(1, n // 3)
    for i in range(0, max(1, len(bt) - n + 1), step):
        win = bt[i : i + n + 4]
        sim = max(SequenceMatcher(None, nt, win).ratio(), phonetic_similarity(nt, win))
        if sim > best:
            best = sim
            if best >= 0.72:
                return True
    return best >= 0.72


def validate_dual_asr_edits(
    raw_edits: Sequence[dict[str, Any]],
    chunk: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate Qwen's dual-ASR arbitration edits with acoustic-backing awareness."""
    seg_by_start = {round(float(s["start"]), 3): s["text"] for s in chunk["editable_segments"]}
    breeze_concat = " ".join(s["text"] for s in chunk.get("breeze_segments", []))

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    used_spans: dict[float, list[tuple[int, int]]] = defaultdict(list)

    for raw in raw_edits:
        if not isinstance(raw, dict):
            continue
        start_val = raw.get("start")
        frm = str(raw.get("from", ""))
        to = str(raw.get("to", ""))
        item = {
            "start": start_val,
            "from": frm,
            "to": to,
            "confidence": str(raw.get("confidence", "medium")),
            "type": str(raw.get("type", "general")),
            "reason": str(raw.get("reason", "")),
        }

        def _reject(reason: str, sim: float = 0.0) -> None:
            rejected.append({**item, "reject_reason": reason, "similarity": round(sim, 3)})

        if not isinstance(start_val, (int, float)):
            _reject("invalid_start")
            continue
        # Match nearest editable segment within 0.05s
        matched_st = None
        for st in seg_by_start:
            if abs(st - float(start_val)) <= 0.05:
                matched_st = st
                break
        if matched_st is None:
            _reject("not_editable_segment")
            continue
        item["start"] = matched_st
        seg_text = seg_by_start[matched_st]

        if not frm or frm == to:
            _reject("empty_or_noop")
            continue
        if frm.replace("臺", "台") == to.replace("臺", "台"):
            _reject("tai_variant_only")
            continue
        if _PUNCT_WS_RE.sub("", frm) == _PUNCT_WS_RE.sub("", to):
            _reject("punct_only")
            continue

        positions = _exact_matches_with_boundary(seg_text, frm)
        spans = [(pos, pos + len(frm)) for pos in positions]
        if not spans:
            if frm in seg_text:
                _reject("word_boundary")
            else:
                _reject("not_in_segment")
            continue

        # Profanity & filler protection (unless deleting a pure hallucination sentence)
        is_full_seg_delete = (frm == seg_text and to == "")
        if not is_full_seg_delete:
            if any(bad in frm and bad not in to for bad in PROFANITY_WORDS):
                _reject("protected_profanity")
                continue
            p_idx, s_idx = core_bounds(frm, to)
            co = _PUNCT_WS_RE.sub("", frm[p_idx : len(frm) - s_idx])
            cn = _PUNCT_WS_RE.sub("", to[p_idx : len(to) - s_idx])
            if co and (
                all(ch in PARTICLES for ch in co)
                or (co in FILLERS and (not cn or cn in FILLERS or all(ch in PARTICLES for ch in cn)))
            ):
                _reject("particle_or_filler")
                continue
            if not co and (not cn or cn in FILLERS or all(ch in PARTICLES for ch in cn)):
                _reject("particle_or_filler")
                continue

        # Acoustic backing check: allow longer/non-homophone edits ONLY when backed by Breeze-ASR-25
        core_f, core_t = strip_cjk_affixes(frm, to)
        backed = is_backed_by_breeze(core_t or to, breeze_concat) if to else False
        sim = phonetic_similarity(core_f, core_t) if (core_f and core_t) else 0.0

        if backed:
            if len(frm) > MAX_RECOVERY_TO_LEN or len(to) > MAX_RECOVERY_TO_LEN:
                _reject("too_long", sim)
                continue
        else:
            if len(frm) > MAX_NORMAL_FROM_LEN or len(to) > MAX_NORMAL_TO_LEN:
                _reject("too_long", sim)
                continue
            if not is_full_seg_delete and sim < 0.55:
                _reject("not_backed_or_similar", sim)
                continue

        # Check overlap against already-accepted edits in same segment
        span = None
        for cand_span in spans:
            if all(cand_span[1] <= a or cand_span[0] >= b for a, b in used_spans[matched_st]):
                span = cand_span
                break
        if span is None:
            _reject("overlap", sim)
            continue

        used_spans[matched_st].append(span)
        accepted.append({**item, "similarity": round(sim, 3), "breeze_backed": backed})

    return accepted, rejected


def _call_lmstudio_with_retry(
    prompt: str,
    url: str = DEFAULT_URL,
    model: str = DEFAULT_MODEL,
    temperature: float = PASS1_TEMP,
    attempts: int = 3,
) -> tuple[str, list[dict[str, Any]]]:
    last: Exception | None = None
    for attempt in range(max(1, attempts)):
        try:
            return _call_lmstudio_arbitrate(prompt, url=url, model=model, temperature=temperature)
        except Exception as exc:
            last = exc
            if attempt + 1 < attempts:
                time.sleep(3 * (attempt + 1))
    assert last is not None
    raise last


def arbitrate_chunk(
    chunk: dict[str, Any],
    hints: dict[str, str],
    url: str = DEFAULT_URL,
    model: str = DEFAULT_MODEL,
    confirm: bool = True,
) -> dict[str, Any]:
    """Run Qwen dual-hypothesis arbitration on one disagreement chunk."""
    prompt = build_arbitration_prompt(chunk, hints)
    t0 = time.time()
    try:
        check1, raw1 = _call_lmstudio_with_retry(prompt, url=url, model=model, temperature=PASS1_TEMP)
        acc1, rej1 = validate_dual_asr_edits(raw1, chunk)
        if confirm and acc1:
            _, raw2 = _call_lmstudio_with_retry(prompt, url=url, model=model, temperature=PASS2_TEMP)
            acc2, _ = validate_dual_asr_edits(raw2, chunk)
            keys2 = {_dual_edit_key(e) for e in acc2}
            for e in acc1:
                e["agreed"] = _dual_edit_key(e) in keys2
        else:
            for e in acc1:
                e["agreed"] = not confirm
        return {
            "id": chunk["id"],
            "ep": chunk["ep"],
            "model": model,
            "check": check1,
            "elapsed": round(time.time() - t0, 2),
            "edits": acc1,
            "rejected": rej1,
            "error": None,
        }
    except Exception as exc:
        return {
            "id": chunk["id"],
            "ep": chunk["ep"],
            "model": model,
            "elapsed": round(time.time() - t0, 2),
            "edits": [],
            "rejected": [],
            "error": str(exc),
        }


def run_arbitrate(
    diffs_path: Path = DIFFS_FILE,
    out_path: Path = ARBITRATED_FILE,
    url: str = DEFAULT_URL,
    model: str = DEFAULT_MODEL,
    confirm: bool = True,
    workers: int = 2,
    limit: int = 0,
    dry_run: bool = False,
    hints_path: Path | None = None,
) -> None:
    """Resumably arbitrate all Dual-ASR disagreement chunks with local Qwen."""
    chunks = [json.loads(line) for line in diffs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    done_ids = {r["id"] for r in read_rows(out_path) if not r.get("error")}
    todo = [c for c in chunks if c["id"] not in done_ids]
    if limit > 0:
        todo = todo[:limit]

    print(f"Dual-ASR arbitrate: total={len(chunks)}, already_done={len(done_ids)}, todo={len(todo)}", flush=True)
    if dry_run or not todo:
        return

    resolved_hints = hints_path if hints_path is not None else (QUEUE_DIR / HINTS)
    hints = load_hints(resolved_hints) if resolved_hints.is_file() else {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    completed = 0
    total_edits = 0
    total_agreed = 0
    total_errors = 0
    t_start = time.time()
    pool = ThreadPoolExecutor(max_workers=max(1, workers))

    try:
        with out_path.open("a", encoding="utf-8", newline="\n") as fh:
            pending = {}
            it = iter(todo)
            for _ in range(min(len(todo), max(1, workers) * 2)):
                c = next(it, None)
                if c is not None:
                    pending[pool.submit(arbitrate_chunk, c, hints, url, model, confirm)] = c
            while pending:
                done_futs, _ = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    pending.pop(fut)
                    res = fut.result()
                    with lock:
                        fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                        fh.flush()
                        completed += 1
                        if res.get("error"):
                            total_errors += 1
                            if total_errors <= 3:
                                print(f"  ! error on {res['id']}: {res['error']}", file=sys.stderr, flush=True)
                        else:
                            eds = res.get("edits", [])
                            total_edits += len(eds)
                            total_agreed += sum(1 for e in eds if e.get("agreed") is True)
                        if completed % 10 == 0 or completed == len(todo):
                            rate = completed / max(0.01, time.time() - t_start)
                            eta = (len(todo) - completed) / max(1e-6, rate) / 60.0
                            print(
                                f"  [{completed}/{len(todo)}] edits={total_edits} agreed={total_agreed} "
                                f"errs={total_errors} ({rate:.2f} chunks/s, ETA={eta:.1f}m)",
                                flush=True,
                            )
                    nxt = next(it, None)
                    if nxt is not None:
                        pending[pool.submit(arbitrate_chunk, nxt, hints, url, model, confirm)] = nxt
    except KeyboardInterrupt:
        print(
            f"\nInterrupted after {completed}/{len(todo)} chunks (progress saved). Re-run to resume.",
            flush=True,
        )
        pool.shutdown(wait=False, cancel_futures=True)
        os._exit(130)
    else:
        pool.shutdown(wait=True)


def report_dual_asr(arbitrated_path: Path = ARBITRATED_FILE) -> dict[str, int]:
    """Summarize Dual-ASR arbitration results."""
    latest: dict[str, dict[str, Any]] = {}
    errors = 0
    for row in read_rows(arbitrated_path):
        if row.get("error"):
            errors += 1
        else:
            latest[row["id"]] = row
    edits = [e for r in latest.values() for e in r.get("edits", [])]
    rejected = [e for r in latest.values() for e in r.get("rejected", [])]
    agreed = sum(1 for e in edits if e.get("agreed") is True)
    backed = sum(1 for e in edits if e.get("breeze_backed") is True)
    print(f"Dual-ASR report ({arbitrated_path}): chunks_done={len(latest)}, errors={errors}")
    print(f"  edits={len(edits)} (agreed={agreed}, breeze_backed={backed}) | rejected={len(rejected)}")
    if rejected:
        print("  rejected reasons:", dict(Counter(e.get("reject_reason", "unknown") for e in rejected)))
    return {"chunks": len(latest), "errors": errors, "edits": len(edits), "agreed": agreed}


# ---------------------------------------------------------------------------
# Report & Apply Overlays
# ---------------------------------------------------------------------------


def apply_dual_asr(
    arbitrated_path: Path = ARBITRATED_FILE,
    review_path: Path = REVIEW_FILE,
    transcripts_dir: Path = TRANSCRIPTS_DIR,
    corrections_dir: Path = CORRECTIONS_DIR,
    write: bool = False,
    agreed_only: bool = False,
) -> dict[str, int]:
    """Apply reviewed Dual-ASR arbitration edits into data/corrections/EP*.jsonl."""
    overrides: dict[str, Any] = {}
    if review_path.is_file():
        overrides = json.loads(review_path.read_text(encoding="utf-8"))

    # Deduplicate by chunk id (keep latest non-error row)
    rows_by_id: dict[str, dict[str, Any]] = {}
    for row in read_rows(arbitrated_path):
        if not row.get("error"):
            rows_by_id[row["id"]] = row

    by_ep: dict[str, list[tuple[str, dict[str, Any], str]]] = defaultdict(list)
    for cid, row in rows_by_id.items():
        model = row.get("model", DEFAULT_MODEL)
        for idx, e in enumerate(row.get("edits", [])):
            eid = f"{cid}#{idx}"
            if eid in overrides:
                ov = overrides[eid]
                if ov is None or ov is False or ov == "reject":
                    continue
                if isinstance(ov, str):
                    e = {**e, "to": ov}
            elif agreed_only and not e.get("agreed", True):
                continue
            by_ep[row["ep"]].append((eid, e, model))

    t_files = {p.stem.split("_")[0]: p for p in transcripts_dir.glob("EP*.json")}
    stats = Counter()

    for ep, items in sorted(by_ep.items()):
        tf = t_files.get(ep)
        if tf is None:
            continue
        payload = json.loads(tf.read_text(encoding="utf-8"))
        segs = payload["segments"]
        edits = load_edits(ep, corrections_dir)
        ep_added = 0
        for eid, e, model in items:
            s = min(segs, key=lambda x: abs(float(x["start"]) - float(e["start"])))
            if abs(float(s["start"]) - float(e["start"])) > 0.1:
                stats["stale"] += 1
                continue
            frm, to = e["from"], e["to"]
            if frm not in s["text"]:
                stats["already_or_stale"] += 1
                continue
            new_text = s["text"].replace(frm, to, 1)
            if new_text == s["text"]:
                continue
            new_edits = record_change(
                edits, s, new_text, source=f"dual_asr:breeze25+{model}", note=e.get("reason", "")
            )
            s["text"] = new_text
            ep_added += len(new_edits)
            stats["applied"] += 1
        if write and ep_added:
            save_edits(ep, edits, corrections_dir)
            stats["episodes_written"] += 1

    print(f"Dual-ASR apply (write={write}): {dict(stats)}")
    return dict(stats)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dual-ASR (Breeze-ASR-25 vs Whisper large-v3) cross-check")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("transcribe", help="Stream-download and transcribe episodes with Breeze-ASR-25")
    p_tr.add_argument("--ep", nargs="*", default=[], help="Specific episode keys (e.g. EP720 EP719)")
    p_tr.add_argument("--range", type=float, nargs=2, metavar=("START", "END"))
    p_tr.add_argument("--limit", type=int, default=0)
    p_tr.add_argument("--newest-first", action="store_true")
    p_tr.add_argument("--model-path", type=str, default=None)
    p_tr.add_argument("--compute-type", default="float16")
    p_tr.add_argument("--batch-size", type=int, default=16)
    p_tr.add_argument("--beam-size", type=int, default=5)
    p_tr.add_argument("--keep-audio", action="store_true")
    p_tr.add_argument("--force", action="store_true")
    p_tr.add_argument("--audio-dir", type=Path, default=None, help="Optional dir with pre-downloaded MP3s")

    p_df = sub.add_parser("diff", help="Align Breeze-ASR-25 against current transcripts and emit disagreements")
    p_df.add_argument("--ep", nargs="*", default=[])
    p_df.add_argument("--out", type=Path, default=DIFFS_FILE)

    p_ar = sub.add_parser("arbitrate", help="Arbitrate Dual-ASR disagreements with local Qwen")
    p_ar.add_argument("--diffs", type=Path, default=DIFFS_FILE)
    p_ar.add_argument("--out", type=Path, default=ARBITRATED_FILE)
    p_ar.add_argument("--url", default=DEFAULT_URL)
    p_ar.add_argument("--model", default=DEFAULT_MODEL)
    p_ar.add_argument("--confirm", action="store_true")
    p_ar.add_argument("--workers", type=int, default=2)
    p_ar.add_argument("--limit", type=int, default=0)
    p_ar.add_argument("--dry-run", action="store_true")

    p_rp = sub.add_parser("report", help="Summarize Dual-ASR arbitration results")
    p_rp.add_argument("--out", type=Path, default=ARBITRATED_FILE)

    p_ap = sub.add_parser("apply", help="Write reviewed Dual-ASR arbitration edits into overlays")
    p_ap.add_argument("--write", action="store_true")
    p_ap.add_argument("--agreed-only", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "transcribe":
        eps = select_manifest_episodes(
            ep_keys=args.ep,
            ep_range=tuple(args.range) if args.range else None,
            limit=args.limit,
            newest_first=args.newest_first,
        )
        run_transcribe(
            eps,
            model_path=args.model_path,
            compute_type=args.compute_type,
            batch_size=args.batch_size,
            beam_size=args.beam_size,
            keep_audio=args.keep_audio,
            force=args.force,
            audio_dir=args.audio_dir,
        )
        return 0
    if args.cmd == "diff":
        run_diff(ep_keys=args.ep, out_path=args.out)
        return 0
    if args.cmd == "arbitrate":
        run_arbitrate(
            diffs_path=args.diffs,
            out_path=args.out,
            url=args.url,
            model=args.model,
            confirm=args.confirm,
            workers=args.workers,
            limit=args.limit,
            dry_run=args.dry_run,
        )
        return 0
    if args.cmd == "report":
        report_dual_asr(arbitrated_path=args.out)
        return 0
    if args.cmd == "apply":
        apply_dual_asr(write=args.write, agreed_only=args.agreed_only)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
