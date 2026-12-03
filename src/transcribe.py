"""Dual-backend audio transcription (faster-whisper CUDA / mlx-whisper) with OpenCC & glossary."""

from __future__ import annotations

import ctypes
import functools
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import site
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from opencc import OpenCC

from src.config import (
    AUDIO_PREPROCESS_FILTERS,
    CORRECTIONS_DIR,
    DEFAULT_AUDIO_PREPROCESS_FILTER,
    DEFAULT_MODEL,
    FASTER_WHISPER_DEFAULT_BEAM_SIZE,
    FASTER_WHISPER_DEFAULT_BEST_OF,
    FASTER_WHISPER_DEFAULT_MODEL,
    FASTER_WHISPER_DEFAULT_PATIENCE,
    GLOSSARY_PATH,
    HIGH_ACCURACY_MODEL,
    LOW_CONFIDENCE_SEG_LOGPROB,
    LOW_CONFIDENCE_WORD_PROB,
    MAX_CONSECUTIVE_DUPLICATE_SEGMENTS,
    MAX_LONG_SPEECH_GAPS,
    MAX_SINGLE_SPEECH_GAP_SECONDS,
    MAX_UNEXPLAINED_SPEECH_GAP_SECONDS,
    MIN_CHARS_PER_MINUTE,
    MIN_DURATION_COVERAGE_RATIO,
    OPENCC_CONFIG,
    PREPROCESS_AUDIO_DEFAULT,
    SHM_MIN_FREE_BYTES,
    TRANSCRIBE_BACKENDS,
    TRANSCRIPTS_DIR,
)
from src.corrections import OverlayReport, apply_overlay, episode_key, load_edits
from src.fetch_rss import Episode, parse_duration_seconds

_FASTER_WHISPER_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}
_CUDA_LIBS_PRELOADED = False


@dataclass(frozen=True)
class Glossary:
    """Loaded prompts, hotwords, deterministic replacements, and context-sensitive terms."""

    initial_prompt: str
    exact_replacements: dict[str, str]
    context_watch_terms: list[dict[str, str]]
    era_initial_prompts: list[dict[str, Any]] = field(default_factory=list)
    hotwords: list[str] = field(default_factory=list)
    era_hotwords: list[dict[str, Any]] = field(default_factory=list)
    word_replacements: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TranscriptQualityReport:
    """Quality verification result for a generated transcript."""

    ok: bool
    segment_count: int
    total_chars: int
    last_end_seconds: float
    expected_duration_seconds: int
    coverage_ratio: float | None
    chars_per_minute: float | None
    max_consecutive_duplicates: int
    low_confidence_count: int
    warnings: list[str]
    max_gap_seconds: float = 0.0


def load_glossary(path: Path = GLOSSARY_PATH) -> Glossary:
    """Load glossary configuration from JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return Glossary(
        initial_prompt=data.get("initial_prompt", ""),
        exact_replacements=dict(data.get("exact_replacements", {})),
        context_watch_terms=list(data.get("context_watch_terms", [])),
        era_initial_prompts=list(data.get("era_initial_prompts", [])),
        hotwords=list(data.get("hotwords", [])),
        era_hotwords=list(data.get("era_hotwords", [])),
        word_replacements=dict(data.get("word_replacements", {})),
    )


def _extract_year(published: str) -> int | None:
    """Extract 4-digit publication year from YYYY-MM-DD string."""
    if not published or len(published) < 4:
        return None
    head = published[:4]
    return int(head) if head.isdigit() else None


def select_initial_prompt(glossary: Glossary, published: str = "") -> str:
    """Pick an era-tailored initial_prompt if available, else fall back to default."""
    year = _extract_year(published)
    if year is not None:
        for item in glossary.era_initial_prompts:
            start_y = int(item.get("start_year", 0))
            end_y = int(item.get("end_year", 9999))
            prompt = str(item.get("prompt", "")).strip()
            if prompt and start_y <= year <= end_y:
                return prompt
    return glossary.initial_prompt


def select_hotwords(glossary: Glossary, published: str = "") -> str:
    """Build a concise space-separated hotwords string for faster-whisper."""
    words: list[str] = []
    seen: set[str] = set()

    def _add(items: list[str]) -> None:
        for w in items:
            cleaned = str(w).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                words.append(cleaned)

    _add(glossary.hotwords)
    year = _extract_year(published)
    if year is not None:
        for item in glossary.era_hotwords:
            start_y = int(item.get("start_year", 0))
            end_y = int(item.get("end_year", 9999))
            if start_y <= year <= end_y:
                _add(list(item.get("words", [])))
    return " ".join(words)


def detect_backend(backend: str = "auto") -> str:
    """Resolve transcription backend ('mlx' or 'faster-whisper')."""
    choice = (backend or "auto").strip().lower()
    if choice not in TRANSCRIBE_BACKENDS:
        raise ValueError(f"Unsupported backend: {backend!r}. Expected one of {TRANSCRIBE_BACKENDS}")
    if choice != "auto":
        return choice

    has_mlx = importlib.util.find_spec("mlx_whisper") is not None
    has_fw = importlib.util.find_spec("faster_whisper") is not None

    if platform.system() == "Darwin" and has_mlx:
        return "mlx"
    if has_fw:
        return "faster-whisper"
    if has_mlx:
        return "mlx"
    raise RuntimeError(
        "找不到可用的 Whisper 後端（faster-whisper 或 mlx-whisper）。"
        "請先安裝 requirements-cuda.txt 或 requirements.txt。"
    )


def resolve_default_model(backend: str, model: str | None = None) -> str:
    """Return explicit model or the appropriate high-accuracy default for the backend."""
    if model:
        return model
    resolved = detect_backend(backend)
    if resolved == "faster-whisper":
        return FASTER_WHISPER_DEFAULT_MODEL
    return HIGH_ACCURACY_MODEL


def preload_nvidia_cuda_libs() -> list[Path]:
    """Preload pip-installed NVIDIA cuBLAS/cuDNN shared libraries via RTLD_GLOBAL on Linux.

    This ensures CTranslate2 finds libcudnn_ops.so.9 / libcublas.so.12 even when
    LD_LIBRARY_PATH was not exported by a wrapper shell script.
    """
    global _CUDA_LIBS_PRELOADED
    if _CUDA_LIBS_PRELOADED:
        return []
    if platform.system() == "Windows":
        _CUDA_LIBS_PRELOADED = True
        return _add_windows_nvidia_dll_dirs()
    if platform.system() != "Linux":
        return []

    search_roots: list[Path] = []
    for sp in site.getsitepackages():
        nvidia_dir = Path(sp) / "nvidia"
        if nvidia_dir.is_dir():
            search_roots.append(nvidia_dir)
    venv_lib = Path(sys.prefix) / "lib"
    if venv_lib.is_dir():
        for nvidia_dir in venv_lib.glob("python*/site-packages/nvidia"):
            if nvidia_dir.is_dir() and nvidia_dir not in search_roots:
                search_roots.append(nvidia_dir)

    priority_patterns = (
        "cublas/lib/libcublasLt.so.12",
        "cublas/lib/libcublas.so.12",
        "cudnn/lib/libcudnn.so.9",
        "cudnn/lib/libcudnn_ops.so.9",
        "cudnn/lib/libcudnn_cnn.so.9",
        "cudnn/lib/libcudnn_adv.so.9",
        "cudnn/lib/libcudnn_graph.so.9",
        "cudnn/lib/libcudnn_engines_precompiled.so.9",
        "cudnn/lib/libcudnn_engines_runtime_compiled.so.9",
        "cudnn/lib/libcudnn_heuristic.so.9",
    )
    loaded: list[Path] = []
    for root in search_roots:
        for rel in priority_patterns:
            so_path = root / rel
            if so_path.exists():
                try:
                    ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)
                    loaded.append(so_path)
                except OSError:
                    pass
    _CUDA_LIBS_PRELOADED = True
    return loaded


def _add_windows_nvidia_dll_dirs() -> list[Path]:
    """Windows: make pip-installed cuBLAS/cuDNN DLLs (site-packages/nvidia/*/bin) findable.

    CTranslate2 loads cublas64_12.dll / cudnn*64_9.dll lazily, so the directories go on both
    the DLL search path and PATH before faster_whisper is imported.
    """
    dirs: list[Path] = []
    for sp in [*site.getsitepackages(), str(Path(sys.prefix) / "Lib" / "site-packages")]:
        for bin_dir in sorted(Path(sp).glob("nvidia/*/bin")):
            if bin_dir.is_dir() and bin_dir not in dirs:
                dirs.append(bin_dir)
    for bin_dir in dirs:
        os.add_dll_directory(str(bin_dir))
    if dirs:
        os.environ["PATH"] = os.pathsep.join([*map(str, dirs), os.environ.get("PATH", "")])
    return dirs


def cleanup_stale_shm_wavs(shm_dir: Path = Path("/dev/shm")) -> list[Path]:
    """Remove leftover gooaye_<pid>_*.wav files in /dev/shm owned by dead processes."""
    removed: list[Path] = []
    if not shm_dir.is_dir():
        return removed
    pid_re = re.compile(r"^gooaye_(\d+)_.*\.wav$")
    for wav in shm_dir.glob("gooaye_*.wav"):
        m = pid_re.match(wav.name)
        if not m:
            continue
        pid = int(m.group(1))
        if pid == os.getpid():
            continue
        # On Linux, /proc/<pid> disappears once the process terminates
        if not Path(f"/proc/{pid}").exists():
            try:
                wav.unlink()
                removed.append(wav)
            except OSError:
                pass
    return removed


def build_ffmpeg_preprocess_cmd(
    audio_path: Path,
    wav_path: Path,
    audio_filter: str = DEFAULT_AUDIO_PREPROCESS_FILTER,
) -> list[str]:
    """Build ffmpeg CLI arguments for 16kHz mono PCM WAV conversion."""
    flt = (audio_filter or "none").strip().lower()
    if flt not in AUDIO_PREPROCESS_FILTERS:
        raise ValueError(
            f"Unsupported audio_filter: {audio_filter!r}. Expected one of {AUDIO_PREPROCESS_FILTERS}"
        )
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
    ]
    if flt == "highpass":
        cmd.extend(["-af", "highpass=f=80"])
    elif flt == "loudnorm":
        cmd.extend(["-af", "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11"])
    cmd.extend(["-c:a", "pcm_s16le", str(wav_path)])
    return cmd


def preprocess_audio_to_wav(
    audio_path: Path,
    slug: str,
    audio_filter: str = DEFAULT_AUDIO_PREPROCESS_FILTER,
    work_dir: Path | None = None,
) -> Path:
    """Decode audio to 16kHz mono PCM WAV, preferring /dev/shm when space permits."""
    target_dir = work_dir
    if target_dir is None:
        shm = Path("/dev/shm")
        if shm.is_dir():
            try:
                if shutil.disk_usage(shm).free >= SHM_MIN_FREE_BYTES:
                    target_dir = shm
            except OSError:
                pass
    if target_dir is None:
        target_dir = Path(tempfile.gettempdir())

    target_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(f"{slug}:{audio_path}".encode("utf-8")).hexdigest()[:10]
    wav_path = target_dir / f"gooaye_{os.getpid()}_{digest}.wav"
    cmd = build_ffmpeg_preprocess_cmd(audio_path, wav_path, audio_filter=audio_filter)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size == 0:
        if wav_path.exists():
            wav_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg 音訊預處理失敗 ({audio_path.name}): {result.stderr.strip() or result.returncode}"
        )
    return wav_path


def format_timestamp(seconds: float) -> str:
    """Format seconds into [mm:ss] (zero-padded minutes, supports >=60 min)."""
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    return f"{minutes:02d}:{secs:02d}"


_CJK_CHAR = r"\u4e00-\u9fff\u3400-\u4dbf"
_HALF_COMMA_CJK = re.compile(
    rf"(?<=[{_CJK_CHAR}》」』）]),|,(?=[{_CJK_CHAR}《「『（])"
)
_HALF_QUESTION_CJK = re.compile(rf"(?<=[{_CJK_CHAR}》」』）])\?")
_HALF_EXCLAIM_CJK = re.compile(rf"(?<=[{_CJK_CHAR}》」』）])!")
_TRAILING_QUESTION_IN_CJK = re.compile(r"\?(\s*)$")
_HAS_CJK_RE = re.compile(rf"[{_CJK_CHAR}]")
_SENTENCE_END_CHARS = ("。", "！", "？", ".", "!", "?")
_SOFT_BREAK_CHARS = ("，", "、", "：", "；", ",", ":", ";")


def _is_word_char(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


@functools.lru_cache(maxsize=8)
def _word_rule_pattern(keys: tuple[str, ...]) -> re.Pattern[str]:
    parts = []
    for key in sorted(keys, key=len, reverse=True):
        part = re.escape(key)
        if _is_word_char(key[0]):
            part = r"(?<![A-Za-z0-9])" + part
        if _is_word_char(key[-1]):
            part += r"(?![A-Za-z0-9])"
        parts.append(part)
    return re.compile("|".join(parts))


def apply_word_replacements(text: str, replacements: dict[str, str]) -> str:
    """Apply ``K -> V`` rules in one left-to-right pass, longest key first.

    A key that starts or ends with a Latin letter/digit only matches where that edge is not
    glued to another Latin letter/digit (``Ida`` never matches inside ``Florida``). Output of
    one rule is never rescanned, so ``Marvel -> Marvell`` cannot cascade.
    """
    keys = tuple(k for k in replacements if k)
    if not keys or not text:
        return text
    return _word_rule_pattern(keys).sub(lambda m: replacements[m.group(0)], text)


def normalize_segment_text(
    text: str,
    converter: OpenCC,
    exact_replacements: dict[str, str],
    word_replacements: dict[str, str] | None = None,
) -> str:
    """Convert text to Taiwan Traditional Chinese, normalize punctuation, and apply replacements.

    ``exact_replacements`` are hand-curated plain substring swaps; ``word_replacements`` are the
    dictionary rules mined from accepted corrections (see ``src/mine_rules.py``).
    """
    cleaned = text.strip()
    if not cleaned:
        return ""
    converted = converter.convert(cleaned)
    converted = _HALF_COMMA_CJK.sub("，", converted)
    converted = _HALF_QUESTION_CJK.sub("？", converted)
    converted = _HALF_EXCLAIM_CJK.sub("！", converted)
    if _HAS_CJK_RE.search(converted) and "://" not in converted:
        converted = _TRAILING_QUESTION_IN_CJK.sub(r"？\1", converted)
    return apply_replacements(converted, exact_replacements, word_replacements)


def apply_replacements(
    text: str,
    exact_replacements: dict[str, str],
    word_replacements: dict[str, str] | None = None,
) -> str:
    """The glossary's substitution step of ``normalize_segment_text`` on its own."""
    # Apply longest keys first to avoid partial substring collisions.
    for wrong in sorted(exact_replacements, key=len, reverse=True):
        if wrong in text:
            text = text.replace(wrong, exact_replacements[wrong])
    if word_replacements:
        text = apply_word_replacements(text, word_replacements)
    return text


def glossary_rebase(glossary: Glossary):
    """Rebase function for ``corrections.apply_overlay``: the glossary replacements as text -> text."""
    return lambda text: apply_replacements(text, glossary.exact_replacements, glossary.word_replacements)


def postprocess_segments(
    raw_segments: list[dict[str, Any]],
    glossary: Glossary,
    converter: OpenCC | None = None,
) -> list[dict[str, Any]]:
    """Normalize Whisper segments with timestamps, OpenCC(s2tw), and replacements."""
    cc = converter or OpenCC(OPENCC_CONFIG)
    processed: list[dict[str, Any]] = []
    for seg in raw_segments:
        raw_text = str(seg.get("text") or "").strip()
        if not raw_text:
            continue
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        normalized = normalize_segment_text(
            raw_text, cc, glossary.exact_replacements, glossary.word_replacements
        )
        if not normalized:
            continue
        entry: dict[str, Any] = {
            "start": round(start, 3),
            "end": round(end, 3),
            "timestamp": format_timestamp(start),
            "text": normalized,
            "raw_text": raw_text,
        }
        if "avg_logprob" in seg and seg["avg_logprob"] is not None:
            entry["avg_logprob"] = round(float(seg["avg_logprob"]), 3)
        if "no_speech_prob" in seg and seg["no_speech_prob"] is not None:
            entry["no_speech_prob"] = round(float(seg["no_speech_prob"]), 3)
        if "min_word_prob" in seg and seg["min_word_prob"] is not None:
            entry["min_word_prob"] = round(float(seg["min_word_prob"]), 3)
        if seg.get("low_confidence_words"):
            entry["low_confidence_words"] = seg["low_confidence_words"]
        processed.append(entry)
    return processed


def extract_low_confidence_segments(
    segments: list[dict[str, Any]],
    word_prob_threshold: float = LOW_CONFIDENCE_WORD_PROB,
    seg_logprob_threshold: float = LOW_CONFIDENCE_SEG_LOGPROB,
) -> list[dict[str, Any]]:
    """Collect segments with low word probability or low average logprob for review."""
    flagged: list[dict[str, Any]] = []
    for seg in segments:
        avg_lp = seg.get("avg_logprob")
        min_wp = seg.get("min_word_prob")
        low_words = seg.get("low_confidence_words") or []

        lp_trigger = avg_lp is not None and float(avg_lp) < seg_logprob_threshold
        wp_trigger = (min_wp is not None and float(min_wp) < word_prob_threshold) or bool(low_words)

        if lp_trigger or wp_trigger:
            item: dict[str, Any] = {
                "timestamp": seg["timestamp"],
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
            }
            if avg_lp is not None:
                item["avg_logprob"] = avg_lp
            if min_wp is not None:
                item["min_word_prob"] = min_wp
            if low_words:
                item["low_confidence_words"] = low_words
            flagged.append(item)
    return flagged


def _join_segment_texts(parts: list[str]) -> str:
    """Join consecutive segment strings cleanly across CJK and Latin boundaries."""
    joined = ""
    for part in parts:
        chunk = part.strip()
        if not chunk:
            continue
        if not joined:
            joined = chunk
            continue
        if joined[-1].isascii() and joined[-1].isalnum() and chunk[0].isascii() and chunk[0].isalnum():
            joined += " " + chunk
        else:
            joined += chunk
    return joined


def group_segments_into_paragraphs(
    segments: list[dict[str, Any]],
    max_chars: int = 200,
    max_seconds: float = 35.0,
    pause_threshold: float = 1.5,
    hard_max_chars: int = 380,
    hard_max_seconds: float = 60.0,
) -> list[dict[str, str]]:
    """Group granular Whisper segments into readable paragraphs with start timestamps.

    Enforces hard character and duration caps so punctuation-sparse passages
    never collapse into multi-minute timestamp-free walls of text.
    """
    paragraphs: list[dict[str, str]] = []
    buf_texts: list[str] = []
    para_start_ts = ""
    para_start_sec = 0.0
    prev_end_sec = 0.0
    buf_len = 0

    def flush() -> None:
        nonlocal buf_texts, para_start_ts, buf_len
        if buf_texts:
            paragraphs.append(
                {
                    "timestamp": para_start_ts,
                    "text": _join_segment_texts(buf_texts),
                }
            )
            buf_texts = []
            para_start_ts = ""
            buf_len = 0

    for seg in segments:
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        ts = str(seg.get("timestamp") or format_timestamp(start))

        if not buf_texts:
            para_start_ts = ts
            para_start_sec = start
            buf_texts.append(text)
            buf_len = len(text)
            prev_end_sec = end
            continue

        prev_text = buf_texts[-1]
        gap = start - prev_end_sec
        elapsed = start - para_start_sec
        ends_sentence = prev_text.endswith(_SENTENCE_END_CHARS)
        ends_soft = prev_text.endswith(_SOFT_BREAK_CHARS)

        should_break = (
            gap >= pause_threshold
            or (ends_sentence and (buf_len >= max_chars or elapsed >= max_seconds))
            or (ends_soft and buf_len >= max_chars + 120)
            or (gap >= 0.45 and (buf_len >= max_chars + 80 or elapsed >= max_seconds + 10.0))
            or buf_len >= hard_max_chars
            or elapsed >= hard_max_seconds
        )
        if should_break:
            flush()
            para_start_ts = ts
            para_start_sec = start

        buf_texts.append(text)
        buf_len += len(text)
        prev_end_sec = end

    flush()
    return paragraphs


def render_transcript_markdown(
    episode: Episode,
    segments: list[dict[str, Any]],
    model: str,
    condition_on_previous_text: bool,
    elapsed_seconds: float,
    glossary: Glossary,
    backend: str = "",
    beam_size: int | None = None,
    low_confidence_count: int | None = None,
) -> str:
    """Render transcript paragraphs and metadata as clean, readable Markdown."""
    paragraphs = group_segments_into_paragraphs(segments)
    model_desc = f"`{model}`"
    if backend:
        model_desc += f" ({backend}"
        if beam_size is not None:
            model_desc += f", beam={beam_size}"
        model_desc += ")"

    lines = [
        f"# {episode.title}",
        "",
        "## 基本資訊",
        "",
        "| 項目 | 內容 |",
        "| :--- | :--- |",
        f"| **發布日期** | {episode.published} |",
        f"| **節目時長** | {episode.duration} |",
        f"| **使用模型** | {model_desc} |",
        f"| **前後文關聯 (`condition_on_previous_text`)** | `{condition_on_previous_text}` |",
        f"| **轉錄耗時** | {elapsed_seconds:.1f} 秒 |",
        f"| **分段 / 段落數** | {len(segments)} 段 / {len(paragraphs)} 段落 |",
    ]
    if low_confidence_count is not None:
        lines.append(f"| **低信心待複核片段** | {low_confidence_count} 段 |")
    lines.append(f"| **音檔連結** | {episode.audio_url} |")
    if episode.link:
        lines.append(f"| **節目頁面** | {episode.link} |")

    if glossary.context_watch_terms:
        lines.extend(
            [
                "",
                "## 語意校對重點詞表（AI 分析階段複核用）",
                "",
            ]
        )
        for item in glossary.context_watch_terms:
            suspect = item.get("suspect", "")
            candidate = item.get("candidate", "")
            note = item.get("note", "")
            lines.append(f"- **`{suspect}` → `{candidate}`**：{note}")

    lines.extend(["", "---", "", "## 逐字稿內容", ""])
    for para in paragraphs:
        lines.append(f"**[{para['timestamp']}]** {para['text']}")
        lines.append("")
    return "\n".join(lines)


def _atomic_write_text(path: Path, content: str) -> None:
    """Write UTF-8 text atomically via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _get_faster_whisper_model(
    model_name: str,
    device: str = "cuda",
    compute_type: str = "float16",
) -> Any:
    """Load and cache a faster-whisper WhisperModel singleton per process."""
    key = (model_name, device, compute_type)
    cached = _FASTER_WHISPER_MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    preload_nvidia_cuda_libs()
    from faster_whisper import WhisperModel

    model_obj = WhisperModel(model_name, device=device, compute_type=compute_type)
    _FASTER_WHISPER_MODEL_CACHE[key] = model_obj
    return model_obj


def convert_faster_whisper_segments(
    segments_iter: Any,
    word_prob_threshold: float = LOW_CONFIDENCE_WORD_PROB,
) -> list[dict[str, Any]]:
    """Materialize faster-whisper segment generator into normalized dict list."""
    raw_segments: list[dict[str, Any]] = []
    for seg in segments_iter:
        entry: dict[str, Any] = {
            "start": float(seg.start),
            "end": float(seg.end),
            "text": str(seg.text or ""),
            "avg_logprob": float(seg.avg_logprob),
            "no_speech_prob": float(getattr(seg, "no_speech_prob", 0.0)),
        }
        words = getattr(seg, "words", None)
        if words:
            probs: list[float] = []
            low_words: list[dict[str, Any]] = []
            for w in words:
                prob = float(getattr(w, "probability", 1.0))
                probs.append(prob)
                word_txt = str(getattr(w, "word", "")).strip()
                if word_txt and prob < word_prob_threshold:
                    low_words.append(
                        {
                            "word": word_txt,
                            "start": round(float(getattr(w, "start", seg.start)), 2),
                            "prob": round(prob, 3),
                        }
                    )
            if probs:
                entry["min_word_prob"] = min(probs)
            if low_words:
                entry["low_confidence_words"] = low_words
        raw_segments.append(entry)
    return raw_segments


def load_audio_as_float32(audio_path: Path) -> Any:
    """Load 16kHz mono PCM WAV (or decode arbitrary audio via ffmpeg pipe) to float32 numpy array.

    Passing a float32 ndarray directly to faster-whisper skips PyAV decoding overhead
    and avoids version incompatibilities with newer PyAV releases.
    """
    import numpy as np

    if audio_path.suffix.lower() == ".wav":
        with wave.open(str(audio_path), "rb") as wf:
            if wf.getnchannels() == 1 and wf.getframerate() == 16000 and wf.getsampwidth() == 2:
                raw_pcm = wf.readframes(wf.getnframes())
                return np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(
            f"ffmpeg 音訊解碼失敗 ({audio_path.name}): "
            f"{proc.stderr.decode('utf-8', errors='replace').strip() or proc.returncode}"
        )
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def _transcribe_with_faster_whisper(
    audio_path: Path,
    model_name: str,
    initial_prompt: str,
    hotwords: str,
    condition_on_previous_text: bool,
    word_timestamps: bool,
    hallucination_silence_threshold: float | None,
    beam_size: int = FASTER_WHISPER_DEFAULT_BEAM_SIZE,
    patience: float = FASTER_WHISPER_DEFAULT_PATIENCE,
    best_of: int = FASTER_WHISPER_DEFAULT_BEST_OF,
    vad_filter: bool = True,
    device: str = "cuda",
    compute_type: str = "float16",
) -> tuple[list[dict[str, Any]], str]:
    """Run high-accuracy sequential decoding using faster-whisper on CUDA."""
    fw_model = _get_faster_whisper_model(
        model_name=model_name,
        device=device,
        compute_type=compute_type,
    )
    audio_array = load_audio_as_float32(audio_path)
    kwargs: dict[str, Any] = {
        "language": "zh",
        "initial_prompt": initial_prompt,
        "beam_size": beam_size,
        "patience": patience,
        "best_of": best_of,
        "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        "compression_ratio_threshold": 2.4,
        "log_prob_threshold": -1.0,
        "no_speech_threshold": 0.6,
        "condition_on_previous_text": condition_on_previous_text,
        "word_timestamps": word_timestamps,
        "hallucination_silence_threshold": (
            hallucination_silence_threshold if word_timestamps else None
        ),
        "vad_filter": vad_filter,
    }
    if hotwords:
        kwargs["hotwords"] = hotwords
    if vad_filter:
        kwargs["vad_parameters"] = {
            "min_silence_duration_ms": 500,
            "speech_pad_ms": 300,
        }

    segments_iter, info = fw_model.transcribe(audio_array, **kwargs)
    raw_segments = convert_faster_whisper_segments(segments_iter)
    detected_lang = getattr(info, "language", "zh") or "zh"
    return raw_segments, detected_lang


def _transcribe_with_mlx(
    audio_path: Path,
    model_name: str,
    initial_prompt: str,
    condition_on_previous_text: bool,
    word_timestamps: bool,
    hallucination_silence_threshold: float | None,
) -> tuple[list[dict[str, Any]], str]:
    """Run transcription using Apple Silicon mlx-whisper."""
    import mlx_whisper

    result = mlx_whisper.transcribe(
        str(audio_path),
        path_or_hf_repo=model_name,
        language="zh",
        initial_prompt=initial_prompt,
        condition_on_previous_text=condition_on_previous_text,
        word_timestamps=word_timestamps,
        hallucination_silence_threshold=(
            hallucination_silence_threshold if word_timestamps else None
        ),
        temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        compression_ratio_threshold=2.4,
        logprob_threshold=-1.0,
        no_speech_threshold=0.6,
        verbose=False,
    )
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass
    return list(result.get("segments", [])), str(result.get("language", "zh"))


def transcribe_episode(
    audio_path: Path,
    episode: Episode,
    output_dir: Path = TRANSCRIPTS_DIR,
    model: str | None = None,
    backend: str = "auto",
    condition_on_previous_text: bool = True,
    word_timestamps: bool = True,
    hallucination_silence_threshold: float | None = 2.0,
    beam_size: int = FASTER_WHISPER_DEFAULT_BEAM_SIZE,
    vad_filter: bool = True,
    use_hotwords: bool = False,
    preprocess_audio: bool = PREPROCESS_AUDIO_DEFAULT,
    audio_filter: str = DEFAULT_AUDIO_PREPROCESS_FILTER,
    device: str = "cuda",
    compute_type: str = "float16",
    glossary_path: Path = GLOSSARY_PATH,
    force: bool = False,
    corrections_dir: Path = CORRECTIONS_DIR,
) -> tuple[Path, Path, bool]:
    """Transcribe an audio file using faster-whisper or mlx-whisper and save .md/.json.

    Note: `use_hotwords` defaults to False because empirically on long Mandarin
    audio with `faster-whisper`, passing `hotwords` suppresses internal Whisper
    timestamp tokens and triggers hallucination-skip gaps. Era-tailored
    `initial_prompt` + `beam_size=5` preserves full speech coverage and accuracy.

    Returns:
        (md_path, json_path, skipped): skipped is True if both output files already
        exist and force is False.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"{episode.slug}.md"
    json_path = output_dir / f"{episode.slug}.json"

    if md_path.exists() and json_path.exists() and not force:
        return md_path, json_path, True

    resolved_backend = detect_backend(backend)
    resolved_model = resolve_default_model(resolved_backend, model)
    glossary = load_glossary(glossary_path)
    prompt = select_initial_prompt(glossary, episode.published)
    hotwords = select_hotwords(glossary, episode.published) if use_hotwords else ""

    started = time.perf_counter()
    temp_wav: Path | None = None
    transcribe_input = audio_path
    try:
        if preprocess_audio and resolved_backend == "faster-whisper":
            temp_wav = preprocess_audio_to_wav(
                audio_path=audio_path,
                slug=episode.slug,
                audio_filter=audio_filter,
            )
            transcribe_input = temp_wav

        if resolved_backend == "faster-whisper":
            raw_segments, language = _transcribe_with_faster_whisper(
                audio_path=transcribe_input,
                model_name=resolved_model,
                initial_prompt=prompt,
                hotwords=hotwords,
                condition_on_previous_text=condition_on_previous_text,
                word_timestamps=word_timestamps,
                hallucination_silence_threshold=hallucination_silence_threshold,
                beam_size=beam_size,
                vad_filter=vad_filter,
                device=device,
                compute_type=compute_type,
            )
        else:
            raw_segments, language = _transcribe_with_mlx(
                audio_path=transcribe_input,
                model_name=resolved_model,
                initial_prompt=prompt,
                condition_on_previous_text=condition_on_previous_text,
                word_timestamps=word_timestamps,
                hallucination_silence_threshold=hallucination_silence_threshold,
            )
    finally:
        if temp_wav is not None:
            temp_wav.unlink(missing_ok=True)

    elapsed = time.perf_counter() - started
    segments = postprocess_segments(raw_segments, glossary)
    overlay = apply_overlay(
        segments, load_edits(episode_key(episode.slug), corrections_dir), rebase=glossary_rebase(glossary)
    )
    _report_overlay(episode.slug, overlay)
    low_conf = extract_low_confidence_segments(segments)
    full_text = "\n".join(seg["text"] for seg in segments)

    md_content = render_transcript_markdown(
        episode=episode,
        segments=segments,
        model=resolved_model,
        condition_on_previous_text=condition_on_previous_text,
        elapsed_seconds=elapsed,
        glossary=glossary,
        backend=resolved_backend,
        beam_size=beam_size if resolved_backend == "faster-whisper" else None,
        low_confidence_count=len(low_conf),
    )
    _atomic_write_text(md_path, md_content)

    payload: dict[str, Any] = {
        "title": episode.title,
        "slug": episode.slug,
        "published": episode.published,
        "published_raw": episode.published_raw,
        "duration": episode.duration,
        "audio_url": episode.audio_url,
        "link": episode.link,
        "guid": episode.guid,
        "backend": resolved_backend,
        "model": resolved_model,
        "beam_size": beam_size if resolved_backend == "faster-whisper" else None,
        "vad_filter": vad_filter if resolved_backend == "faster-whisper" else False,
        "audio_filter": audio_filter if (preprocess_audio and resolved_backend == "faster-whisper") else "raw",
        "language": language,
        "condition_on_previous_text": condition_on_previous_text,
        "word_timestamps": word_timestamps,
        "elapsed_seconds": round(elapsed, 2),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "initial_prompt": prompt,
        "hotwords": hotwords if resolved_backend == "faster-whisper" else "",
        "context_watch_terms": glossary.context_watch_terms,
        "low_confidence_segments": low_conf,
        "text": full_text,
        "segments": segments,
    }
    _atomic_write_text(
        json_path,
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )
    return md_path, json_path, False


def assess_transcript_quality(
    json_path: Path,
    expected_duration_seconds: int | None = None,
) -> TranscriptQualityReport:
    """Inspect a saved transcript JSON for truncation, sparse output, or repetition loops."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    segments = data.get("segments") or []
    seg_count = len(segments)
    total_chars = sum(len(str(s.get("text") or "").strip()) for s in segments)
    last_end = max((float(s.get("end", 0.0)) for s in segments), default=0.0)
    expected_dur = (
        expected_duration_seconds
        if expected_duration_seconds is not None
        else parse_duration_seconds(data.get("duration"))
    )

    max_dups = 0
    run_len = 0
    prev_norm = ""
    for seg in segments:
        txt = re.sub(r"\s+", "", str(seg.get("text") or ""))
        if txt and txt == prev_norm:
            run_len += 1
        else:
            run_len = 1 if txt else 0
            prev_norm = txt
        if run_len > max_dups:
            max_dups = run_len

    coverage: float | None = None
    cpm: float | None = None
    warnings: list[str] = []

    if seg_count == 0 or total_chars == 0:
        warnings.append("轉錄結果為空（無任何有效段落）")
    if expected_dur > 0:
        coverage = round(last_end / expected_dur, 3)
        cpm = round(total_chars / (expected_dur / 60.0), 1)
        if expected_dur >= 120 and coverage < MIN_DURATION_COVERAGE_RATIO:
            warnings.append(
                f"時間軸覆蓋率偏低：{last_end:.0f}s / {expected_dur}s ({coverage * 100:.1f}%)"
            )
        if expected_dur >= 120 and cpm < MIN_CHARS_PER_MINUTE:
            warnings.append(f"每分鐘字數偏低：{cpm:.1f} 字/分")
    if max_dups >= MAX_CONSECUTIVE_DUPLICATE_SEGMENTS:
        warnings.append(f"偵測到連續重複幻覺段落（連續 {max_dups} 段相同）")

    long_gaps = 0
    max_gap = 0.0
    for idx in range(1, len(segments)):
        gap = float(segments[idx].get("start", 0.0)) - float(segments[idx - 1].get("end", 0.0))
        if gap > max_gap:
            max_gap = gap
        if gap >= MAX_UNEXPLAINED_SPEECH_GAP_SECONDS:
            long_gaps += 1
    if expected_dur >= 300 and long_gaps >= MAX_LONG_SPEECH_GAPS:
        warnings.append(
            f"偵測到 {long_gaps} 處異常長空白間隔（>= {MAX_UNEXPLAINED_SPEECH_GAP_SECONDS:.0f}s），疑有語音漏段"
        )
    if expected_dur >= 300 and max_gap >= MAX_SINGLE_SPEECH_GAP_SECONDS:
        warnings.append(
            f"偵測到單次異常長空白間隔（{max_gap:.1f}s >= {MAX_SINGLE_SPEECH_GAP_SECONDS:.0f}s），疑有語音漏段"
        )

    low_conf = data.get("low_confidence_segments") or []
    return TranscriptQualityReport(
        ok=len(warnings) == 0,
        segment_count=seg_count,
        total_chars=total_chars,
        last_end_seconds=round(last_end, 1),
        expected_duration_seconds=expected_dur,
        coverage_ratio=coverage,
        chars_per_minute=cpm,
        max_consecutive_duplicates=max_dups,
        low_confidence_count=len(low_conf),
        warnings=warnings,
        max_gap_seconds=round(max_gap, 1),
    )


def verify_transcript_outputs(
    md_path: Path,
    json_path: Path,
    check_quality: bool = False,
    expected_duration_seconds: int | None = None,
) -> bool:
    """Return True if both transcript .md and .json exist, are non-empty, and valid."""
    if not md_path.exists() or not json_path.exists():
        return False
    if md_path.stat().st_size == 0 or json_path.stat().st_size == 0:
        return False
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if not (isinstance(data.get("segments"), list) and len(data["segments"]) > 0):
            return False
        if check_quality:
            report = assess_transcript_quality(
                json_path,
                expected_duration_seconds=expected_duration_seconds,
            )
            return report.ok
        return True
    except (json.JSONDecodeError, OSError):
        return False


def _report_overlay(slug: str, overlay: OverlayReport) -> None:
    """Print a one-line overlay summary plus every conflict (conflicting edits stay on disk)."""
    if not overlay.counts:
        return
    summary = " ".join(f"{k}={v}" for k, v in sorted(overlay.counts.items()))
    print(f"[corrections] {slug}: {summary}", file=sys.stderr)
    for item in overlay.conflicts:
        print(
            f"  conflict @{item['start']}: {item['from']!r} -> {item['to']!r} "
            f"(context {item['before']!r}…{item['after']!r})",
            file=sys.stderr,
        )


def _raw_inputs_from_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Rebuild ``postprocess_segments()`` input from a saved transcript's immutable ASR fields."""
    optional = ("avg_logprob", "no_speech_prob", "min_word_prob")
    raw_inputs: list[dict[str, Any]] = []
    for seg in payload.get("segments", []):
        entry: dict[str, Any] = {
            "start": seg["start"],
            "end": seg["end"],
            "text": seg.get("raw_text", seg.get("text", "")),
        }
        entry.update({key: seg[key] for key in optional if key in seg})
        if seg.get("low_confidence_words"):
            entry["low_confidence_words"] = seg["low_confidence_words"]
        raw_inputs.append(entry)
    return raw_inputs


def derive_segments(
    payload: dict[str, Any], glossary: Glossary, converter: OpenCC, edits: list[Any]
) -> tuple[list[dict[str, Any]], OverlayReport]:
    """Segments as published: raw_text -> OpenCC/punctuation/glossary -> correction overlay."""
    segments = postprocess_segments(_raw_inputs_from_payload(payload), glossary, converter)
    overlay = apply_overlay(segments, edits, rebase=glossary_rebase(glossary))
    return segments, overlay


def rebuild_transcript_files(
    json_path: Path,
    md_path: Path | None = None,
    glossary: Glossary | None = None,
    converter: OpenCC | None = None,
    corrections_dir: Path = CORRECTIONS_DIR,
    write: bool = True,
) -> dict[str, Any]:
    """Regenerate a saved transcript from ``raw_text`` + glossary + correction overlay.

    Derived fields (``text``, ``segments[].text``, ``low_confidence_segments``,
    ``context_watch_terms``) and the Markdown are recomputed; ``raw_text`` and the
    transcription-time metadata (``initial_prompt``, model, timings) are left untouched.
    Files are only rewritten when their content changes.

    Returns ``{"json_changed": bool, "md_changed": bool, "overlay": OverlayReport}``.
    """
    glossary = glossary or load_glossary()
    cc = converter or OpenCC(OPENCC_CONFIG)
    old_json = json_path.read_text(encoding="utf-8")
    payload = json.loads(old_json)

    edits = load_edits(episode_key(payload["slug"]), corrections_dir)
    segments, overlay = derive_segments(payload, glossary, cc, edits)
    low_conf = extract_low_confidence_segments(segments)

    payload["context_watch_terms"] = glossary.context_watch_terms
    payload["low_confidence_segments"] = low_conf
    payload["text"] = "\n".join(seg["text"] for seg in segments)
    payload["segments"] = segments
    new_json = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

    episode = Episode(
        title=payload["title"],
        published=payload["published"],
        published_raw=payload.get("published_raw", ""),
        audio_url=payload["audio_url"],
        duration=payload.get("duration", "unknown"),
        slug=payload["slug"],
        link=payload.get("link", ""),
        guid=payload.get("guid", ""),
    )
    md_out = md_path or json_path.with_suffix(".md")
    new_md = render_transcript_markdown(
        episode=episode,
        segments=segments,
        model=payload.get("model", DEFAULT_MODEL),
        condition_on_previous_text=payload.get("condition_on_previous_text", True),
        elapsed_seconds=float(payload.get("elapsed_seconds", 0.0)),
        glossary=glossary,
        backend=payload.get("backend", ""),
        beam_size=payload.get("beam_size"),
        low_confidence_count=len(low_conf),
    )
    old_md = md_out.read_text(encoding="utf-8") if md_out.exists() else None

    json_changed = new_json != old_json
    md_changed = new_md != old_md
    if write:
        if md_changed:
            _atomic_write_text(md_out, new_md)
        if json_changed:
            _atomic_write_text(json_path, new_json)
    return {"json_changed": json_changed, "md_changed": md_changed, "overlay": overlay}


def reprocess_transcript_json(
    json_path: Path,
    md_path: Path | None = None,
    glossary_path: Path = GLOSSARY_PATH,
    corrections_dir: Path = CORRECTIONS_DIR,
) -> tuple[Path, Path]:
    """Re-apply glossary, punctuation, the correction overlay and Markdown layout to a saved JSON."""
    result = rebuild_transcript_files(
        json_path,
        md_path,
        glossary=load_glossary(glossary_path),
        corrections_dir=corrections_dir,
    )
    _report_overlay(json_path.stem, result["overlay"])
    return md_path or json_path.with_suffix(".md"), json_path
