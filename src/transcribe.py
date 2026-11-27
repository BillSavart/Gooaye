"""Audio transcription with mlx-whisper, OpenCC(s2twp), and glossary correction."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from opencc import OpenCC

from src.config import DEFAULT_MODEL, GLOSSARY_PATH, TRANSCRIPTS_DIR
from src.fetch_rss import Episode


@dataclass(frozen=True)
class Glossary:
    """Loaded prompt, deterministic replacements, and context-sensitive terms."""

    initial_prompt: str
    exact_replacements: dict[str, str]
    context_watch_terms: list[dict[str, str]]


def load_glossary(path: Path = GLOSSARY_PATH) -> Glossary:
    """Load glossary configuration from JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return Glossary(
        initial_prompt=data.get("initial_prompt", ""),
        exact_replacements=dict(data.get("exact_replacements", {})),
        context_watch_terms=list(data.get("context_watch_terms", [])),
    )


def format_timestamp(seconds: float) -> str:
    """Format seconds into [mm:ss] (zero-padded minutes, supports >=60 min)."""
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    return f"{minutes:02d}:{secs:02d}"


_CJK_CHAR = r"\u4e00-\u9fff\u3400-\u4dbf"
_HALF_COMMA_CJK = re.compile(
    rf"(?<=[{_CJK_CHAR}》」』）]),|,(?=[{_CJK_CHAR}《「『（])"
)
_SENTENCE_END_CHARS = ("。", "！", "？", ".", "!", "?")
_SOFT_BREAK_CHARS = ("，", "、", "：", "；", ",", ":", ";")


def normalize_segment_text(
    text: str,
    converter: OpenCC,
    exact_replacements: dict[str, str],
) -> str:
    """Convert text to Taiwan Traditional Chinese, normalize punctuation, and apply replacements."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    converted = converter.convert(cleaned)
    converted = _HALF_COMMA_CJK.sub("，", converted)
    # Apply longest keys first to avoid partial substring collisions.
    for wrong in sorted(exact_replacements, key=len, reverse=True):
        right = exact_replacements[wrong]
        if wrong in converted:
            converted = converted.replace(wrong, right)
    return converted


def postprocess_segments(
    raw_segments: list[dict[str, Any]],
    glossary: Glossary,
    converter: OpenCC | None = None,
) -> list[dict[str, Any]]:
    """Normalize Whisper segments with timestamps, OpenCC(s2twp), and replacements."""
    cc = converter or OpenCC("s2twp")
    processed: list[dict[str, Any]] = []
    for seg in raw_segments:
        raw_text = str(seg.get("text") or "").strip()
        if not raw_text:
            continue
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        normalized = normalize_segment_text(raw_text, cc, glossary.exact_replacements)
        if not normalized:
            continue
        entry: dict[str, Any] = {
            "start": round(start, 3),
            "end": round(end, 3),
            "timestamp": format_timestamp(start),
            "text": normalized,
            "raw_text": raw_text,
        }
        if "avg_logprob" in seg:
            entry["avg_logprob"] = round(float(seg["avg_logprob"]), 3)
        processed.append(entry)
    return processed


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
) -> list[dict[str, str]]:
    """Group granular Whisper segments into readable paragraphs with start timestamps."""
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
) -> str:
    """Render transcript paragraphs and metadata as clean, readable Markdown."""
    paragraphs = group_segments_into_paragraphs(segments)
    lines = [
        f"# {episode.title}",
        "",
        "## 基本資訊",
        "",
        f"| 項目 | 內容 |",
        f"| :--- | :--- |",
        f"| **發布日期** | {episode.published} |",
        f"| **節目時長** | {episode.duration} |",
        f"| **使用模型** | `{model}` |",
        f"| **前後文關聯 (`condition_on_previous_text`)** | `{condition_on_previous_text}` |",
        f"| **轉錄耗時** | {elapsed_seconds:.1f} 秒 |",
        f"| **分段 / 段落數** | {len(segments)} 段 / {len(paragraphs)} 段落 |",
        f"| **音檔連結** | {episode.audio_url} |",
    ]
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


def transcribe_episode(
    audio_path: Path,
    episode: Episode,
    output_dir: Path = TRANSCRIPTS_DIR,
    model: str = DEFAULT_MODEL,
    condition_on_previous_text: bool = True,
    word_timestamps: bool = True,
    hallucination_silence_threshold: float | None = 2.0,
    glossary_path: Path = GLOSSARY_PATH,
    force: bool = False,
) -> tuple[Path, Path, bool]:
    """Transcribe an audio file using mlx-whisper and save .md and .json outputs.

    Returns:
        (md_path, json_path, skipped): skipped is True if both output files already
        exist and force is False.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"{episode.slug}.md"
    json_path = output_dir / f"{episode.slug}.json"

    if md_path.exists() and json_path.exists() and not force:
        return md_path, json_path, True

    import mlx_whisper  # Lazy import so unit tests/CLI --list remain lightweight

    glossary = load_glossary(glossary_path)
    started = time.perf_counter()

    # Use temperature fallback schedule (0.0 -> 1.0) so greedy/low-temp decoding
    # runs first for maximum accuracy, falling back only when Whisper detects
    # compression/logprob anomalies.
    result = mlx_whisper.transcribe(
        str(audio_path),
        path_or_hf_repo=model,
        language="zh",
        initial_prompt=glossary.initial_prompt,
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
    elapsed = time.perf_counter() - started

    segments = postprocess_segments(result.get("segments", []), glossary)
    full_text = "\n".join(seg["text"] for seg in segments)

    md_content = render_transcript_markdown(
        episode=episode,
        segments=segments,
        model=model,
        condition_on_previous_text=condition_on_previous_text,
        elapsed_seconds=elapsed,
        glossary=glossary,
    )
    md_path.write_text(md_content, encoding="utf-8")

    payload = {
        "title": episode.title,
        "slug": episode.slug,
        "published": episode.published,
        "published_raw": episode.published_raw,
        "duration": episode.duration,
        "audio_url": episode.audio_url,
        "link": episode.link,
        "guid": episode.guid,
        "model": model,
        "language": result.get("language", "zh"),
        "condition_on_previous_text": condition_on_previous_text,
        "word_timestamps": word_timestamps,
        "elapsed_seconds": round(elapsed, 2),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "initial_prompt": glossary.initial_prompt,
        "context_watch_terms": glossary.context_watch_terms,
        "text": full_text,
        "segments": segments,
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass

    return md_path, json_path, False


def verify_transcript_outputs(md_path: Path, json_path: Path) -> bool:
    """Return True if both transcript .md and .json exist, are non-empty, and valid."""
    if not md_path.exists() or not json_path.exists():
        return False
    if md_path.stat().st_size == 0 or json_path.stat().st_size == 0:
        return False
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        return isinstance(data.get("segments"), list) and len(data["segments"]) > 0
    except (json.JSONDecodeError, OSError):
        return False


def reprocess_transcript_json(
    json_path: Path,
    md_path: Path | None = None,
    glossary_path: Path = GLOSSARY_PATH,
) -> tuple[Path, Path]:
    """Re-apply glossary/punctuation postprocessing and Markdown layout to a saved JSON transcript."""
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    glossary = load_glossary(glossary_path)
    raw_inputs = [
        {
            "start": seg["start"],
            "end": seg["end"],
            "text": seg.get("raw_text", seg.get("text", "")),
            **({"avg_logprob": seg["avg_logprob"]} if "avg_logprob" in seg else {}),
        }
        for seg in payload.get("segments", [])
    ]
    segments = postprocess_segments(raw_inputs, glossary)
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
    md_content = render_transcript_markdown(
        episode=episode,
        segments=segments,
        model=payload.get("model", DEFAULT_MODEL),
        condition_on_previous_text=payload.get("condition_on_previous_text", True),
        elapsed_seconds=float(payload.get("elapsed_seconds", 0.0)),
        glossary=glossary,
    )
    md_out.write_text(md_content, encoding="utf-8")

    payload["initial_prompt"] = glossary.initial_prompt
    payload["context_watch_terms"] = glossary.context_watch_terms
    payload["text"] = "\n".join(seg["text"] for seg in segments)
    payload["segments"] = segments
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return md_out, json_path
