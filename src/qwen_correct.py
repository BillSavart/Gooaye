"""Constrained JSON edit-list correction with local Qwen (handoff step 5B).

Unlike ``src.qwen_judge`` (which picks among fixed K -> V options), this module handles open-ended
or loosely suspected ASR errors — primarily remaining Stage 4 report ``review_terms`` and targeted
ambiguous spots (e.g. the 3 unresolved ``回答`` spots from step 3).

Safety invariants (per ``HANDOFF_CORRECTIONS.md`` §5 step 5):
1. Qwen NEVER rewrites full text; LM Studio ``response_format`` enforces a strict JSON edit list
   ``{"edits": [{"start", "from", "to", "confidence", "type", "reason"}]}``.
2. Only segments in a chunk's ``editable`` window may be modified (surrounding context segments are
   read-only).
3. Every proposed edit is programmatically validated before acceptance:
   - exact occurrence in the target editable segment (respecting Latin/digit word boundaries)
   - non-trivial (no no-ops, no pure 臺/台 variant churn, no pure punctuation/space changes)
   - bounded length change (blocks sentence rewrites)
   - never deletes/sanitizes profanity (幹、他媽、靠北、三小…) or strips discourse particles/fillers
   - phonetic/orthographic similarity on the changed core (Mandarin loose/fuzzy pinyin, spoken
     numerals, Latin spelling/consonant key, and cross-script pinyin/initials)
   - non-overlapping spans within a segment
4. Supports single-pass (``--passes 1``), full two-pass (``--passes 2``), and smart confirmation
   (``--confirm``, runs pass 2 at temperature 0.3 only when pass 1 proposes ≥1 valid edit) to mark
   self-agreement (``agreed: true/false``).
5. Results land in ``data/corrections/queue/qwen_correct.jsonl`` and never touch
   ``data/transcripts/`` directly. ``apply --write`` merges optional human/reviewer overrides from
   ``qwen_correct_review.json`` and appends overlay edits (``source="llm:<model>"``) to
   ``data/corrections/EP*.jsonl``; run ``python -m src.corrections rebuild`` afterward.

CLI::

    python -m src.qwen_correct run --dry-run
    python -m src.qwen_correct run --confirm --workers 4
    python -m src.qwen_correct report
    python -m src.qwen_correct report --export-review path/to/review.txt
    python -m src.qwen_correct apply                   # dry-run
    python -m src.qwen_correct apply --write           # write overlays; then rebuild
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Sequence

from src.config import CORRECTIONS_DIR, GLOSSARY_PATH, MANIFEST_PATH, REPORTS_DIR, TRANSCRIPTS_DIR
from src.corrections import episode_key, load_edits, record_change, save_edits
from src.lexicon import letters, pinyin_keys, spelling_score
from src.mine_rules import QUEUE_DIR, _is_word_char
from src.qwen_judge import (
    DEFAULT_MODEL,
    DEFAULT_URL,
    EDGE,
    HINTS,
    core_bounds,
    find_spans,
    load_hints,
    load_report_tickers,
    read_rows,
)

OUTPUT_FILE = "qwen_correct.jsonl"
REVIEW_FILE = "qwen_correct_review.json"
LOWCONF_OUTPUT_FILE = "qwen_sweep_lowconf.jsonl"
LOWCONF_REVIEW_FILE = "qwen_sweep_lowconf_review.json"
FULL_OUTPUT_FILE = "qwen_sweep_full.jsonl"
FULL_REVIEW_FILE = "qwen_sweep_full_review.json"
DEFAULT_EXTRA_SPOTS = "step5b_extra_spots.jsonl"
DEFAULT_LOWCONF_MAX_PROB = 0.05
DEFAULT_LOWCONF_AVG_LOGPROB = -0.45
DEFAULT_FULL_WINDOW_SEGS = 16

TS_WINDOW_SECONDS = 120.0
EDIT_PAD_SEGS = 1
MERGE_GAP_SEGS = 6
MAX_MERGE_GAP_SECONDS = 45.0
MAX_EDITABLE_SEGS = 20
CTX_BEFORE_SEGS = 6
CTX_AFTER_SEGS = 4
MAX_CTX_BEFORE_CHARS = 450
MAX_CTX_AFTER_CHARS = 300
MAX_TICKERS_IN_PROMPT = 25
MAX_HINTS_IN_PROMPT = 8
MAX_RARE_EXPANSION_HITS = 12

MAX_FROM_LEN = 24
MAX_TO_LEN = 28
MIN_PHONETIC_SIM = 0.55
MIN_CROSS_SCRIPT_SIM = 0.50

PASS1_TEMP = 0.0
PASS2_TEMP = 0.3

CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}
VALID_TYPES = ("company", "ticker", "term", "proper_noun", "number", "general")

TS_RE = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2}(?:\.\d+)?)")
LISTENER_ID_RE = re.compile(
    r"(?:聽眾|提問者|留言者|粉絲|群友|發問者)(?:的)?(?:ID|id|暱稱|帳號|帳戶|名稱|名字|綽號|網名|代稱|自稱|化名|名字拼寫)"
    r"|(?:ID|暱稱|帳號|人名|名字|姓氏|英文名)(?:拼字|拼寫|用字|寫法)?(?:待確認|無法確認|音譯|保留)"
    r"|QA\s*聽眾(?:暱稱|ID|名稱|帳號)"
    r"|聽眾\s*(?:ID|暱稱|帳號)",
    re.IGNORECASE,
)

_CJK_RE = re.compile(r"[㐀-䶿一-鿿]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_DIGIT_RE = re.compile(r"\d")
_PUNCT_WS_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_DIGIT_ZH = str.maketrans("0123456789", "零一二三四五六七八九")

PROFANITY_WORDS = (
    "幹你娘",
    "幹你孃",
    "他媽的",
    "他媽",
    "媽的",
    "靠北",
    "靠邀",
    "靠腰",
    "三小",
    "啥小",
    "機掰",
    "雞巴",
    "操你",
    "幹",
)
PARTICLES = set("啦嘛欸啊喔哦耶呢吧齁唉哼嗯唷咧勒嘞呀哪唄哇呵")
FILLERS = {
    "就是",
    "然後",
    "其實",
    "那個",
    "這個",
    "所以",
    "的話",
    "大概",
    "應該",
    "好像",
    "算是",
    "比較",
    "非常",
    "真的",
    "蠻",
    "很",
    "就",
    "也",
    "都",
    "那",
    "這",
}

SYSTEM_PROMPT = (
    "你是台灣投資 podcast《股癌》逐字稿的語音辨識（ASR）校對員。\n"
    "請仔細檢查「可修改段落」與審核報告備註，找出所有明確或高度可能的語音辨識同音／近音錯字"
    "（公司名、股票代號、財經與科技術語、專有名詞、數字漏字、以及上下文明顯不通的同音錯字），並輸出 JSON 修改清單。\n\n"
    "規則：\n"
    "1. 只修正「可修改段落」裡的語音辨識錯字；絕對不可改動「前文／後文（僅供上下文）」的段落。\n"
    "2. 不可潤飾、改寫語氣、修文法，或把口語改成書面語。\n"
    "3. 不可刪除或修改髒話（如：幹、他媽、靠北、三小、靠邀、雞巴、媽的）與口語語助詞（啦、嘛、欸、啊、喔、耶、呢、吧、齁等），也不可只做台/臺異體字替換。\n"
    "4. 每筆修改的 from 必須是該段落中逐字精確存在的最短錯誤片段（不含多餘上下文，例如寫「文件」→「穩健」而非「文件的」→「穩健的」），且 from 與 to 讀音必須相近。\n"
    "5. 若某個標記詞在上下文中其實原本就正確、是無法確認拼法的聽眾暱稱／人名／冷門梗，或真的完全無法推斷原詞，才略過不改；若上下文與讀音明確指向正確詞（含同段落內順帶看到的明顯同音錯字），請積極列出並如實標註 confidence（high / medium / low）。\n\n"
    "範例一（應輸出修改）：\n"
    "段落：[100.00] 電力的話一直都不錯，所以我不太懂為什麼臺亞電可以摔成這樣子。\n"
    "備註：「臺亞電」→ 疑似：台達電\n"
    "輸出：{\"check\": \"電力族群脈絡下，臺亞電為台達電同音錯字，應修正。\", \"edits\": [{\"start\": 100.0, \"from\": \"臺亞電\", \"to\": \"台達電\", \"confidence\": \"high\", \"type\": \"company\", \"reason\": \"電力題材同音誤辨\"}]}\n\n"
    "範例二（確實無法確認，不硬猜）：\n"
    "段落：[200.00] 現在很多這種 updiner 手上也是握有很多籌碼。\n"
    "備註：「updiner」→ 待確認\n"
    "輸出：{\"check\": \"updiner 無法由上下文確定原詞，略過不改。\", \"edits\": []}"
)


SWEEP_SYSTEM_PROMPT = (
    "你是台灣投資 podcast《股癌》（主持人：謝孟恭）全庫逐字稿的精準語音辨識（ASR）掃描校對員。\n"
    "這些段落已經過 2.9 萬筆專有名詞詞庫校對，大多數句子原本就是正確的。\n"
    "請只在「確定有明顯語音辨識同音／近音錯字、漏字或專有名詞誤辨」時才輸出修改；若段落無明顯錯誤，請直接回傳空的 edits: []。\n\n"
    "嚴格規則：\n"
    "1. 只修正「可修改段落」裡的語音辨識錯字；絕對不可改動前文／後文。\n"
    "2. 不可潤飾、改寫語氣、修文法、改口語為書面語，或刪改髒話（幹、他媽、靠北、三小等）與語助詞（啦、嘛、欸、啊、喔、耶、呢、吧、齁等）。\n"
    "3. 不可將 2024–2026 真實科技與投資詞彙誤改成舊詞（如 OpenAI Jalapeño、Claude Fable、TPU Sunfish/Zebrafish/Humufish、Axion Maple、NVIDIA Bianca、Intel EMIB、ORV3、MCL、龍蝦/OpenClaw、瑤池金母、沉默循環、CoPoS、Alchip 等）。\n"
    "4. 每筆修改的 from 必須是該段落中逐字精確存在的最短錯誤片段，且 from 與 to 讀音必須相近。\n"
    "5. 沒有把握時寧缺勿濫，回傳 edits: []。"
)


@dataclass
class ReviewNote:
    raw_term: str
    suspected_term: str
    note: str
    timestamp: str = ""


@dataclass
class Chunk:
    id: str
    ep: str
    date: str
    context_before: list[dict[str, Any]]
    editable: list[dict[str, Any]]
    context_after: list[dict[str, Any]]
    tickers: list[str] = field(default_factory=list)
    hints: list[str] = field(default_factory=list)
    review_notes: list[dict[str, str]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Loading helpers & chunk construction
# ---------------------------------------------------------------------------


def parse_timestamps(ts: Any) -> list[float]:
    """Extract all MM:SS / HH:MM:SS / numeric second timestamps from a report field."""
    if ts is None:
        return []
    if isinstance(ts, (int, float)):
        return [float(ts)]
    out: list[float] = []
    for m in TS_RE.finditer(str(ts)):
        h = int(m.group(1) or 0)
        mins = int(m.group(2))
        sec = float(m.group(3))
        out.append(h * 3600 + mins * 60 + sec)
    if not out:
        try:
            out.append(float(str(ts).strip()))
        except ValueError:
            pass
    return out


def is_listener_id_note(suspected_term: str, note: str) -> bool:
    return bool(LISTENER_ID_RE.search(f"{suspected_term} {note}"))


def load_episode_dates(manifest_path: Path = MANIFEST_PATH) -> dict[str, str]:
    if not manifest_path.exists():
        return {}
    out: dict[str, str] = {}
    for row in json.loads(manifest_path.read_text(encoding="utf-8")):
        slug = str(row.get("slug", ""))
        pub = str(row.get("published", ""))
        if slug and pub:
            out[episode_key(slug)] = pub
    return out


def load_watch_terms(glossary_path: Path = GLOSSARY_PATH) -> dict[str, str]:
    if not glossary_path.exists():
        return {}
    data = json.loads(glossary_path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for entry in data.get("context_watch_terms", []):
        suspect = str(entry.get("suspect", "")).strip()
        cand = str(entry.get("candidate", "")).strip()
        note = str(entry.get("note", "")).strip()
        if suspect and note:
            out[suspect] = f"{cand}（{note}）" if cand and cand != suspect else note
    return out


def _is_rare_term(term: str) -> bool:
    """True if ``term`` is specific enough to expand across the same episode beyond the timestamp window."""
    if len(term) < 2:
        return False
    from wordfreq import zipf_frequency

    if _CJK_RE.search(term):
        return zipf_frequency(term, "zh") < 3.0
    if _LATIN_RE.search(term):
        return len(letters(term)) >= 3 and zipf_frequency(term.lower(), "en") < 3.5
    return False


def _find_term_segments(segments: list[dict[str, Any]], raw_term: str) -> list[int]:
    exact = [i for i, s in enumerate(segments) if raw_term in s["text"]]
    if exact:
        return exact
    if _LATIN_RE.search(raw_term):
        low = raw_term.lower()
        return [i for i, s in enumerate(segments) if low in s["text"].lower()]
    return []


def _trim_context(segs: list[dict[str, Any]], max_chars: int, from_end: bool) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    total = 0
    seq = reversed(segs) if from_end else iter(segs)
    for s in seq:
        text = s["text"]
        if chosen and total + len(text) > max_chars:
            break
        chosen.append({"start": round(float(s["start"]), 2), "text": text})
        total += len(text)
    if from_end:
        chosen.reverse()
    return chosen


def _collect_chunk_hints(
    editable_text: str,
    notes: list[dict[str, str]],
    hints: dict[str, str],
    watch_terms: dict[str, str],
) -> list[str]:
    blob = editable_text + "\n" + "\n".join(f"{n['raw_term']} {n['suspected_term']}" for n in notes)
    lines: list[str] = []
    seen: set[str] = set()
    for term, desc in watch_terms.items():
        if term in seen:
            continue
        if find_spans(editable_text, term):
            seen.add(term)
            lines.append(f"{term}：{desc}")
    for term, gloss in hints.items():
        if term in seen or len(lines) >= MAX_HINTS_IN_PROMPT:
            break
        if find_spans(blob, term):
            seen.add(term)
            lines.append(f"{term}：{gloss}")
    return lines[:MAX_HINTS_IN_PROMPT]


def load_extra_spots(path: Path | None) -> dict[str, list[dict[str, Any]]]:
    """Load explicit target spots from JSONL: ``{"ep", "start", "raw_term", "suspected_term", "note"}``."""
    by_ep: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if not path or not path.exists():
        return by_ep
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        row = json.loads(line)
        ep = episode_key(str(row["ep"]))
        by_ep[ep].append(row)
    return by_ep


def build_chunks(
    transcripts_dir: Path = TRANSCRIPTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    hints_path: Path | None = None,
    glossary_path: Path = GLOSSARY_PATH,
    manifest_path: Path = MANIFEST_PATH,
    spots_file: Path | None = None,
    episodes: Sequence[str] | None = None,
    include_listener_ids: bool = False,
) -> list[Chunk]:
    """Build merged editable chunks around remaining report ``review_terms`` and optional extra spots."""
    hints = load_hints(hints_path) if hints_path else {}
    watch_terms = load_watch_terms(glossary_path)
    dates = load_episode_dates(manifest_path)
    tickers_by_ep = load_report_tickers(reports_dir)
    extra_by_ep = load_extra_spots(spots_file)
    ep_filter = {episode_key(e) for e in episodes} if episodes else None

    transcript_files: dict[str, Path] = {}
    for p in sorted(transcripts_dir.glob("EP*_*.json")):
        transcript_files[episode_key(p.stem)] = p

    report_files: dict[str, Path] = {}
    for p in sorted(reports_dir.glob("EP*_report.json")):
        report_files[episode_key(p.name.removesuffix("_report.json"))] = p

    candidate_eps = sorted(
        set(report_files) | set(extra_by_ep),
        key=lambda e: int(e[2:]) if e[2:].isdigit() else 0,
    )
    if ep_filter is not None:
        candidate_eps = [e for e in candidate_eps if e in ep_filter]

    chunks: list[Chunk] = []
    for ep in candidate_eps:
        tpath = transcript_files.get(ep)
        if not tpath:
            continue
        segments = json.loads(tpath.read_text(encoding="utf-8")).get("segments", [])
        if not segments:
            continue

        # segment index -> list of ReviewNote dicts triggering it
        seg_notes: dict[int, list[dict[str, str]]] = defaultdict(list)

        rpath = report_files.get(ep)
        if rpath:
            report = json.loads(rpath.read_text(encoding="utf-8"))
            for rt in report.get("review_terms") or []:
                raw = str(rt.get("raw_term") or "").strip()
                susp = str(rt.get("suspected_term") or "").strip()
                note = str(rt.get("note") or "").strip()
                ts_raw = rt.get("timestamp")
                if not raw:
                    continue
                if not include_listener_ids and is_listener_id_note(susp, note):
                    continue
                hits = _find_term_segments(segments, raw)
                if not hits:
                    continue
                secs = parse_timestamps(ts_raw)
                if secs:
                    near = [i for i in hits if min(abs(float(segments[i]["start"]) - sec) for sec in secs) <= TS_WINDOW_SECONDS]
                    if not near:
                        # Term at the report's timestamp was already fixed in an earlier stage.
                        continue
                    chosen = list(near)
                    if len(hits) <= MAX_RARE_EXPANSION_HITS and _is_rare_term(raw):
                        chosen = sorted(set(chosen) | set(hits))
                else:
                    chosen = hits[:5]
                note_dict = {
                    "raw_term": raw,
                    "suspected_term": susp,
                    "note": note,
                    "timestamp": str(ts_raw or ""),
                }
                for idx in chosen:
                    seg_notes[idx].append(note_dict)

        for spot in extra_by_ep.get(ep, []):
            target_start = round(float(spot["start"]), 2)
            idx_match = min(range(len(segments)), key=lambda i: abs(float(segments[i]["start"]) - target_start))
            if abs(float(segments[idx_match]["start"]) - target_start) > 2.0:
                continue
            raw = str(spot.get("raw_term") or "").strip()
            if raw and raw not in segments[idx_match]["text"]:
                continue
            seg_notes[idx_match].append(
                {
                    "raw_term": raw,
                    "suspected_term": str(spot.get("suspected_term") or "").strip(),
                    "note": str(spot.get("note") or "").strip(),
                    "timestamp": f"{target_start:.2f}s",
                }
            )

        if not seg_notes:
            continue

        # Expand each target index by EDIT_PAD_SEGS (within time proximity) and merge nearby windows.
        sorted_targets = sorted(seg_notes)
        windows: list[tuple[int, int]] = []
        for idx in sorted_targets:
            t_idx = float(segments[idx]["start"])
            lo = idx
            while lo > max(0, idx - EDIT_PAD_SEGS) and abs(t_idx - float(segments[lo - 1]["start"])) <= MAX_MERGE_GAP_SECONDS:
                lo -= 1
            hi = idx
            while (
                hi < min(len(segments) - 1, idx + EDIT_PAD_SEGS)
                and abs(float(segments[hi + 1]["start"]) - t_idx) <= MAX_MERGE_GAP_SECONDS
            ):
                hi += 1
            if (
                windows
                and lo - windows[-1][1] <= MERGE_GAP_SEGS
                and (float(segments[lo]["start"]) - float(segments[windows[-1][1]]["start"])) <= MAX_MERGE_GAP_SECONDS
                and (hi - windows[-1][0] + 1) <= MAX_EDITABLE_SEGS
            ):
                windows[-1] = (windows[-1][0], max(windows[-1][1], hi))
            else:
                windows.append((lo, hi))

        ep_date = dates.get(ep, "")
        ep_tickers = tickers_by_ep.get(ep, [])[:MAX_TICKERS_IN_PROMPT]
        for lo, hi in windows:
            editable = [
                {"start": round(float(segments[i]["start"]), 2), "text": segments[i]["text"]}
                for i in range(lo, hi + 1)
            ]
            ctx_before = _trim_context(segments[max(0, lo - CTX_BEFORE_SEGS) : lo], MAX_CTX_BEFORE_CHARS, from_end=True)
            ctx_after = _trim_context(segments[hi + 1 : hi + 1 + CTX_AFTER_SEGS], MAX_CTX_AFTER_CHARS, from_end=False)

            dedup_notes: list[dict[str, str]] = []
            seen_note_keys: set[tuple[str, str]] = set()
            for i in range(lo, hi + 1):
                for nd in seg_notes.get(i, ()):
                    key = (nd["raw_term"], nd["suspected_term"])
                    if key not in seen_note_keys:
                        seen_note_keys.add(key)
                        dedup_notes.append(nd)

            editable_blob = "\n".join(s["text"] for s in editable)
            chunk_hints = _collect_chunk_hints(editable_blob, dedup_notes, hints, watch_terms)
            cid = f"{ep}@{editable[0]['start']:.2f}-{editable[-1]['start']:.2f}"
            chunks.append(
                Chunk(
                    id=cid,
                    ep=ep,
                    date=ep_date,
                    context_before=ctx_before,
                    editable=editable,
                    context_after=ctx_after,
                    tickers=ep_tickers,
                    hints=chunk_hints,
                    review_notes=dedup_notes,
                )
            )
    return chunks


def _ep_num(ep: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)", ep)
    return float(m.group(1)) if m else 0.0


def build_sweep_chunks(
    mode: str,
    transcripts_dir: Path = TRANSCRIPTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    hints_path: Path | None = None,
    glossary_path: Path = GLOSSARY_PATH,
    manifest_path: Path = MANIFEST_PATH,
    episodes: Sequence[str] | None = None,
    ep_range: tuple[float, float] | None = None,
    newest_first: bool = False,
    max_word_prob: float = DEFAULT_LOWCONF_MAX_PROB,
    max_avg_logprob: float = DEFAULT_LOWCONF_AVG_LOGPROB,
    window_segs: int = DEFAULT_FULL_WINDOW_SEGS,
) -> list[Chunk]:
    """Build chunks for full-corpus constrained LLM sweep (``low-conf`` or ``full`` mode)."""
    if mode not in ("low-conf", "full"):
        raise ValueError(f"unsupported sweep mode: {mode}")

    hints = load_hints(hints_path) if hints_path else {}
    watch_terms = load_watch_terms(glossary_path)
    dates = load_episode_dates(manifest_path)
    tickers_by_ep = load_report_tickers(reports_dir)
    ep_filter = {episode_key(e) for e in episodes} if episodes else None

    transcript_files: dict[str, Path] = {}
    for p in sorted(transcripts_dir.glob("EP*_*.json")):
        transcript_files[episode_key(p.stem)] = p

    selected_eps = sorted(transcript_files, key=_ep_num, reverse=newest_first)
    if ep_filter is not None:
        selected_eps = [e for e in selected_eps if e in ep_filter]
    if ep_range is not None:
        lo_ep, hi_ep = min(ep_range), max(ep_range)
        selected_eps = [e for e in selected_eps if lo_ep <= _ep_num(e) <= hi_ep]

    chunks: list[Chunk] = []
    win_size = max(4, min(MAX_EDITABLE_SEGS, window_segs))

    for ep in selected_eps:
        segments = json.loads(transcript_files[ep].read_text(encoding="utf-8")).get("segments", [])
        if not segments:
            continue
        ep_date = dates.get(ep, "")
        ep_tickers = tickers_by_ep.get(ep, [])[:MAX_TICKERS_IN_PROMPT]

        windows: list[tuple[int, int]] = []
        seg_notes: dict[int, list[dict[str, str]]] = defaultdict(list)

        if mode == "full":
            for lo in range(0, len(segments), win_size):
                hi = min(len(segments) - 1, lo + win_size - 1)
                if any(str(segments[i].get("text", "")).strip() for i in range(lo, hi + 1)):
                    windows.append((lo, hi))
        else:
            _TRIVIAL_LOWCONF = set("的了個不是在就也都這那有我你他她它我們你們他們與和跟把被讓給對向從到著過會要能可以想說去來上下的啊呢吧嘛喔哦啦欸耶呀咧齁嗯，。、？！?!；;：:")
            flagged_idxs: list[int] = []
            for idx, seg in enumerate(segments):
                text = str(seg.get("text", "")).strip()
                if not text:
                    continue
                mp = seg.get("min_word_prob")
                lp = seg.get("avg_logprob")
                is_low_lp = lp is not None and float(lp) < max_avg_logprob
                lcw = seg.get("low_confidence_words") or []
                low_words: list[str] = []
                for w in lcw:
                    if not isinstance(w, dict):
                        continue
                    wtxt = _PUNCT_WS_RE.sub("", str(w.get("word", "")).strip())
                    wprob = float(w.get("prob", w.get("probability", 1.0)))
                    if not wtxt or wprob >= max_word_prob:
                        continue
                    if len(wtxt) == 1 and wtxt in _TRIVIAL_LOWCONF:
                        continue
                    low_words.append(wtxt)
                is_low_p = bool(low_words) if lcw else (mp is not None and float(mp) < max_word_prob)
                if not (is_low_p or is_low_lp):
                    continue
                flagged_idxs.append(idx)
                if low_words:
                    seg_notes[idx].append(
                        {
                            "raw_term": " / ".join(low_words[:4]),
                            "suspected_term": "",
                            "note": f"Whisper 低信心詞 (min_p={mp}, lp={lp})",
                            "timestamp": f"{float(seg['start']):.2f}s",
                        }
                    )

            for idx in flagged_idxs:
                t_idx = float(segments[idx]["start"])
                lo = idx
                while lo > max(0, idx - EDIT_PAD_SEGS) and abs(t_idx - float(segments[lo - 1]["start"])) <= MAX_MERGE_GAP_SECONDS:
                    lo -= 1
                hi = idx
                while (
                    hi < min(len(segments) - 1, idx + EDIT_PAD_SEGS)
                    and abs(float(segments[hi + 1]["start"]) - t_idx) <= MAX_MERGE_GAP_SECONDS
                ):
                    hi += 1
                if (
                    windows
                    and lo - windows[-1][1] <= MERGE_GAP_SEGS
                    and (float(segments[lo]["start"]) - float(segments[windows[-1][1]]["start"])) <= MAX_MERGE_GAP_SECONDS
                    and (hi - windows[-1][0] + 1) <= win_size
                ):
                    windows[-1] = (windows[-1][0], max(windows[-1][1], hi))
                else:
                    windows.append((lo, hi))

        prefix = "lowconf" if mode == "low-conf" else "full"
        for lo, hi in windows:
            editable = [
                {"start": round(float(segments[i]["start"]), 2), "text": segments[i]["text"]}
                for i in range(lo, hi + 1)
                if str(segments[i].get("text", "")).strip()
            ]
            if not editable:
                continue
            ctx_before = _trim_context(segments[max(0, lo - CTX_BEFORE_SEGS) : lo], MAX_CTX_BEFORE_CHARS, from_end=True)
            ctx_after = _trim_context(segments[hi + 1 : hi + 1 + CTX_AFTER_SEGS], MAX_CTX_AFTER_CHARS, from_end=False)
            notes: list[dict[str, str]] = []
            for i in range(lo, hi + 1):
                notes.extend(seg_notes.get(i, ()))
            editable_blob = "\n".join(s["text"] for s in editable)
            chunk_hints = _collect_chunk_hints(editable_blob, notes[:8], hints, watch_terms)
            cid = f"{ep}:{prefix}@{editable[0]['start']:.2f}-{editable[-1]['start']:.2f}"
            chunks.append(
                Chunk(
                    id=cid,
                    ep=ep,
                    date=ep_date,
                    context_before=ctx_before,
                    editable=editable,
                    context_after=ctx_after,
                    tickers=ep_tickers,
                    hints=chunk_hints,
                    review_notes=notes[:8],
                )
            )
    return chunks


# ---------------------------------------------------------------------------
# Phonetic similarity & programmatic edit validator
# ---------------------------------------------------------------------------


def _expand_numbers_to_zh(text: str) -> str:
    """Convert Arabic numerals to spoken Mandarin for phonetic comparison (210 -> 二百一十, 005 -> 零零五)."""

    def repl(match: re.Match[str]) -> str:
        s = match.group(0)
        if s.startswith("0") or len(s) > 4:
            return s.translate(_DIGIT_ZH)
        n = int(s)
        if n == 0:
            return "零"
        digits = "零一二三四五六七八九"
        out: list[str] = []
        rem = n
        for unit, name in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
            q, rem = divmod(rem, unit)
            if q:
                out.append(digits[q] + name)
            elif out and rem and out[-1] != "零":
                out.append("零")
        return "".join(out)

    return re.sub(r"\d+", repl, text)


_ZH_INITIALS = (
    "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w",
)
_FUZZY_INITIAL = {
    "zh": "z", "ch": "c", "sh": "s",
    "p": "b", "t": "d", "k": "g",
    "f": "h", "r": "l", "n": "l",
    "q": "j", "x": "s", "c": "z",
}


def _split_syllable(s: str) -> tuple[str, str]:
    for ini in _ZH_INITIALS:
        if s.startswith(ini):
            return ini, s[len(ini) :]
    return "", s


def _fuzzy_final(fin: str) -> str:
    if fin.endswith("ng"):
        fin = fin[:-1]
    if fin == "ong":
        fin = "un"
    return fin


def _syllable_similarity(a: str, b: str) -> float:
    """Mandarin syllable similarity (0..1) weighting initial & final separately."""
    if a == b:
        return 1.0
    if {a, b} == {"er", "liang"}:
        return 0.90
    ia, fa = _split_syllable(a)
    ib, fb = _split_syllable(b)
    fia, fib = _FUZZY_INITIAL.get(ia, ia), _FUZZY_INITIAL.get(ib, ib)
    ffa, ffb = _fuzzy_final(fa), _fuzzy_final(fb)
    if fia == fib and ffa == ffb:
        return 0.95
    if ia == ib and ia:
        init_score = 1.0
    elif fia == fib:
        init_score = 0.85 if fia else 0.70
    elif fia in ("", "y", "w") and fib in ("", "y", "w"):
        init_score = 0.60
    else:
        init_score = 0.0
    fin_score = SequenceMatcher(None, ffa, ffb).ratio() if (ffa or ffb) else 1.0
    return 0.50 * init_score + 0.50 * fin_score


def _zh_syllable_sequence_similarity(pa: list[str], pb: list[str]) -> float:
    if not pa or not pb:
        return 0.0
    if len(pa) == len(pb):
        return sum(_syllable_similarity(x, y) for x, y in zip(pa, pb)) / len(pa)
    m, n = len(pa), len(pb)
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = max(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1] + _syllable_similarity(pa[i - 1], pb[j - 1]))
    return dp[m][n] / max(m, n)


def strip_cjk_affixes(old: str, new: str) -> tuple[str, str]:
    """Strip identical prefix/suffix without splitting inside an ASCII word/number run.

    Prevents shared context words from inflating similarity (``大暴瀉 -> 大暴漲`` scores ``瀉`` vs
    ``漲``, not ``大暴瀉`` vs ``大暴漲``), while keeping single Latin/number tokens intact
    (``LIT -> LITE``, ``55元 -> 550元`` -> ``55`` vs ``550``).
    """
    p, s = core_bounds(old, new)
    # Retreat prefix boundary out of any ASCII alphanumeric run.
    while p > 0 and (_is_word_char(old[p - 1]) or (p < len(old) and _is_word_char(old[p])) or (p < len(new) and _is_word_char(new[p]))):
        if not _is_word_char(old[p - 1]):
            break
        p -= 1
    # Retreat suffix boundary out of any ASCII alphanumeric run.
    while s > 0:
        old_cut = len(old) - s
        new_cut = len(new) - s
        if _is_word_char(old[old_cut]) and (
            (old_cut > p and _is_word_char(old[old_cut - 1])) or (new_cut > p and _is_word_char(new[new_cut - 1]))
        ):
            s -= 1
        elif _is_word_char(old[old_cut]):
            s -= 1
        else:
            break
    core_old = old[p : len(old) - s]
    core_new = new[p : len(new) - s]
    if not core_old or not core_new:
        return old, new
    return core_old, core_new


def phonetic_similarity(a: str, b: str) -> float:
    """Bilingual phonetic/orthographic similarity in [0, 1] for ASR error validation."""
    if not a or not b:
        return 0.0
    a_cjk, b_cjk = bool(_CJK_RE.search(a)), bool(_CJK_RE.search(b))
    a_lat, b_lat = bool(_LATIN_RE.search(a)), bool(_LATIN_RE.search(b))

    scores: list[float] = []

    alnum_a = re.sub(r"[^a-z0-9]", "", a.lower())
    alnum_b = re.sub(r"[^a-z0-9]", "", b.lower())
    if alnum_a and alnum_b and not (a_cjk and b_cjk):
        scores.append(SequenceMatcher(None, alnum_a, alnum_b).ratio())
        da, db = "".join(_DIGIT_RE.findall(a)), "".join(_DIGIT_RE.findall(b))
        if da and db:
            scores.append(SequenceMatcher(None, da, db).ratio())

    if a_lat and b_lat and not a_cjk and not b_cjk:
        scores.append(spelling_score(a, b))

    if a_cjk or b_cjk:
        za, zb = _expand_numbers_to_zh(a), _expand_numbers_to_zh(b)
        pa = [p for p in pinyin_keys(za) if re.search(r"[a-z]", p)]
        pb = [p for p in pinyin_keys(zb) if re.search(r"[a-z]", p)]
        if pa and pb:
            scores.append(_zh_syllable_sequence_similarity(pa, pb))

        if (a_cjk and b_lat and not b_cjk) or (b_cjk and a_lat and not a_cjk):
            cjk_side, lat_side = (a, b) if a_cjk and not b_cjk else (b, a)
            pc = [p for p in pinyin_keys(cjk_side) if re.search(r"[a-z]", p)]
            if pc:
                joined = "".join(pc)
                initials = "".join(p[0] for p in pc)
                scores.append(spelling_score(joined, lat_side))
                scores.append(SequenceMatcher(None, initials, letters(lat_side)).ratio())

    return round(max(scores) if scores else 0.0, 3)


def _exact_matches_with_boundary(text: str, needle: str) -> list[int]:
    """All exact positions of ``needle`` in ``text`` that do not cut through an ASCII word/number."""
    if not needle:
        return []
    left_alnum = _is_word_char(needle[0])
    right_alnum = _is_word_char(needle[-1])
    out: list[int] = []
    i = text.find(needle)
    while i != -1:
        j = i + len(needle)
        ok_left = not (left_alnum and i > 0 and _is_word_char(text[i - 1]))
        ok_right = not (right_alnum and j < len(text) and _is_word_char(text[j]))
        if ok_left and ok_right:
            out.append(i)
        i = text.find(needle, i + 1)
    return out


def validate_edit(
    raw_edit: dict[str, Any],
    editable_by_start: dict[float, str],
    used_spans: dict[float, list[tuple[int, int]]],
    ep: str,
    preferred_terms: Sequence[str] = (),
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Validate one proposed edit. Returns ``(accepted_edit, None)`` or ``(None, rejected_record)``."""
    try:
        start = round(float(raw_edit["start"]), 2)
    except (KeyError, TypeError, ValueError):
        return None, {**raw_edit, "reject_reason": "invalid_start"}

    seg_text = editable_by_start.get(start)
    if seg_text is None:
        return None, {**raw_edit, "reject_reason": "not_editable_segment"}

    old = str(raw_edit.get("from", ""))
    new = str(raw_edit.get("to", ""))
    if not old.strip() or not new.strip() or old == new:
        return None, {**raw_edit, "reject_reason": "empty_or_noop"}

    if old.replace("臺", "台") == new.replace("臺", "台"):
        return None, {**raw_edit, "reject_reason": "variant_only"}

    if _PUNCT_WS_RE.sub("", old) == _PUNCT_WS_RE.sub("", new):
        return None, {**raw_edit, "reject_reason": "punct_only"}

    if len(old) > MAX_FROM_LEN or len(new) > MAX_TO_LEN:
        return None, {**raw_edit, "reject_reason": "too_long"}

    # Exact presence + ASCII word boundary
    positions = _exact_matches_with_boundary(seg_text, old)
    if not positions:
        reason = "word_boundary" if old in seg_text else "not_in_segment"
        return None, {**raw_edit, "reject_reason": reason}

    # Pick first unused, non-overlapping span (preferring spans overlapping a review_term raw_term)
    occupied = used_spans.setdefault(start, [])
    avail = [p for p in positions if all(p + len(old) <= a or p >= b for a, b in occupied)]
    if not avail:
        return None, {**raw_edit, "reject_reason": "overlap_in_segment"}

    pos = avail[0]
    if len(avail) > 1 and preferred_terms:
        pref_spans: list[tuple[int, int]] = []
        for t in preferred_terms:
            if t:
                pref_spans.extend(find_spans(seg_text, t))
        for p in avail:
            if any(p < e and p + len(old) > s for s, e in pref_spans):
                pos = p
                break

    # Core bounds for semantic/profanity/length/phonetic checks
    p_idx, s_idx = core_bounds(old, new)
    raw_core_old = old[p_idx : len(old) - s_idx]
    raw_core_new = new[p_idx : len(new) - s_idx]

    # Profanity protection: reject if any profanity word in old is altered or dropped
    for bad in PROFANITY_WORDS:
        if bad in old and bad not in new:
            return None, {**raw_edit, "reject_reason": "protected_profanity"}

    # Particle / filler protection (block deleting/swapping particles/fillers or inserting filler words,
    # while allowing genuine dropped-character ASR insertions like LIT->LITE, 55->550, 四巫->四巫日)
    cleaned_core_old = _PUNCT_WS_RE.sub("", raw_core_old)
    cleaned_core_new = _PUNCT_WS_RE.sub("", raw_core_new)
    if cleaned_core_old:
        if all(ch in PARTICLES for ch in cleaned_core_old):
            return None, {**raw_edit, "reject_reason": "particle_or_filler"}
        if cleaned_core_old in FILLERS and (
            not cleaned_core_new or cleaned_core_new in FILLERS or all(ch in PARTICLES for ch in cleaned_core_new)
        ):
            return None, {**raw_edit, "reject_reason": "particle_or_filler"}
    else:
        if not cleaned_core_new or all(ch in PARTICLES for ch in cleaned_core_new) or cleaned_core_new in FILLERS:
            return None, {**raw_edit, "reject_reason": "particle_or_filler"}

    # Length change bounds on the changed core
    core_old, core_new = strip_cjk_affixes(old, new)
    both_pure_cjk = (
        bool(_CJK_RE.search(core_old))
        and bool(_CJK_RE.search(core_new))
        and not _LATIN_RE.search(core_old)
        and not _LATIN_RE.search(core_new)
        and not _DIGIT_RE.search(core_old)
        and not _DIGIT_RE.search(core_new)
    )
    if both_pure_cjk:
        if abs(len(core_new) - len(core_old)) > max(2, len(core_old) // 2):
            return None, {**raw_edit, "reject_reason": "length_ratio"}
    else:
        if len(core_new) > max(len(core_old) * 3 + 3, 12) or len(core_old) > max(len(core_new) * 3 + 3, 12):
            return None, {**raw_edit, "reject_reason": "length_ratio"}

    # Phonetic / orthographic similarity on the changed core
    sim = phonetic_similarity(core_old, core_new)
    cross_script = (bool(_CJK_RE.search(core_old)) != bool(_CJK_RE.search(core_new))) and (
        bool(_LATIN_RE.search(core_old)) != bool(_LATIN_RE.search(core_new))
    )
    threshold = MIN_CROSS_SCRIPT_SIM if cross_script else MIN_PHONETIC_SIM
    if sim < threshold:
        return None, {**raw_edit, "reject_reason": "not_similar_sound", "similarity": sim}

    occupied.append((pos, pos + len(old)))
    end = pos + len(old)
    conf = str(raw_edit.get("confidence", "medium")).lower()
    if conf not in CONFIDENCE_RANK:
        conf = "medium"
    etype = str(raw_edit.get("type", "general")).lower()
    if etype not in VALID_TYPES:
        etype = "general"

    accepted = {
        "id": f"{ep}@{start:.2f}#{pos}:{old}",
        "ep": ep,
        "start": start,
        "pos": pos,
        "before": seg_text[max(0, pos - EDGE) : pos],
        "old": old,
        "new": new,
        "after": seg_text[end : end + EDGE],
        "confidence": conf,
        "type": etype,
        "reason": str(raw_edit.get("reason", ""))[:80],
        "similarity": sim,
        "segment_text": seg_text,
    }
    return accepted, None


def validate_chunk_edits(
    chunk: Chunk,
    raw_edits: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    editable_by_start = {round(float(s["start"]), 2): s["text"] for s in chunk.editable}
    preferred = [n["raw_term"] for n in chunk.review_notes if n.get("raw_term")]
    used_spans: dict[float, list[tuple[int, int]]] = {}
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for raw in raw_edits:
        ok, bad = validate_edit(raw, editable_by_start, used_spans, chunk.ep, preferred)
        if ok is not None:
            accepted.append(ok)
        elif bad is not None:
            rejected.append(bad)
    return accepted, rejected


# ---------------------------------------------------------------------------
# Prompting & LM Studio JSON-schema call
# ---------------------------------------------------------------------------


EDIT_RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["check", "edits"],
    "properties": {
        "check": {"type": "string"},
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["start", "from", "to", "confidence", "type", "reason"],
                "properties": {
                    "start": {"type": "number"},
                    "from": {"type": "string"},
                    "to": {"type": "string"},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "type": {"type": "string", "enum": list(VALID_TYPES)},
                    "reason": {"type": "string"},
                },
            },
        },
    },
}


def build_prompt(chunk: Chunk) -> str:
    parts: list[str] = []
    header = f"集數：{chunk.ep}" + (f"（{chunk.date}）" if chunk.date else "")
    parts.append(header)
    if chunk.tickers:
        parts.append("本集討論標的／族群：" + "；".join(t[:50] for t in chunk.tickers))
    if chunk.review_notes:
        lines = ["審核報告標記的疑似錯字（請逐一核對，並留意同段其他明顯同音錯字）："]
        for n in chunk.review_notes:
            sus = f" → 疑似：{n['suspected_term']}" if n.get("suspected_term") else ""
            note = f"（{n['note'][:120]}）" if n.get("note") else ""
            lines.append(f"- 「{n['raw_term']}」{sus}{note}")
        parts.append("\n".join(lines))
    if chunk.hints:
        parts.append("詞彙說明：\n" + "\n".join(f"- {h}" for h in chunk.hints))

    if chunk.context_before:
        parts.append("【前文（僅供上下文，勿改）】\n" + "\n".join(f"[{s['start']:.2f}] {s['text']}" for s in chunk.context_before))
    parts.append("【可修改段落（僅針對此區塊輸出修改）】\n" + "\n".join(f"[{s['start']:.2f}] {s['text']}" for s in chunk.editable))
    if chunk.context_after:
        parts.append("【後文（僅供上下文，勿改）】\n" + "\n".join(f"[{s['start']:.2f}] {s['text']}" for s in chunk.context_after))
    parts.append("請先在 check 中簡短說明判斷（50字內），再於 edits 列出所有應修正項目（無須修改時 edits 為 []）：")
    return "\n\n".join(parts)


def ask_chunk(
    chunk: Chunk,
    url: str,
    model: str,
    temperature: float = PASS1_TEMP,
    timeout: float = 600.0,
    system_prompt: str = SYSTEM_PROMPT,
) -> tuple[str, list[dict[str, Any]]]:
    body = {
        "model": model,
        "temperature": temperature,
        "max_tokens": 640,
        "reasoning_effort": "none",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_prompt(chunk)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "transcript_edits", "strict": True, "schema": EDIT_RESPONSE_SCHEMA},
        },
    }
    request = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    content = payload["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    edits = parsed.get("edits")
    if not isinstance(edits, list):
        raise ValueError(f"expected list for edits, got {type(edits).__name__}")
    return str(parsed.get("check", ""))[:200], edits


def _ask_with_retry(
    chunk: Chunk, url: str, model: str, temperature: float, system_prompt: str = SYSTEM_PROMPT
) -> tuple[str, list[dict[str, Any]] | None, str | None]:
    last: Exception | None = None
    for attempt in range(3):
        try:
            check, edits = ask_chunk(chunk, url, model, temperature=temperature, system_prompt=system_prompt)
            return check, edits, None
        except Exception as exc:  # noqa: BLE001 - transient server/network/parse hiccup
            last = exc
            time.sleep(5 * (attempt + 1))
    return "", None, str(last)


def edit_core_key(edit: dict[str, Any]) -> tuple[float, int, str, str]:
    """Canonical key for the minimal changed substring so ``文件→穩健`` matches ``文件的→穩健的``."""
    old, new = edit["old"], edit["new"]
    p, s = core_bounds(old, new)
    return (round(float(edit["start"]), 2), int(edit["pos"]) + p, old[p : len(old) - s], new[p : len(new) - s])


def process_chunk(
    chunk: Chunk,
    url: str,
    model: str,
    passes: int = 1,
    confirm: bool = False,
    system_prompt: str = SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Run pass 1 (and optionally pass 2 / confirm) and validate all edits for one chunk."""
    check1, p1_raw, err1 = _ask_with_retry(chunk, url, model, PASS1_TEMP, system_prompt=system_prompt)
    if err1 is not None or p1_raw is None:
        return {
            "id": chunk.id,
            "ep": chunk.ep,
            "model": model,
            "review_notes": chunk.review_notes,
            "error": err1 or "unknown",
            "accepted": [],
            "rejected": [],
        }
    acc1, rej1 = validate_chunk_edits(chunk, p1_raw)

    run_pass2 = (passes >= 2) or (confirm and bool(acc1))
    p2_raw: list[dict[str, Any]] | None = None
    err2: str | None = None
    if run_pass2:
        _, p2_raw, err2 = _ask_with_retry(chunk, url, model, PASS2_TEMP, system_prompt=system_prompt)
        if err2 is None and p2_raw is not None:
            acc2, _ = validate_chunk_edits(chunk, p2_raw)
            keys2 = {edit_core_key(e) for e in acc2}
            for e in acc1:
                e["agreed"] = edit_core_key(e) in keys2
        else:
            for e in acc1:
                e["agreed"] = None
    else:
        for e in acc1:
            e["agreed"] = None

    row: dict[str, Any] = {
        "id": chunk.id,
        "ep": chunk.ep,
        "model": model,
        "editable_starts": [s["start"] for s in chunk.editable],
        "review_notes": chunk.review_notes,
        "check": check1,
        "pass1_raw": p1_raw,
        "accepted": acc1,
        "rejected": rej1,
    }
    if p2_raw is not None:
        row["pass2_raw"] = p2_raw
    if err2 is not None:
        row["pass2_error"] = err2
    return row


def run_corrections(
    chunks: list[Chunk],
    out_path: Path,
    url: str,
    model: str,
    workers: int = 4,
    passes: int = 1,
    confirm: bool = False,
    limit: int | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> Counter:
    done = {r["id"] for r in read_rows(out_path) if not r.get("error")}
    todo = [c for c in chunks if c.id not in done]
    print(f"{len(chunks)} chunks in scope, {len(chunks) - len(todo)} already done, {len(todo)} to go", flush=True)
    if limit is not None:
        todo = todo[:limit]
    if not todo:
        return Counter()

    counts: Counter = Counter()
    lock = threading.Lock()
    t0 = time.time()
    report_every = 1 if len(todo) <= 15 else 5
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pool = ThreadPoolExecutor(workers)
    completed = 0
    max_in_flight = max(1, workers) * 4
    it = iter(todo)
    try:
        with out_path.open("a", encoding="utf-8", newline="\n") as out:
            pending = set()
            for _ in range(min(len(todo), max_in_flight)):
                nxt = next(it, None)
                if nxt is not None:
                    pending.add(pool.submit(process_chunk, nxt, url, model, passes, confirm, system_prompt))
            while pending:
                finished, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for future in finished:
                    completed += 1
                    row = future.result()
                    if row.get("error"):
                        counts["errors"] += 1
                    else:
                        counts["chunks"] += 1
                        counts["accepted"] += len(row["accepted"])
                        counts["agreed"] += sum(1 for e in row["accepted"] if e.get("agreed") is True)
                        counts["rejected"] += len(row["rejected"])
                    with lock:
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out.flush()
                    if completed % report_every == 0 or completed == len(todo):
                        rate = (time.time() - t0) / completed
                        eta = rate * (len(todo) - completed) / 60
                        print(
                            f"{completed}/{len(todo)}  {dict(counts)}  {rate:.1f}s/chunk, ~{eta:.1f} min left",
                            flush=True,
                        )
                    nxt = next(it, None)
                    if nxt is not None:
                        pending.add(pool.submit(process_chunk, nxt, url, model, passes, confirm, system_prompt))
    except KeyboardInterrupt:
        print(
            f"\nInterrupted after {completed}/{len(todo)} chunks (progress flushed). Re-run the same command to resume.",
            flush=True,
        )
        pool.shutdown(wait=False, cancel_futures=True)
        os._exit(130)
    else:
        pool.shutdown(wait=True)
    return counts


# ---------------------------------------------------------------------------
# Report & Apply
# ---------------------------------------------------------------------------


def load_accepted_edits(out_path: Path) -> dict[str, dict[str, Any]]:
    """Latest non-error accepted edits indexed by edit ``id``."""
    latest_chunks: dict[str, dict[str, Any]] = {}
    for row in read_rows(out_path):
        if not row.get("error"):
            latest_chunks[row["id"]] = row
    edits: dict[str, dict[str, Any]] = {}
    for row in latest_chunks.values():
        model = row.get("model", DEFAULT_MODEL)
        for e in row.get("accepted", []):
            edits[e["id"]] = {**e, "model": model, "chunk_id": row["id"], "review_notes": row.get("review_notes", [])}
    return edits


def print_report(out_path: Path, export_review: Path | None = None) -> int:
    rows = read_rows(out_path)
    latest: dict[str, dict[str, Any]] = {}
    errors = 0
    for r in rows:
        if r.get("error"):
            errors += 1
        else:
            latest[r["id"]] = r
    accepted = [e for r in latest.values() for e in r.get("accepted", [])]
    rejected = [e for r in latest.values() for e in r.get("rejected", [])]
    print(f"chunks done: {len(latest)}  errors: {errors}")
    print(
        f"accepted edits: {len(accepted)}  "
        f"(agreed={sum(1 for e in accepted if e.get('agreed') is True)}, "
        f"disagreed={sum(1 for e in accepted if e.get('agreed') is False)}, "
        f"single_pass={sum(1 for e in accepted if e.get('agreed') is None)})"
    )
    print("  by confidence:", dict(Counter(e["confidence"] for e in accepted)))
    print("  by type:      ", dict(Counter(e["type"] for e in accepted)))
    print(f"rejected edits: {len(rejected)}")
    if rejected:
        print("  by reason:    ", dict(Counter(e.get("reject_reason", "unknown") for e in rejected)))

    if export_review:
        lines: list[str] = []
        for r in sorted(latest.values(), key=lambda x: (int(x["ep"][2:]) if x["ep"][2:].isdigit() else 0, x["id"])):
            for e in r.get("accepted", []):
                ag = "AGREED" if e.get("agreed") is True else "DISAGREED" if e.get("agreed") is False else "1PASS"
                seg = e.get("segment_text", "")
                p = e["pos"]
                o = e["old"]
                marked = seg[:p] + f"【{o}→{e['new']}】" + seg[p + len(o) :]
                lines.append(
                    f"{e['id']} | {ag} | {e['confidence']} | {e['type']} | sim={e.get('similarity')} | "
                    f"{marked}  // {e.get('reason', '')}"
                )
        export_review.parent.mkdir(parents=True, exist_ok=True)
        export_review.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        print(f"exported {len(lines)} review lines to {export_review}")
    return 0


def apply_corrections(
    out_path: Path,
    review_path: Path,
    transcripts_dir: Path,
    corrections_dir: Path,
    write: bool = False,
    only_agreed: bool = False,
    min_confidence: str = "low",
) -> int:
    """Turn validated + reviewed edits from ``qwen_correct.jsonl`` into overlay edits (source ``llm:<model>``)."""
    accepted = load_accepted_edits(out_path)
    overrides: dict[str, str] = {}
    if review_path.exists():
        overrides = json.loads(review_path.read_text(encoding="utf-8")).get("overrides", {})
    unknown = sorted(set(overrides) - set(accepted))
    if unknown:
        raise SystemExit(f"review overrides unknown ids: {unknown[:5]}")

    min_rank = CONFIDENCE_RANK[min_confidence]
    by_ep: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    skipped_filter = 0
    for eid, edit in accepted.items():
        if eid in overrides:
            final_text = overrides[eid]
            if final_text == edit["old"] or not final_text:
                continue
            by_ep[edit["ep"]].append((edit, final_text))
            continue
        if only_agreed and edit.get("agreed") is not True:
            skipped_filter += 1
            continue
        if CONFIDENCE_RANK.get(edit.get("confidence", "low"), 0) < min_rank:
            skipped_filter += 1
            continue
        by_ep[edit["ep"]].append((edit, edit["new"]))

    totals: Counter = Counter()
    if skipped_filter:
        totals["filtered"] = skipped_filter
    for ep in sorted(by_ep, key=lambda k: int(k[2:]) if k[2:].isdigit() else 0):
        matches = list(transcripts_dir.glob(f"{ep}_*.json"))
        if not matches:
            totals["missing_transcript"] += len(by_ep[ep])
            continue
        segments = {round(float(s["start"]), 2): s for s in json.loads(matches[0].read_text(encoding="utf-8"))["segments"]}
        edits = load_edits(ep, corrections_dir)
        per_seg: dict[float, list[tuple[dict[str, Any], str]]] = defaultdict(list)
        for item, answer in by_ep[ep]:
            per_seg[round(float(item["start"]), 2)].append((item, answer))

        for start, items in sorted(per_seg.items()):
            segment = segments.get(start)
            if segment is None:
                totals["stale"] += len(items)
                continue
            original = text = segment["text"]
            taken = -1
            applied_items: list[tuple[dict[str, Any], str]] = []
            for item, answer in sorted(items, key=lambda x: -x[0]["pos"]):
                pos, old = item["pos"], item["old"]
                end = pos + len(old)
                fixed_end = pos + len(answer)
                if (
                    original[pos:fixed_end] == answer
                    and original[:pos].endswith(item["before"])
                    and original[fixed_end:].startswith(item["after"])
                ):
                    totals["already"] += 1
                    continue
                if (
                    original[pos:end] != old
                    or not original[:pos].endswith(item["before"])
                    or not original[end:].startswith(item["after"])
                ):
                    totals["stale"] += 1
                    continue
                if taken != -1 and end > taken:
                    totals["overlap"] += 1
                    continue
                text, taken = text[:pos] + answer + text[end:], pos
                applied_items.append((item, answer))
                totals["applied"] += 1
            if text != segment["text"]:
                note = "; ".join(f"{it['old']}→{ans} ({it['type']})" for it, ans in reversed(applied_items))
                record_change(edits, segment, text, f"llm:{applied_items[0][0]['model']}", note)
        if write:
            save_edits(ep, edits, corrections_dir)
    print(f"{'wrote' if write else 'would write'}: {dict(totals)} across {len(by_ep)} episodes")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "report", "apply"])
    parser.add_argument(
        "--mode",
        choices=["review-terms", "low-conf", "full"],
        default="review-terms",
        help="review-terms (Stage 5B default) | low-conf (Whisper low-prob clusters) | full (all segments sliding window)",
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="OpenAI-compatible base URL (env LMSTUDIO_URL)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--passes", type=int, choices=[1, 2], default=1, help="1=single pass; 2=two passes on all chunks")
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="smart two-pass: run pass 2 (temp=0.3) only when pass 1 produces ≥1 validated edit",
    )
    parser.add_argument("--dry-run", action="store_true", help="run: only count chunks and print a sample prompt")
    parser.add_argument("--limit", type=int, default=None, help="run: process at most this many chunks (resumable)")
    parser.add_argument("--episodes", default="", help="comma-separated episode filter, e.g. EP497,EP718,EP329")
    parser.add_argument("--ep-range", type=float, nargs=2, metavar=("START", "END"), help="sweep: episode number range")
    parser.add_argument("--newest-first", action="store_true", help="sweep: order episodes newest first")
    parser.add_argument("--max-word-prob", type=float, default=DEFAULT_LOWCONF_MAX_PROB, help="low-conf threshold")
    parser.add_argument("--window-segs", type=int, default=DEFAULT_FULL_WINDOW_SEGS, help="full-mode segments per chunk")
    parser.add_argument("--include-listener-ids", action="store_true", help="include listener ID/nickname review_terms")
    parser.add_argument("--spots-file", type=Path, default=None, help="JSONL of extra target spots")
    parser.add_argument("--no-default-spots", action="store_true", help="skip default step5b_extra_spots.jsonl")
    parser.add_argument("--transcripts-dir", type=Path, default=TRANSCRIPTS_DIR)
    parser.add_argument("--corrections-dir", type=Path, default=CORRECTIONS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--glossary", type=Path, default=GLOSSARY_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--review-file", type=Path, default=None)
    parser.add_argument("--export-review", type=Path, default=None, help="report: dump readable edit list to file")
    parser.add_argument("--write", action="store_true", help="apply: save overlay edits (default: dry-run)")
    parser.add_argument("--only-agreed", action="store_true", help="apply: only auto-apply two-pass agreed edits")
    parser.add_argument("--min-confidence", choices=["low", "medium", "high"], default="low")
    args = parser.parse_args(argv)

    queue_dir = args.corrections_dir / "queue" if args.corrections_dir != CORRECTIONS_DIR else QUEUE_DIR
    default_out = (
        LOWCONF_OUTPUT_FILE if args.mode == "low-conf" else FULL_OUTPUT_FILE if args.mode == "full" else OUTPUT_FILE
    )
    default_rev = (
        LOWCONF_REVIEW_FILE if args.mode == "low-conf" else FULL_REVIEW_FILE if args.mode == "full" else REVIEW_FILE
    )
    out_path = args.out or queue_dir / default_out
    review_path = args.review_file or queue_dir / default_rev

    if args.command == "report":
        return print_report(out_path, args.export_review)
    if args.command == "apply":
        return apply_corrections(
            out_path,
            review_path,
            args.transcripts_dir,
            args.corrections_dir,
            write=args.write,
            only_agreed=args.only_agreed,
            min_confidence=args.min_confidence,
        )

    ep_list = [e.strip() for e in args.episodes.split(",") if e.strip()] or None
    if args.mode == "review-terms":
        spots = args.spots_file
        if spots is None and not args.no_default_spots:
            default_spots = queue_dir / DEFAULT_EXTRA_SPOTS
            if default_spots.exists():
                spots = default_spots
        chunks = build_chunks(
            transcripts_dir=args.transcripts_dir,
            reports_dir=args.reports_dir,
            hints_path=queue_dir / HINTS,
            glossary_path=args.glossary,
            manifest_path=args.manifest,
            spots_file=spots,
            episodes=ep_list,
            include_listener_ids=args.include_listener_ids,
        )
        sys_prompt = SYSTEM_PROMPT
    else:
        chunks = build_sweep_chunks(
            mode=args.mode,
            transcripts_dir=args.transcripts_dir,
            reports_dir=args.reports_dir,
            hints_path=queue_dir / HINTS,
            glossary_path=args.glossary,
            manifest_path=args.manifest,
            episodes=ep_list,
            ep_range=tuple(args.ep_range) if args.ep_range else None,
            newest_first=args.newest_first,
            max_word_prob=args.max_word_prob,
            window_segs=args.window_segs,
        )
        sys_prompt = SWEEP_SYSTEM_PROMPT

    if args.dry_run:
        done = {r["id"] for r in read_rows(out_path) if not r.get("error")}
        todo = [c for c in chunks if c.id not in done]
        total_editable = sum(len(c.editable) for c in chunks)
        total_notes = sum(len(c.review_notes) for c in chunks)
        eps_n = len({c.ep for c in chunks})
        print(
            f"mode={args.mode} chunks: {len(chunks)} across {eps_n} episodes "
            f"(editable segs={total_editable}, notes={total_notes}, already_done={len(chunks) - len(todo)}, to_go={len(todo)})"
        )
        if chunks:
            sample = chunks[0]
            print(f"\n--- Sample prompt ({sample.id}) ---\n{build_prompt(sample)}")
        return 0

    run_corrections(
        chunks,
        out_path,
        url=args.url,
        model=args.model,
        workers=args.workers,
        passes=args.passes,
        confirm=args.confirm,
        limit=args.limit,
        system_prompt=sys_prompt,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
