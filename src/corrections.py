"""Correction overlay: keep ASR output immutable and store every accepted fix as a replayable edit.

A segment's published text is always derived, never hand-edited:

    text = apply_edits(normalize_segment_text(raw_text), overlay edits for that segment)

Edits live in ``data/corrections/<EPn>.jsonl`` (one JSON object per line). Within a segment the
file order is the application order. Each edit records the corrected text to its left
(``before``), the original text to its right (``after``) and the character offset (``pos``) of
``from`` in the working string at the moment it is applied, so it can be replayed after the
glossary changes, and re-anchored by time and context after a re-transcription.

CLI (CPU only)::

    python -m src.corrections migrate      # one-off: capture current hand corrections as edits
    python -m src.corrections rebuild      # regenerate transcripts from raw_text + glossary + edits
    python -m src.corrections rebuild --check   # verify without writing (non-zero exit on drift)
    python -m src.corrections stats
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.config import CORRECTIONS_DIR, PROJECT_ROOT, TRANSCRIPTS_DIR

CONTEXT_CHARS = 4
MERGE_GAP_CHARS = 1
RETIME_WINDOW_SECONDS = 15.0

# Latin words / numbers / tickers stay whole so English fixes read as word swaps.
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.'&+\-]*|\s+|[\s\S]")
_EP_KEY_RE = re.compile(r"^(EP\d+)")


def episode_key(slug: str) -> str:
    """Return the stable episode key (``EP123``) for a transcript slug."""
    match = _EP_KEY_RE.match(slug)
    return match.group(1) if match else slug


def tokenize(text: str) -> list[str]:
    """Split text into Latin-word / whitespace / single-character tokens (lossless)."""
    return _TOKEN_RE.findall(text)


@dataclass
class Edit:
    start: float
    pos: int
    before: str
    old: str
    new: str
    after: str
    source: str
    note: str = ""

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "start": self.start,
            "pos": self.pos,
            "before": self.before,
            "from": self.old,
            "to": self.new,
            "after": self.after,
            "source": self.source,
        }
        if self.note:
            data["note"] = self.note
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Edit":
        return cls(
            start=round(float(data["start"]), 3),
            pos=int(data.get("pos", 0)),
            before=str(data.get("before", "")),
            old=str(data.get("from", "")),
            new=str(data.get("to", "")),
            after=str(data.get("after", "")),
            source=str(data.get("source", "")),
            note=str(data.get("note", "")),
        )


def _merged_opcodes(a: list[str], b: list[str]) -> list[tuple[int, int, int, int]]:
    """Non-equal opcode spans (token indices), merging spans separated by tiny equal runs."""
    groups: list[list[int]] = []
    pending_equal: tuple[int, int, int, int] | None = None
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            pending_equal = (i1, i2, j1, j2)
            continue
        gap_chars = len("".join(a[pending_equal[0] : pending_equal[1]])) if pending_equal else None
        if groups and pending_equal and gap_chars is not None and gap_chars <= MERGE_GAP_CHARS:
            groups[-1][1] = i2
            groups[-1][3] = j2
        else:
            groups.append([i1, i2, j1, j2])
        pending_equal = None
    return [tuple(g) for g in groups]  # type: ignore[misc]


def diff_to_edits(
    base: str,
    target: str,
    start: float,
    source: str,
    note: str = "",
    context: int = CONTEXT_CHARS,
) -> list[Edit]:
    """Express ``base -> target`` as ordered, context-anchored edits (left to right)."""
    if base == target:
        return []
    a, b = tokenize(base), tokenize(target)
    a_off = [0]
    for tok in a:
        a_off.append(a_off[-1] + len(tok))
    b_off = [0]
    for tok in b:
        b_off.append(b_off[-1] + len(tok))

    edits: list[Edit] = []
    for i1, i2, j1, j2 in _merged_opcodes(a, b):
        ci1, ci2, cj1, cj2 = a_off[i1], a_off[i2], b_off[j1], b_off[j2]
        edits.append(
            Edit(
                start=round(float(start), 3),
                pos=cj1,
                before=target[max(0, cj1 - context) : cj1],
                old=base[ci1:ci2],
                new=target[cj1:cj2],
                after=base[ci2 : ci2 + context],
                source=source,
                note=note,
            )
        )
    return edits


def _find_all(text: str, pattern: str) -> list[int]:
    if not pattern:
        return []
    hits: list[int] = []
    idx = text.find(pattern)
    while idx != -1:
        hits.append(idx)
        idx = text.find(pattern, idx + 1)
    return hits


def _relaxed_contexts(edit: Edit) -> Iterable[tuple[str, str]]:
    """Progressively shorter anchors, tried after the full context fails."""
    seen = {(edit.before, edit.after)}
    for size in (2, 1):
        pair = (edit.before[-size:] if edit.before else "", edit.after[:size])
        if pair not in seen:
            seen.add(pair)
            yield pair
    if len(edit.old) >= 2 and ("", "") not in seen:
        yield "", ""


def _is_word_char(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _splits_word(text: str, s: int, e: int) -> bool:
    """True when ``text[s:e]`` starts or ends inside a Latin word or number (``Marvel`` in ``Marvell``)."""
    if s == e:
        return False
    return (s > 0 and _is_word_char(text[s - 1]) and _is_word_char(text[s])) or (
        e < len(text) and _is_word_char(text[e - 1]) and _is_word_char(text[e])
    )


def _locate(text: str, edit: Edit, before: str, after: str, relaxed: bool) -> int | None:
    """Index of ``edit.old`` anchored by ``before``/``after``, closest to ``edit.pos``; None if absent."""
    if relaxed and not edit.old and not (before or after):
        return None
    starts = [
        i + len(before)
        for i in _find_all(text, before + edit.old + after)
        if not _splits_word(text, i + len(before), i + len(before) + len(edit.old))
    ]
    if not starts:
        return None
    s = min(starts, key=lambda i: abs(i - edit.pos))
    if relaxed and abs(s - edit.pos) > max(20, len(text) // 4):
        return None
    return s


def _already_applied(text: str, edit: Edit, before: str, after: str) -> bool:
    if edit.new == edit.old or not (edit.new or before or after):
        return False
    return any(
        not _splits_word(text, i + len(before), i + len(before) + len(edit.new))
        for i in _find_all(text, before + edit.new + after)
    )


def apply_edit(text: str, edit: Edit) -> tuple[str, str]:
    """Apply one edit; returns (new_text, status): applied / applied_relaxed / already / conflict.

    A full-context match of the corrected text is checked before any relaxed match of the old
    text, so an edit that is already in place (e.g. now fixed by the glossary) is never applied
    twice, and matches never start or end inside a Latin word (``Ida`` in ``Florida``).
    """
    status = "applied"
    s = _locate(text, edit, edit.before, edit.after, relaxed=False)
    if s is None:
        if _already_applied(text, edit, edit.before, edit.after):
            return text, "already"
        status = "applied_relaxed"
        for before, after in _relaxed_contexts(edit):
            s = _locate(text, edit, before, after, relaxed=True)
            if s is not None:
                break
    if s is None:
        if _already_applied(text, edit, edit.before[-1:], edit.after[:1]):
            return text, "already"
        return text, "conflict"
    return text[:s] + edit.new + text[s + len(edit.old) :], status


def apply_edits(text: str, edits: Sequence[Edit]) -> tuple[str, list[str]]:
    statuses: list[str] = []
    for edit in edits:
        text, status = apply_edit(text, edit)
        statuses.append(status)
    return text, statuses


# ---------------------------------------------------------------------------
# Overlay storage
# ---------------------------------------------------------------------------


def overlay_path(key: str, corrections_dir: Path = CORRECTIONS_DIR) -> Path:
    return corrections_dir / f"{key}.jsonl"


def load_edits(key: str, corrections_dir: Path = CORRECTIONS_DIR) -> list[Edit]:
    path = overlay_path(key, corrections_dir)
    if not path.exists():
        return []
    edits: list[Edit] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            edits.append(Edit.from_json(json.loads(line)))
    return edits


def save_edits(key: str, edits: Sequence[Edit], corrections_dir: Path = CORRECTIONS_DIR) -> Path | None:
    """Persist edits sorted by segment start; order within a segment is preserved."""
    path = overlay_path(key, corrections_dir)
    if not edits:
        path.unlink(missing_ok=True)
        return None
    ordered = sorted(edits, key=lambda e: e.start)  # stable: keeps per-segment application order
    corrections_dir.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(e.to_json(), ensure_ascii=False) + "\n" for e in ordered)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(body, encoding="utf-8")
    tmp.replace(path)
    return path


@dataclass
class OverlayReport:
    counts: Counter
    conflicts: list[dict[str, Any]]

    @property
    def ok(self) -> bool:
        return not self.conflicts


def apply_overlay(
    segments: list[dict[str, Any]],
    edits: Sequence[Edit],
    retime_window: float = RETIME_WINDOW_SECONDS,
) -> OverlayReport:
    """Apply overlay edits to postprocessed segments in place.

    Edits are matched to the segment with the same start time. If none exists (the episode was
    re-transcribed and re-segmented), nearby segments are tried with strict context only.
    """
    by_start: dict[float, int] = {round(float(seg["start"]), 3): i for i, seg in enumerate(segments)}
    grouped: dict[float, list[Edit]] = defaultdict(list)
    for edit in edits:
        grouped[edit.start].append(edit)

    counts: Counter = Counter()
    conflicts: list[dict[str, Any]] = []
    for start, group in grouped.items():
        idx = by_start.get(start)
        if idx is not None:
            text, statuses = apply_edits(segments[idx]["text"], group)
            segments[idx]["text"] = text
            for edit, status in zip(group, statuses):
                counts[status] += 1
                if status == "conflict":
                    conflicts.append({**edit.to_json(), "segment_text": segments[idx]["text"]})
            continue
        nearby = sorted(
            (i for i, seg in enumerate(segments) if abs(float(seg["start"]) - start) <= retime_window),
            key=lambda i: abs(float(segments[i]["start"]) - start),
        )
        for edit in group:
            status = "conflict"
            for i in nearby:
                seg_text = segments[i]["text"]
                s = _locate(seg_text, edit, edit.before, edit.after, relaxed=False)
                if s is not None:
                    segments[i]["text"] = seg_text[:s] + edit.new + seg_text[s + len(edit.old) :]
                    status = "retimed"
                    break
            if status == "conflict" and any(
                _already_applied(segments[i]["text"], edit, edit.before, edit.after) for i in nearby
            ):
                status = "already"
            counts[status] += 1
            if status == "conflict":
                conflicts.append({**edit.to_json(), "segment_text": None})
    return OverlayReport(counts=counts, conflicts=conflicts)


def record_change(
    edits: list[Edit],
    segment: dict[str, Any],
    desired_text: str,
    source: str,
    note: str = "",
) -> list[Edit]:
    """Append edits turning ``segment['text']`` into ``desired_text`` and update the segment."""
    new_edits = diff_to_edits(segment["text"], desired_text, segment["start"], source, note)
    edits.extend(new_edits)
    segment["text"] = desired_text
    return new_edits


# ---------------------------------------------------------------------------
# Migration of pre-overlay hand corrections
# ---------------------------------------------------------------------------


def _git(*args: str) -> str:
    # quotepath=false: otherwise CJK file names arrive octal-escaped ("\345\217...").
    return subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout


def collect_git_provenance() -> dict[tuple[str, str], str]:
    """Map (episode key, segment text) -> short hash of the last commit that wrote that text."""
    commits = _git("log", "--reverse", "--format=%h", "--diff-filter=M", "--", "data/transcripts").split()
    provenance: dict[tuple[str, str], str] = {}
    for commit in commits:
        current_key = ""
        for line in _git("show", "--format=", "--unified=0", commit, "--", "data/transcripts").splitlines():
            if line.startswith("+++ "):
                # git paths always use "/"; Path() would also split on "\" under Windows.
                current_key = episode_key(line[4:].strip().strip('"').rsplit("/", 1)[-1])
                continue
            if not line.startswith('+      "text": '):
                continue
            try:
                text = json.loads("{" + line[1:].strip().rstrip(",") + "}")["text"]
            except json.JSONDecodeError:
                continue
            provenance[(current_key, text)] = commit
    return provenance


def _load_transcribe():
    from opencc import OpenCC

    from src import transcribe

    return transcribe, OpenCC(transcribe.OPENCC_CONFIG)


def migrate(transcripts_dir: Path, corrections_dir: Path, dry_run: bool, force: bool) -> int:
    transcribe, cc = _load_transcribe()
    glossary = transcribe.load_glossary()
    existing = sorted(corrections_dir.glob("EP*.jsonl")) if corrections_dir.exists() else []
    if existing and not force and not dry_run:
        print(f"{corrections_dir} already has {len(existing)} overlay files; use --force to rebuild them.")
        return 2

    provenance = collect_git_provenance()
    sources: Counter = Counter()
    total_segments = changed_segments = failures = 0
    for json_path in sorted(transcripts_dir.glob("EP*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        key = episode_key(payload["slug"])
        edits: list[Edit] = []
        for seg in payload["segments"]:
            total_segments += 1
            base = transcribe.normalize_segment_text(
                seg.get("raw_text", seg["text"]), cc, glossary.exact_replacements
            )
            if base == seg["text"]:
                continue
            changed_segments += 1
            commit = provenance.get((key, seg["text"]))
            source = f"git:{commit}" if commit else "pre-review"
            seg_edits = diff_to_edits(base, seg["text"], seg["start"], source)
            replayed, statuses = apply_edits(base, seg_edits)
            if replayed != seg["text"] or any(s != "applied" for s in statuses):
                failures += 1
                print(f"  ! {key} @{seg['start']}: edits do not replay exactly", file=sys.stderr)
                continue
            sources[source] += len(seg_edits)
            edits.extend(seg_edits)
        if not dry_run:
            save_edits(key, edits, corrections_dir)
    print(
        f"segments={total_segments} corrected_segments={changed_segments} "
        f"edits={sum(sources.values())} replay_failures={failures}"
    )
    for source, n in sources.most_common():
        print(f"  {source:<14} {n}")
    return 1 if failures else 0


def rebuild(transcripts_dir: Path, corrections_dir: Path, only: set[str], check: bool) -> int:
    transcribe, cc = _load_transcribe()
    glossary = transcribe.load_glossary()
    totals: Counter = Counter()
    drift: list[str] = []
    md_drift: list[str] = []
    conflicts = 0
    for json_path in sorted(transcripts_dir.glob("EP*.json")):
        key = episode_key(json_path.stem)
        if only and key not in only:
            continue
        result = transcribe.rebuild_transcript_files(
            json_path, glossary=glossary, converter=cc, corrections_dir=corrections_dir, write=not check
        )
        totals.update(result["overlay"].counts)
        conflicts += len(result["overlay"].conflicts)
        for item in result["overlay"].conflicts:
            print(f"  conflict {key} @{item['start']}: {item['from']!r} -> {item['to']!r}", file=sys.stderr)
        if result["json_changed"]:
            drift.append(key)
        if result["md_changed"]:
            md_drift.append(key)
    verb = "would change" if check else "changed"
    print(
        f"episodes {verb}: json={len(drift)} md={len(md_drift)}  "
        f"overlay: {dict(sorted(totals.items()))}  conflicts: {conflicts}"
    )
    for label, keys in (("json", drift), ("md", md_drift)):
        if keys:
            print(f"  {label}: " + " ".join(keys[:20]) + (" ..." if len(keys) > 20 else ""))
    return 1 if (check and (drift or md_drift)) or conflicts else 0


def stats(corrections_dir: Path) -> int:
    by_source: Counter = Counter()
    episodes = 0
    for path in sorted(corrections_dir.glob("EP*.jsonl")):
        episodes += 1
        for edit in load_edits(path.stem, corrections_dir):
            by_source[edit.source] += 1
    print(f"episodes with edits: {episodes}  total edits: {sum(by_source.values())}")
    for source, n in by_source.most_common():
        print(f"  {source:<16} {n}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--transcripts-dir", type=Path, default=TRANSCRIPTS_DIR)
    parser.add_argument("--corrections-dir", type=Path, default=CORRECTIONS_DIR)
    sub = parser.add_subparsers(dest="command", required=True)
    p_migrate = sub.add_parser("migrate", help="capture current hand corrections as overlay edits")
    p_migrate.add_argument("--dry-run", action="store_true")
    p_migrate.add_argument("--force", action="store_true")
    p_rebuild = sub.add_parser("rebuild", help="regenerate transcripts from raw_text + glossary + overlay")
    p_rebuild.add_argument("--ep", nargs="*", default=[], help="limit to episode keys, e.g. EP12 EP345")
    p_rebuild.add_argument("--check", action="store_true", help="verify only; exit 1 on drift or conflicts")
    sub.add_parser("stats", help="summarize overlay edits by source")
    args = parser.parse_args(argv)

    if args.command == "migrate":
        return migrate(args.transcripts_dir, args.corrections_dir, args.dry_run, args.force)
    if args.command == "rebuild":
        return rebuild(args.transcripts_dir, args.corrections_dir, set(args.ep), args.check)
    return stats(args.corrections_dir)


if __name__ == "__main__":
    raise SystemExit(main())
