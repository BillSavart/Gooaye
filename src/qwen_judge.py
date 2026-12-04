"""Judge mined ASR errors occurrence by occurrence with the local Qwen model (handoff steps 2/5).

A string rule cannot tell 微影 (lithography) from 微影 that should be 緯穎 (Wiwynn, 6669), so mined
pairs K -> V from ``dict_candidates.jsonl`` are not applied globally. Instead every occurrence of K
in the current transcripts is shown to Qwen with ~150 characters of context, and Qwen picks K, V or
``unsure``. Qwen only proposes: results land in the queue and need human review before they become
overlay edits.

Occurrences of different pairs that change the same characters (海大 / 海大， -> 癌大 / 癌大，) are
judged once, with every proposed value as an option. One occurrence per request: batching several
snippets in one prompt let the majority answer leak into the odd one out (EP333 微影技術).

Qwen often keeps K because it does not know the right word (癌大 is the host's nickname, 嘉澤 a
small-cap stock). ``recheck`` asks those again with short glosses: the entries of
``qwen_hints.json`` (``{"詞": "說明"}``, human-editable) whose term appears in an answer option
or its surroundings, plus the matching ``tickers_and_sectors`` names from that episode's report.
Its answers go to a separate file and override the first round; the human review overrides both.

CLI (needs LM Studio serving the model; check ``nvidia-smi`` first, the GPU is shared)::

    python -m src.qwen_judge validate --sample 300   # hand-corrected spots, reverted: expect V
    python -m src.qwen_judge validate --hints        # same spots with glosses, compared to the above
    python -m src.qwen_judge run --dry-run           # how many occurrences are in scope
    python -m src.qwen_judge run                     # resumable; appends to the queue file
    python -m src.qwen_judge run --hints --pair AIDA=癌大   # new pairs, glosses from the start
    python -m src.qwen_judge run --hints --pairs-file queue/pairs.txt  # curated pair list (K=V per line)
    python -m src.qwen_judge run --hints --lexicon likely   # company sound-alikes (src.lexicon match)
    python -m src.qwen_judge recheck --dry-run       # kept/unsure answers to re-ask; hint coverage
    python -m src.qwen_judge recheck                 # resumable; writes qwen_judgments_hinted.jsonl
    python -m src.qwen_judge run --hints --round 20261204-huidang --pair 回答=回檔 --pair 回答=輝達

A follow-up round (``--round NAME``) asks only its ``--pair`` pairs again, including spots an earlier
round already answered with other options (回答 was asked as 回答/輝達, then as 回答/回檔/輝達). Its
answers go to ``qwen_judgments_round_NAME.jsonl`` and replace earlier answers with the same id; rounds
apply in name order, so start names with the date. The human review still overrides everything.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Sequence

from src.config import CORRECTIONS_DIR, REPORTS_DIR, TRANSCRIPTS_DIR
from src.corrections import episode_key, load_edits
from src.mine_rules import _PAREN_RE, QUEUE_DIR, Corpus, _is_word_char, content, expansions, is_content_edit

DEFAULT_URL = os.environ.get("LMSTUDIO_URL", "http://localhost:1234/v1")
DEFAULT_MODEL = "qwen/qwen3.8-27b"
LEFT_CONTEXT = 90
RIGHT_CONTEXT = 60
EDGE = 4
UNSURE = "unsure"
SYSTEM = (
    "你是逐字稿校對助理。輸入是台灣投資 podcast《股癌》的語音辨識逐字稿片段（／是分段符號），"
    "裡面常有同音或近音錯字。你只判斷【】標記的那個詞，不改寫其他文字。"
)
SCOPE_STATUSES = ("auto", "likely", "redundant")
MAX_HINTS = 6
MAX_TICKER_NAMES = 3
TICKER_PREFIX = "本集重點整理列出的標的："
JUDGMENTS = "qwen_judgments.jsonl"
HINTED = "qwen_judgments_hinted.jsonl"
VALIDATION = "qwen_validation.jsonl"
VALIDATION_HINTED = "qwen_validation_hinted.jsonl"
HINTS = "qwen_hints.json"
REVIEW = "qwen_review.json"
LEXICON = "lexicon.jsonl"
ROUND_PREFIX = "qwen_judgments_round_"


@dataclass
class Unit:
    id: str
    ep: str
    start: float
    pos: int
    before: str
    old: str
    options: list[str]
    after: str
    context: str
    pairs: list[str] = field(default_factory=list)
    expected: str | None = None
    priority: int = 0
    hints: list[str] = field(default_factory=list)


def load_pairs(queue_dir: Path, extra: Sequence[str]) -> dict[tuple[str, str], int]:
    """(K, V) -> priority (times hand-fixed): selected/redundant rules, reviewed ones, and ``extra``."""
    pairs: dict[tuple[str, str], int] = {}
    fixed: dict[tuple[str, str], int] = {}
    for line in (queue_dir / "dict_candidates.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        fixed[(row["from"], row["to"])] = row.get("n_fixed", 0)
        if row["status"] in SCOPE_STATUSES:
            pairs[(row["from"], row["to"])] = row.get("n_fixed", 0)
    review = json.loads((queue_dir / "dict_review.json").read_text(encoding="utf-8"))
    for entry in review.get("rejected", []) + review.get("accepted", []):
        pair = (entry["from"], entry["to"])
        pairs[pair] = fixed.get(pair, 0)
    for item in extra:
        k, _, v = item.partition("=")
        if not k or not v:
            raise SystemExit(f"--pair expects K=V, got {item!r}")
        pairs[(k, v)] = max(fixed.get((k, v), 0), 1)
    return {p: n for p, n in pairs.items() if p[0].strip() and p[0] != p[1]}


def load_pairs_file(path: Path) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], set[str]]]:
    """Read curated ``K=V`` pairs from a text file (blank lines and ``#`` comments ignored).

    An optional tab-separated list of episode keys (``K=V\tEP1,EP2``) limits that pair to those
    episodes, using the same ``within_limits`` mechanism as ``--lexicon``.
    """
    pairs: dict[tuple[str, str], int] = {}
    only: dict[tuple[str, str], set[str]] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        spec, _, ep_list = line.partition("\t")
        k, sep, v = spec.partition("=")
        if not sep or not k.strip() or not v or k == v:
            raise SystemExit(f"{path}:{lineno}: expected K=V, got {raw!r}")
        pair = (k, v)
        pairs[pair] = pairs.get(pair, 1)
        if ep_list.strip():
            eps = {e.strip() for e in ep_list.split(",") if e.strip()}
            only[pair] = only.get(pair, set()) | eps
    return pairs, only


def load_lexicon(
    queue_dir: Path, tiers: Sequence[str], min_support: int
) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], set[str]], dict[str, str]]:
    """Sound-alike pairs from ``src.lexicon`` (handoff step 3): (pairs -> priority, episode limits, glosses).

    ``likely`` pairs are judged everywhere. Other tiers are judged only in the episodes whose report
    names the company (``supported_eps``), and only with at least ``min_support`` of them: 回答 is
    an everyday word, so it is worth asking about only where 輝達 is being discussed."""
    pairs: dict[tuple[str, str], int] = {}
    only: dict[tuple[str, str], set[str]] = {}
    glosses: dict[str, str] = {}
    for line in (queue_dir / LEXICON).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["tier"] not in tiers:
            continue
        pair = (row["from"], row["to"])
        if row["tier"] != "likely":
            if len(row["supported_eps"]) < min_support:
                continue
            only[pair] = set(row["supported_eps"])
        pairs[pair] = len(row["supported_eps"])
        if row.get("about"):
            glosses.setdefault(row["to"], row["about"])
    return pairs, only, glosses


def within_limits(units: list[Unit], only: dict[tuple[str, str], set[str]]) -> list[Unit]:
    """Drop units whose every pair is limited to other episodes."""
    kept = []
    for unit in units:
        limits = [only.get(tuple(p.split("→", 1))) for p in unit.pairs]  # type: ignore[arg-type]
        if any(lim is None or unit.ep in lim for lim in limits):
            kept.append(unit)
    return kept


def core_bounds(k: str, v: str) -> tuple[int, int]:
    """Lengths of the common prefix and suffix of K and V (the changed core lies between)."""
    p = 0
    while p < min(len(k), len(v)) and k[p] == v[p]:
        p += 1
    s = 0
    while s < min(len(k), len(v)) - p and k[-1 - s] == v[-1 - s]:
        s += 1
    return p, s


def _context(left: str, old: str, right: str) -> str:
    return (left[-LEFT_CONTEXT:] + "【" + old + "】" + right[:RIGHT_CONTEXT]).replace("\n", "／")


def occurrence_units(corpus: Corpus, pairs: dict[tuple[str, str], int]) -> list[Unit]:
    """One unit per place in the current corpus, merging pairs whose changed cores overlap there.

    微影 -> 緯穎 and 微影 -> 維影 (core 微) or 海大 / 海大， -> 癌大 / 癌大， all become one question
    about the shortest key that covers every core, with each proposed value as an option.
    """
    # member: (core_start, core_end, key_offset, key, value, new_core, priority)
    members: list[tuple[int, int, int, str, str, str, int]] = []
    for (k, v), prio in pairs.items():
        p, s = core_bounds(k, v)
        for off in corpus.find(k):
            members.append((off + p, off + len(k) - s, off, k, v, v[p : len(v) - s], prio))
    members.sort()
    clusters: list[list[tuple[int, int, int, str, str, str, int]]] = []
    reach = -1
    for m in members:
        if clusters and m[0] <= reach:  # overlapping (or touching an insertion point)
            clusters[-1].append(m)
            reach = max(reach, m[1])
        else:
            clusters.append([m])
            reach = m[1]
    units: list[Unit] = []
    for cluster in clusters:
        lo, hi = min(m[0] for m in cluster), max(m[1] for m in cluster)
        covering = [(m[2], m[3]) for m in cluster if m[2] <= lo and m[2] + len(m[3]) >= hi]
        if covering:
            off, k = min(covering, key=lambda x: (len(x[1]), x[0]))
        else:
            off = min(m[2] for m in cluster)
            k = corpus.text[off : max(m[2] + len(m[3]) for m in cluster)]
        options: list[str] = []
        for cs, ce, _, _, _, new_core, _ in sorted(cluster, key=lambda m: -m[6]):  # most hand-fixed first
            option = k[: cs - off] + new_core + k[ce - off :]
            if option != k and option not in options:
                options.append(option)
        if not options or "\n" in k:
            continue
        seg_begin, seg_end = corpus.segment_bounds(off)
        ep, start = corpus.episode_of(off)
        end = off + len(k)
        units.append(
            Unit(
                id=f"{ep}@{start:.2f}#{off - seg_begin}:{k}",
                ep=ep,
                start=start,
                pos=off - seg_begin,
                before=corpus.text[max(seg_begin, off - EDGE) : off],
                old=k,
                options=options,
                after=corpus.text[end : min(seg_end, end + EDGE)],
                context=_context(corpus.text[max(0, off - LEFT_CONTEXT) : off], k, corpus.text[end : end + RIGHT_CONTEXT]),
                pairs=sorted({f"{m[3]}→{m[4]}" for m in cluster}),
                priority=max(m[6] for m in cluster),
            )
        )
    units.sort(key=lambda u: (-u.priority, u.pairs[0], u.ep, u.start, u.pos))
    return units


def validation_units(
    corpus: Corpus, pairs: dict[tuple[str, str], int], corrections_dir: Path, sample: int, per_pair: int, seed: int
) -> list[Unit]:
    """Hand-corrected spots of in-scope pairs, reverted to K in context; the right answer is V."""
    seg_index = {(ep, round(start, 2)): i for i, (ep, start) in enumerate(corpus.meta)}
    by_pair: dict[tuple[str, str], list[Unit]] = defaultdict(list)
    for path in sorted(corrections_dir.glob("EP*.jsonl")):
        for edit in load_edits(path.stem, corrections_dir):
            if not is_content_edit(edit):
                continue
            idx = seg_index.get((path.stem, round(edit.start, 2)))
            if idx is None:
                continue
            seg_begin = corpus.offsets[idx]
            _, seg_end = corpus.segment_bounds(seg_begin)
            seg_text = corpus.text[seg_begin:seg_end]
            window_new = edit.before + edit.new + edit.after
            locs = [i for i in range(len(seg_text)) if seg_text.startswith(window_new, i)]
            if not locs:
                continue
            loc = min(locs, key=lambda i: abs(i - edit.pos))
            recon = seg_text[:loc] + edit.before + edit.old + edit.after + seg_text[loc + len(window_new) :]
            matches = [(k, v, left) for k, v, left in expansions(edit) if (k, v) in pairs]
            # one question per edit, phrased like the run would phrase it: the shortest in-scope key
            for k, v, left in sorted(matches, key=lambda m: (len(m[0]), m[2]))[:1]:
                k_off = loc + len(edit.before) - left
                assert recon[k_off : k_off + len(k)] == k
                left_text = corpus.text[max(0, seg_begin - LEFT_CONTEXT) : seg_begin] + recon[:k_off]
                right_text = recon[k_off + len(k) :] + corpus.text[seg_end : seg_end + RIGHT_CONTEXT]
                by_pair[(k, v)].append(
                    Unit(
                        id=f"{path.stem}@{edit.start:.2f}#{k_off}:{k}",
                        ep=path.stem,
                        start=edit.start,
                        pos=k_off,
                        before=recon[max(0, k_off - EDGE) : k_off],
                        old=k,
                        options=[v],
                        after=recon[k_off + len(k) : k_off + len(k) + EDGE],
                        context=_context(left_text, k, right_text),
                        pairs=[f"{k}→{v}"],
                        expected=v,
                        priority=pairs[(k, v)],
                    )
                )
    rng = random.Random(seed)
    pool: list[Unit] = []
    for key in sorted(by_pair):
        units = by_pair[key]
        rng.shuffle(units)
        pool.extend(units[:per_pair])
    rng.shuffle(pool)
    return pool[:sample]


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def unit_from_row(row: dict[str, Any]) -> Unit:
    return Unit(**{f.name: row[f.name] for f in fields(Unit) if f.name in row})


def load_hints(path: Path) -> dict[str, str]:
    """``{"詞": "說明"}``; keys starting with ``_`` are comments for the human editor."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if k.strip() and not k.startswith("_") and str(v).strip()}


def load_report_tickers(reports_dir: Path) -> dict[str, list[str]]:
    """Episode key -> ``tickers_and_sectors`` names of its report."""
    out: dict[str, list[str]] = {}
    for path in sorted(reports_dir.glob("EP*_report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        names = [str(t.get("name", "")).strip() for t in report.get("tickers_and_sectors", [])]
        out[episode_key(path.name.removesuffix("_report.json"))] = [n for n in names if n]
    return out


def find_spans(text: str, term: str) -> list[tuple[int, int]]:
    """Case-insensitive places of ``term``; a Latin/digit edge must not be glued to another one."""
    hay, needle = text.lower(), term.lower()
    if not needle:
        return []
    left, right = _is_word_char(needle[0]), _is_word_char(needle[-1])
    spans: list[tuple[int, int]] = []
    i = hay.find(needle)
    while i != -1:
        j = i + len(needle)
        if not (left and i > 0 and _is_word_char(hay[i - 1])) and not (right and j < len(hay) and _is_word_char(hay[j])):
            spans.append((i, j))
        i = hay.find(needle, i + 1)
    return spans


_EDGE_PUNCT_RE = re.compile(r"^[\W_]+|[\W_]+$")


def hints_for(unit: Unit, hints: dict[str, str], tickers: dict[str, list[str]]) -> list[str]:
    """Glosses for the terms in play: every hint term that overlaps an answer option placed in its
    surroundings (海大 between 鴻 and 漲 also pulls in 鴻海), then the names in this episode's
    report that mention one of those terms or an option itself."""
    lines: list[str] = []
    probes: list[str] = []
    for choice in [unit.old, *unit.options]:
        window = unit.before + choice + unit.after
        lo, hi = len(unit.before), len(unit.before) + len(choice)
        for term, gloss in hints.items():
            if term in probes:
                continue
            if any(s < max(hi, lo + 1) and e > lo for s, e in find_spans(window, term)):
                probes.append(term)
                lines.append(f"{term}：{gloss}")
        stripped = _EDGE_PUNCT_RE.sub("", choice)
        if len(content(stripped)) >= 2 and stripped not in probes:
            probes.append(stripped)
    lines = lines[:MAX_HINTS]
    names = [
        name
        for name in tickers.get(unit.ep, [])
        if any(find_spans(_PAREN_RE.sub(" ", name), probe) for probe in probes)
    ]
    if names:
        lines.append(TICKER_PREFIX + "；".join(n[:60] for n in names[:MAX_TICKER_NAMES]))
    return lines


def hinted_units(rows: list[dict[str, Any]], hints: dict[str, str], tickers: dict[str, list[str]]) -> list[Unit]:
    """Units rebuilt from earlier answers (same id and context), with glosses attached."""
    units = []
    for row in rows:
        unit = unit_from_row(row)
        unit.hints = hints_for(unit, hints, tickers)
        units.append(unit)
    return units


def needs_recheck(row: dict[str, Any]) -> bool:
    """Kept or unsure, and not already asked with glosses (``run --hints``)."""
    return row["answer"] in (row["old"], UNSURE) and not row.get("hints")


def prompt(unit: Unit) -> str:
    """The user message; without hints it is exactly the first-round wording."""
    quoted = [f"「{c}」" for c in [unit.old, *unit.options]]
    which = "還是".join(quoted) if len(quoted) == 2 else "、".join(quoted[:-1]) + "還是" + quoted[-1]
    text = f"片段：{unit.context}\n\n"
    if unit.hints:
        text += "參考資料（只是詞義說明，仍要依片段的上下文判斷）：\n" + "".join(f"- {h}\n" for h in unit.hints) + "\n"
    return text + f"【{unit.old}】在這裡指的是{which}？無法判斷就答 unsure。"


def ask(unit: Unit, url: str, model: str, timeout: float = 600.0) -> str:
    choices = [unit.old, *unit.options]
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["answer"],
        "properties": {"answer": {"type": "string", "enum": [*choices, UNSURE]}},
    }
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": 60,
        "reasoning_effort": "none",
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(unit)}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "pick", "strict": True, "schema": schema}},
    }
    request = urllib.request.Request(
        url.rstrip("/") + "/chat/completions", json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    answer = json.loads(payload["choices"][0]["message"]["content"])["answer"]
    if answer not in choices and answer != UNSURE:
        raise ValueError(f"answer outside the enum: {answer!r}")
    return answer


def judge(units: list[Unit], out_path: Path, url: str, model: str, workers: int, limit: int | None = None) -> Counter:
    """Ask about every unit not already in ``out_path`` (at most ``limit`` this time); append one JSON
    line per answer."""
    done = {row["id"] for row in read_rows(out_path) if row.get("answer") != "error"}
    todo = [u for u in units if u.id not in done]
    print(f"{len(units)} in scope, {len(units) - len(todo)} already judged, {len(todo)} to go", flush=True)
    if limit is not None:
        todo = todo[:limit]
    counts: Counter = Counter()
    lock = threading.Lock()
    t0 = time.time()

    def work(unit: Unit) -> tuple[Unit, str]:
        last: Exception | None = None
        for attempt in range(3):
            try:
                return unit, ask(unit, url, model)
            except Exception as exc:  # noqa: BLE001 - network/model hiccup: retry, then record
                last = exc
                time.sleep(5 * (attempt + 1))
        return unit, f"error: {last}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool, out_path.open("a", encoding="utf-8", newline="\n") as out:
        futures = [pool.submit(work, u) for u in todo]
        for n, future in enumerate(as_completed(futures), 1):
            unit, answer = future.result()
            kind = "keep" if answer == unit.old else UNSURE if answer == UNSURE else "error" if answer.startswith("error") else "change"
            counts[kind] += 1
            row = {**asdict(unit), "answer": "error" if kind == "error" else answer, "model": model}
            if kind == "error":
                row["error"] = answer
            with lock:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
            if n % 50 == 0 or n == len(todo):
                rate = (time.time() - t0) / n
                eta = rate * (len(todo) - n) / 60
                print(f"{n}/{len(todo)}  {dict(counts)}  {rate:.1f}s each, ~{eta:.0f} min left", flush=True)
    return counts


def round_paths(queue_dir: Path) -> list[Path]:
    """Follow-up rounds (``run --round``), in the order they apply."""
    return sorted(queue_dir.glob(f"{ROUND_PREFIX}*.jsonl"))


def final_choices(
    judgments_path: Path,
    review_path: Path,
    hinted_path: Path | None = None,
    rounds: Sequence[Path] = (),
) -> dict[str, tuple[dict[str, Any], str]]:
    """id -> (judgment row, final answer). The re-asked answer with hints replaces the first one
    (kept as ``first_answer``), follow-up rounds replace both (and may add new spots), and the human
    review overrides everything."""
    rows = {row["id"]: row for row in read_rows(judgments_path) if row["answer"] != "error"}
    for row in read_rows(hinted_path) if hinted_path else []:
        if row["answer"] == "error":
            continue
        if row["id"] not in rows:
            raise SystemExit(f"re-asked id not in the first round: {row['id']}")
        rows[row["id"]] = {**row, "first_answer": rows[row["id"]]["answer"]}
    for path in rounds:
        for row in read_rows(path):
            if row["answer"] == "error":
                continue
            earlier = rows.get(row["id"])
            rows[row["id"]] = {**row, "first_answer": earlier["answer"]} if earlier else row
    overrides: dict[str, str] = {}
    if review_path.exists():
        overrides = json.loads(review_path.read_text(encoding="utf-8")).get("overrides", {})
    unknown = sorted(set(overrides) - set(rows))
    if unknown:
        raise SystemExit(f"review overrides unknown ids: {unknown[:5]}")
    return {i: (row, overrides.get(i, row["answer"])) for i, row in rows.items()}


def apply_judgments(
    judgments_path: Path,
    review_path: Path,
    transcripts_dir: Path,
    corrections_dir: Path,
    write: bool,
    hinted_path: Path | None = None,
    rounds: Sequence[Path] = (),
) -> int:
    """Turn reviewed "change" answers into overlay edits (source ``qwen:<model>``); rebuild separately.

    A review override may also be text that was not an option (骨骸 -> 股海 where Qwen only had 股癌)."""
    from src.corrections import record_change, save_edits

    by_ep: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    for row, answer in final_choices(judgments_path, review_path, hinted_path, rounds).values():
        if answer not in (row["old"], UNSURE):
            by_ep[row["ep"]].append((row, answer))
    totals: Counter = Counter()
    for ep in sorted(by_ep, key=lambda k: int(k[2:]) if k[2:].isdigit() else 0):
        (path,) = transcripts_dir.glob(f"{ep}_*.json")
        segments = {round(s["start"], 2): s for s in json.loads(path.read_text(encoding="utf-8"))["segments"]}
        edits = load_edits(ep, corrections_dir)
        per_segment: dict[float, list[tuple[dict[str, Any], str]]] = defaultdict(list)
        for row, answer in by_ep[ep]:
            per_segment[round(row["start"], 2)].append((row, answer))
        for start, items in sorted(per_segment.items()):
            segment = segments.get(start)
            if segment is None:
                totals["stale"] += len(items)
                continue
            original = text = segment["text"]
            taken = -1
            # check against the text as judged, then edit right to left so earlier positions stay valid
            for row, answer in sorted(items, key=lambda x: -x[0]["pos"]):
                pos, old = row["pos"], row["old"]
                end = pos + len(old)
                fixed_end = pos + len(answer)
                # already applied: checked first, because Upstar -> Upstart at the end of a segment
                # still matches the old text and would otherwise become Upstartt on every run
                if (
                    original[pos:fixed_end] == answer
                    and original[:pos].endswith(row["before"])
                    and original[fixed_end:].startswith(row["after"])
                ):
                    totals["already"] += 1
                    continue
                if (
                    original[pos:end] != old
                    or not original[:pos].endswith(row["before"])
                    or not original[end:].startswith(row["after"])
                ):
                    totals["stale"] += 1
                    continue
                if taken != -1 and end > taken:
                    totals["overlap"] += 1
                    continue
                text, taken = text[:pos] + answer + text[end:], pos
                totals["applied"] += 1
            if text != segment["text"]:
                note = "; ".join(sorted({p for row, _ in items for p in row["pairs"]}))
                record_change(edits, segment, text, f"qwen:{items[0][0]['model']}", note)
        if write:
            save_edits(ep, edits, corrections_dir)
    print(f"{'wrote' if write else 'would write'}: {dict(totals)} across {len(by_ep)} episodes")
    return 0


def answer_kind(row: dict[str, Any]) -> str:
    if row["answer"] == "error":
        return "error"
    if row.get("expected") is not None and row["answer"] == row["expected"]:
        return "V"
    return "kept K" if row["answer"] == row["old"] else UNSURE if row["answer"] == UNSURE else "other V"


def coverage_report(units: list[Unit]) -> None:
    """How many re-asks got glosses, and which pairs got none (candidates for new hint entries)."""
    bare: Counter = Counter(" / ".join(u.pairs) for u in units if not u.hints)
    terms: Counter = Counter(h.split("：", 1)[0] for u in units for h in u.hints)
    print(f"{len(units)} to re-ask: {len(units) - sum(bare.values())} with glosses, {sum(bare.values())} without (skipped)")
    print("glosses used: " + ", ".join(f"{t}×{n}" for t, n in terms.most_common()))
    if bare:
        print("pairs without any gloss (add entries to qwen_hints.json to include them):")
        for pairs, n in bare.most_common():
            print(f"  {n:4d}  {pairs}")


def compare_validation(first_path: Path, hinted_path: Path) -> None:
    """First-round vs hinted answers on the same hand-corrected spots."""
    first = {r["id"]: r for r in read_rows(first_path)}
    moves: Counter = Counter()
    for row in read_rows(hinted_path):
        if row["id"] in first and row["answer"] != "error":
            moves[(answer_kind(first[row["id"]]), answer_kind(row))] += 1
    asked = sum(moves.values())
    after: Counter = Counter(answer_kind(r) for r in first.values())
    for (was, now), n in moves.items():
        after[was] -= n
        after[now] += n
    print(f"re-asked with glosses: {asked} of {len(first)}")
    for (was, now), n in sorted(moves.items(), key=lambda m: -m[1]):
        print(f"  {was:>7} -> {now:<7} {n}")
    print(f"before: {dict(Counter(answer_kind(r) for r in first.values()))}")
    print(f"after:  {dict(+after)}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "validate", "recheck", "apply"])
    parser.add_argument("--url", default=DEFAULT_URL, help="OpenAI-compatible base URL (env LMSTUDIO_URL)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pair", action="append", default=[], help="extra K=V pair to judge (repeatable)")
    parser.add_argument(
        "--pairs-file", type=Path, default=None, help="run: judge K=V pairs listed in this file (optional \\tEP1,EP2)"
    )
    parser.add_argument(
        "--lexicon", default="", help="run: judge src.lexicon pairs of these tiers (likely / likely,review) instead"
    )
    parser.add_argument("--min-support", type=int, default=2, help="--lexicon: supported episodes a review pair needs")
    parser.add_argument(
        "--round", default="", help="run: a follow-up round: ask only --pair again, into qwen_judgments_round_NAME.jsonl"
    )
    parser.add_argument("--dry-run", action="store_true", help="only count what is in scope")
    parser.add_argument("--limit", type=int, default=None, help="ask at most this many this time (resumable)")
    parser.add_argument(
        "--hints", action="store_true", help="run: ask with glosses from the start; validate: re-ask with glosses"
    )
    parser.add_argument("--sample", type=int, default=300)
    parser.add_argument("--per-pair", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--transcripts-dir", type=Path, default=TRANSCRIPTS_DIR)
    parser.add_argument("--corrections-dir", type=Path, default=CORRECTIONS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--write", action="store_true", help="apply: save overlay edits (default: report only)")
    args = parser.parse_args(argv)
    if args.round and not re.fullmatch(r"[\w.-]+", args.round):
        parser.error("--round: letters, digits, '.', '-' and '_' only")

    queue_dir = args.corrections_dir / "queue" if args.corrections_dir != CORRECTIONS_DIR else QUEUE_DIR
    if args.command == "apply":
        return apply_judgments(
            args.out or queue_dir / JUDGMENTS,
            queue_dir / REVIEW,
            args.transcripts_dir,
            args.corrections_dir,
            args.write,
            queue_dir / HINTED,
            round_paths(queue_dir),
        )
    hinted = args.command == "recheck" or (args.command == "validate" and args.hints)
    if hinted:
        # same ids and contexts as the first round; only the glosses are new
        first_path = queue_dir / (JUDGMENTS if args.command == "recheck" else VALIDATION)
        rows = read_rows(first_path)
        if args.command == "recheck":
            rows = [r for r in rows if r["answer"] != "error" and needs_recheck(r)]
        units = hinted_units(rows, load_hints(queue_dir / HINTS), load_report_tickers(args.reports_dir))
        coverage_report(units)
        units = [u for u in units if u.hints]  # without glosses the question is unchanged
        out = args.out or queue_dir / (HINTED if args.command == "recheck" else VALIDATION_HINTED)
    else:
        pairs = load_pairs(queue_dir, args.pair)
        limits: dict[tuple[str, str], set[str]] = {}
        lexicon_glosses: dict[str, str] = {}
        if args.lexicon or args.round or args.pairs_file:
            # only the explicit pairs (lexicon / pairs-file / --pair): the mined ones are judged already
            pairs = {p: n for p, n in pairs.items() if f"{p[0]}={p[1]}" in args.pair}
        if args.pairs_file:
            file_pairs, file_limits = load_pairs_file(args.pairs_file)
            pairs.update(file_pairs)
            limits.update(file_limits)
        if args.lexicon:
            lex_pairs, lex_limits, lexicon_glosses = load_lexicon(queue_dir, args.lexicon.split(","), args.min_support)
            pairs.update(lex_pairs)
            limits.update(lex_limits)
        corpus = Corpus(args.transcripts_dir)
        if args.command == "run":
            units = within_limits(occurrence_units(corpus, pairs), limits)
            if args.hints:
                glosses, tickers = load_hints(queue_dir / HINTS), load_report_tickers(args.reports_dir)
                glosses = {**lexicon_glosses, **glosses}
                for unit in units:
                    unit.hints = hints_for(unit, glosses, tickers)
            out = args.out or queue_dir / (f"{ROUND_PREFIX}{args.round}.jsonl" if args.round else JUDGMENTS)
        else:
            units = validation_units(corpus, pairs, args.corrections_dir, args.sample, args.per_pair, args.seed)
            out = args.out or queue_dir / VALIDATION
        print(f"{len(pairs)} pairs -> {len(units)} occurrences ({args.command})", flush=True)
    if args.dry_run:
        done = {row["id"] for row in read_rows(out) if row.get("answer") != "error"}
        todo = [u for u in units if u.id not in done]
        print(f"{len(todo)} not judged yet; by first pair: "
              + ", ".join(f"{p}×{n}" for p, n in Counter(u.pairs[0] for u in todo).most_common(12)))
        return 0
    counts = judge(units, out, args.url, args.model, args.workers, args.limit)
    if args.command == "validate" and args.hints:
        compare_validation(queue_dir / VALIDATION, out)
    elif args.command == "validate":
        kinds = Counter(answer_kind(r) for r in read_rows(out))
        print(f"validation over {sum(kinds.values())} hand-corrected spots: {dict(kinds)}")
    return 1 if counts.get("error") else 0


if __name__ == "__main__":
    sys.exit(main())
