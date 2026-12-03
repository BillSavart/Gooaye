"""Mine episode-wide dictionary rules (K -> V) from historical hand corrections (handoff step 2).

Stage 4 reviews only fixed the episodes whose reports flagged a term, so the same ASR error is
still present elsewhere. Every historical edit is widened by 0-2 characters of context on each
side to form candidate rules; a rule is proposed for automatic use only when all of these hold:

* it was fixed at least ``--min-fixed`` times, in at least two different episodes;
* in the episodes where it was fixed, at least ``--min-ratio`` of its occurrences were fixed;
* K has at least two non-punctuation CJK characters, or Latin words of three or more letters,
  and no leading/trailing whitespace;
* the corrected span is not part of a common word (wordfreq zipf >= ``--max-zipf``);
* when a single CJK character is corrected, V must be a known term (history, glossary, report
  tickers, or a dictionary word), so context like 是 in 是假 -> 是gay cannot make a rule;
* nowhere in the corpus does a common word straddle the corrected span and the outside of K
  (品牌，/ 是假設 / 可愛大方 would be broken by 牌， / 是假 / 愛大);
* the wrong form is not itself a correct term elsewhere in the history (``Grok`` vs ``Groq``);
* K is always corrected to the same V, and the rule is idempotent on its own output.

Rules that pass everything except the ratio are ``likely``: Stage 4 reviews only fixed the
flagged spots, so a low ratio mostly means "missed". Everything else is ``review`` (Qwen in
step 5, or a human). Human vetoes live in ``data/corrections/queue/dict_review.json``.
Selected rules become ``glossary.json`` ``word_replacements`` (a generated field: edit the
review file and re-run instead of hand-editing it) and take effect on ``rebuild``.

CLI (CPU only)::

    python -m src.mine_rules                    # writes data/corrections/queue/dict_candidates.jsonl
    python -m src.mine_rules --write-glossary   # ... and sets glossary.json word_replacements
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.config import CORRECTIONS_DIR, GLOSSARY_PATH, REPORTS_DIR, TRANSCRIPTS_DIR
from src.corrections import Edit, episode_key, load_edits

QUEUE_DIR = CORRECTIONS_DIR / "queue"
MAX_CONTEXT = 2
SAMPLE_LIMIT = 4
CROSSING_SCAN_LIMIT = 400
CROSSING_WINDOW = 6
_LATIN_RE = re.compile(r"[A-Za-z]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z']*")
_NON_CONTENT_RE = re.compile(r"[\W_]+")
_CJK_RUN_RE = re.compile(r"[㐀-䶿一-鿿]{2,8}")


def _is_word_char(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


class Corpus:
    """All current segment texts joined by newlines, with offsets back to (episode, start)."""

    def __init__(self, transcripts_dir: Path) -> None:
        texts: list[str] = []
        self.meta: list[tuple[str, float]] = []
        self.offsets: list[int] = []
        pos = 0
        for path in sorted(transcripts_dir.glob("EP*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            key = episode_key(payload["slug"])
            for seg in payload["segments"]:
                self.offsets.append(pos)
                self.meta.append((key, float(seg["start"])))
                texts.append(seg["text"])
                pos += len(seg["text"]) + 1
        self.text = "\n".join(texts)

    def find(self, key: str) -> list[int]:
        """Offsets of ``key``; a Latin edge must not be glued to another Latin letter/digit."""
        text, n = self.text, len(key)
        left, right = _is_word_char(key[0]), _is_word_char(key[-1])
        hits: list[int] = []
        i = text.find(key)
        while i != -1:
            j = i + n
            if not (left and i > 0 and _is_word_char(text[i - 1])) and not (
                right and j < len(text) and _is_word_char(text[j])
            ):
                hits.append(i)
            i = text.find(key, i + 1)
        return hits

    def episode_of(self, offset: int) -> tuple[str, float]:
        return self.meta[bisect_right(self.offsets, offset) - 1]

    def segment_bounds(self, offset: int) -> tuple[int, int]:
        idx = bisect_right(self.offsets, offset) - 1
        end = self.offsets[idx + 1] - 1 if idx + 1 < len(self.offsets) else len(self.text)
        return self.offsets[idx], end

    def snippet(self, offset: int, length: int, width: int = 14) -> str:
        left = self.text[max(0, offset - width) : offset]
        right = self.text[offset + length : offset + length + width]
        return (left + "【" + self.text[offset : offset + length] + "】" + right).replace("\n", "／")


@dataclass
class Candidate:
    key: str
    value: str
    core: tuple[str, str]
    span: tuple[int, int]
    support: list[tuple[str, float]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    soft_reasons: list[str] = field(default_factory=list)

    @property
    def auto(self) -> bool:
        return not self.reasons and not self.soft_reasons

    @property
    def tier(self) -> str:
        if not self.stats or self.reasons:
            return "review"
        return "likely" if self.soft_reasons else "auto"


def expansions(edit: Edit, max_context: int = MAX_CONTEXT) -> Iterable[tuple[str, str, int]]:
    """Yield (K, V, left_len) for 0..max_context characters of context on each side."""
    before, after = edit.before, edit.after
    for left in range(max_context + 1):
        if left > len(before):
            break
        lc = before[len(before) - left :]
        if left and left < len(before) and _is_word_char(lc[0]) and _is_word_char(before[-left - 1]):
            continue  # would start inside a Latin word
        for right in range(max_context + 1):
            if right > len(after):
                break
            rc = after[:right]
            if right and right < len(after) and _is_word_char(rc[-1]) and _is_word_char(after[right]):
                continue  # would end inside a Latin word
            key, value = lc + edit.old + rc, lc + edit.new + rc
            if not key.strip() or key == value:
                continue
            if not _LATIN_RE.search(key) and len(key) < 2:
                continue
            yield key, value, left


def content(text: str) -> str:
    return _NON_CONTENT_RE.sub("", text)


def is_content_edit(edit: Edit) -> bool:
    """False for punctuation / whitespace-only changes."""
    return content(edit.old) != content(edit.new)


def _tokens(text: str) -> list[tuple[str, int, int]]:
    from wordfreq.chinese import jieba_tokenize

    out, pos = [], 0
    for token in jieba_tokenize(text):
        out.append((token, pos, pos + len(token)))
        pos += len(token)
    return out


def _zh_zipf(token: str) -> float:
    from wordfreq import zipf_frequency

    return zipf_frequency(token, "zh") if len(token) >= 2 and not _LATIN_RE.search(token) else 0.0


def _overlaps(start: int, end: int, span: tuple[int, int]) -> bool:
    return start < max(span[1], span[0] + 1) and end > span[0]


def common_word_reason(key: str, span: tuple[int, int], max_zipf: float) -> str | None:
    """Why the corrected span of ``key`` belongs to a common word, or None."""
    from wordfreq import zipf_frequency

    for word in _LATIN_WORD_RE.findall(key[span[0] : span[1]]):
        z = zipf_frequency(word, "en")
        if z >= max_zipf:
            return f"common English word {word} (zipf {z:.1f})"
    for token, start, end in _tokens(key):
        if _overlaps(start, end, span) and _zh_zipf(token) >= max_zipf:
            return f"common word {token} (zipf {_zh_zipf(token):.1f})"
    return None


def shape_reason(cand: Candidate) -> str | None:
    """Rules must be anchored on real content, not on punctuation, spaces or tiny tokens."""
    key, old = cand.key, cand.core[0]
    if key != key.strip() or cand.value != cand.value.strip():
        return "starts/ends with whitespace"
    if _LATIN_RE.search(old):
        if any(len(w) < 3 for w in _LATIN_WORD_RE.findall(old)):
            return "Latin token shorter than 3 letters"
    elif len(content(key)) < 2:
        return "fewer than 2 content characters"
    return None


class TermIndex:
    """Vouched-for correct terms with a fast "is X inside any term" lookup."""

    def __init__(self, terms: set[str]) -> None:
        self.terms = terms
        self.blob = "\n" + "\n".join(sorted(terms)) + "\n"

    def containing(self, probe: str) -> list[str]:
        out, i = [], self.blob.find(probe)
        while i != -1:
            start = self.blob.rfind("\n", 0, i) + 1
            end = self.blob.find("\n", i)
            out.append(self.blob[start:end])
            i = self.blob.find(probe, end)
        return out


def wrong_form_reason(cand: Candidate, index: TermIndex) -> str | None:
    """The wrong side is itself a vouched-for term (鴻海, 瑞幸, Grok) or part of one (莫德 in 莫德納)."""
    from src.transcribe import apply_word_replacements

    wrong = cand.core[0].strip()
    if wrong in index.terms:
        return f"{wrong} is itself a known correct term"
    probes = [cand.key] if not _LATIN_RE.search(cand.key) else []
    if len(content(wrong)) >= 2 and not _LATIN_RE.search(wrong):
        probes.append(wrong)
    for probe in probes:
        for term in index.containing(probe):
            if apply_word_replacements(term, {cand.key: cand.value}) != term:
                return f"{probe} is part of the known term {term}"
    return None


def is_dictionary_word(term: str) -> bool:
    tokens = _tokens(term)
    return len(tokens) == 1 and _zh_zipf(term) > 0


_PAREN_RE = re.compile(r"[（(][^（()）]*[)）]")


def _terms_in(text: str) -> set[str]:
    return set(_CJK_RUN_RE.findall(text)) | set(_LATIN_WORD_RE.findall(text))


def load_known_terms(glossary_path: Path, reports_dir: Path, min_reports: int = 2) -> set[str]:
    """Correct terms vouched for outside the edit itself: glossary and report ticker names.

    Ticker names are only trusted outside parentheses (which often quote the ASR form:
    "穩懋（ASR：文貌）") and when at least ``min_reports`` reports use them, since a single
    report occasionally names a company by its misrecognized form ("文貌（疑指穩懋）").
    Report ``review_terms`` are left out for the same reason.
    """
    glossary = json.loads(glossary_path.read_text(encoding="utf-8"))
    sources: list[str] = list(glossary.get("exact_replacements", {}).values())
    sources += list(glossary.get("word_replacements", {}).values()) + list(glossary.get("hotwords", []))
    for era in glossary.get("era_hotwords", []):
        sources += list(era.get("words", []))
    terms: set[str] = set()
    for text in sources:
        terms |= _terms_in(text)

    per_report: Counter = Counter()
    for path in sorted(reports_dir.glob("*_report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        names: set[str] = set()
        for ticker in report.get("tickers_and_sectors", []):
            names |= _terms_in(_PAREN_RE.sub(" ", str(ticker.get("name", ""))))
        per_report.update(names)
    return terms | {t for t, n in per_report.items() if n >= min_reports}


def crossing_examples(corpus: Corpus, cand: Candidate, hits: list[int], max_zipf: float) -> tuple[int, list[str]]:
    """Hits where a common word overlaps the corrected span and extends outside K."""
    if not hits:
        return 0, []
    step = max(1, len(hits) // CROSSING_SCAN_LIMIT)
    count, examples = 0, []
    for h in hits[::step]:
        seg_start, seg_end = corpus.segment_bounds(h)
        w0 = max(seg_start, h - CROSSING_WINDOW)
        window = corpus.text[w0 : min(seg_end, h + len(cand.key) + CROSSING_WINDOW)]
        k0 = h - w0
        k1 = k0 + len(cand.key)
        span = (k0 + cand.span[0], k0 + cand.span[1])
        for token, start, end in _tokens(window):
            if _overlaps(start, end, span) and (start < k0 or end > k1) and _zh_zipf(token) >= max_zipf:
                count += 1
                if len(examples) < 3:
                    examples.append(f"{token}: {corpus.snippet(h, len(cand.key), 8)}")
                break
    return count, examples


def collect_candidates(
    corrections_dir: Path, source_prefix: str
) -> tuple[dict[tuple[str, str], Candidate], list[list[tuple[str, str]]], set[str]]:
    candidates: dict[tuple[str, str], Candidate] = {}
    per_edit: list[list[tuple[str, str]]] = []
    correct_terms: set[str] = set()
    for path in sorted(corrections_dir.glob("EP*.jsonl")):
        key = path.stem
        for edit in load_edits(key, corrections_dir):
            if not edit.source.startswith(source_prefix) or not is_content_edit(edit):
                continue
            term = edit.new.strip()
            if len(term) >= 2 or _LATIN_RE.search(term):
                correct_terms.add(term)
            options: list[tuple[str, str]] = []
            for k, v, left in expansions(edit):
                cand = candidates.get((k, v))
                if cand is None:
                    cand = candidates[(k, v)] = Candidate(
                        k, v, (edit.old, edit.new), (left, left + len(edit.old))
                    )
                cand.support.append((key, edit.start))
                options.append((k, v))
            per_edit.append(options)
    return candidates, per_edit, correct_terms


class Review:
    """Human decisions from ``dict_review.json``.

    ``rejected`` entries veto every context variant of the same core fix, so 微影， does not
    sneak back in after 微影 is rejected. For single-character CJK cores (新 -> 星) only the
    variants containing the rejected K are vetoed, so rejecting 新野 keeps 新宇 -> 星宇.
    ``accepted`` entries re-allow a specific narrower variant (黃榮勳 -> 黃仁勳).
    """

    def __init__(self, path: Path, candidates: dict[tuple[str, str], Candidate]) -> None:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.accepted = {(r["from"], r["to"]) for r in data.get("accepted", [])}
        self.rejected: list[tuple[str, tuple[str, str], str]] = []
        for r in data.get("rejected", []):
            cand = candidates.get((r["from"], r["to"]))
            core = cand.core if cand else (r["from"], r["to"])
            self.rejected.append((r["from"], core, f"{r['from']}→{r['to']}: {r.get('why', '')}"))

    def veto(self, cand: Candidate) -> str | None:
        if (cand.key, cand.value) in self.accepted:
            return None
        for key, core, why in self.rejected:
            if cand.core != core:
                continue
            whole_core = len(content(core[0])) >= 2 or _LATIN_RE.search(core[0] + core[1])
            if whole_core or key in cand.key:
                return f"rejected in review ({why})"
        return None


def evaluate(
    cand: Candidate,
    corpus: Corpus,
    values_by_key: dict[str, Counter],
    term_index: TermIndex,
    min_fixed: int,
    min_ratio: float,
    max_zipf: float,
    review: Review | None = None,
) -> None:
    from src.transcribe import apply_word_replacements

    fixed_eps = {ep for ep, _ in cand.support}
    hits = corpus.find(cand.key)
    in_fixed = [h for h in hits if corpus.episode_of(h)[0] in fixed_eps]
    new = [h for h in hits if corpus.episode_of(h)[0] not in fixed_eps]
    n_fixed = len(cand.support)
    ratio = n_fixed / (n_fixed + len(in_fixed))
    sample_eps: set[str] = set()
    samples = []
    for h in new:
        ep, start = corpus.episode_of(h)
        if ep in sample_eps:
            continue
        sample_eps.add(ep)
        samples.append({"ep": ep, "start": start, "context": corpus.snippet(h, len(cand.key))})
        if len(samples) >= SAMPLE_LIMIT:
            break
    cand.stats = {
        "n_fixed": n_fixed,
        "n_fixed_eps": len(fixed_eps),
        "remaining": len(in_fixed),
        "ratio": round(ratio, 3),
        "n_new": len(new),
        "n_new_eps": len({corpus.episode_of(h)[0] for h in new}),
        "samples": samples,
        "fixed_example": corpus.snippet(*_first_fixed_offset(cand, corpus)),
    }

    reasons = cand.reasons
    veto = review.veto(cand) if review else None
    if veto:
        reasons.append(veto)
    if n_fixed < min_fixed:
        reasons.append(f"fixed only {n_fixed}x")
    if len(fixed_eps) < 2:
        reasons.append("fixed in a single episode")
    reason = shape_reason(cand)
    if reason:
        reasons.append(reason)
    others = [v for v in values_by_key[cand.key] if v != cand.value]
    if others:
        reasons.append("also corrected to " + " / ".join(others))
    reason = wrong_form_reason(cand, term_index)
    if reason:
        reasons.append(reason)
    reason = common_word_reason(cand.key, cand.span, max_zipf)
    if reason:
        reasons.append(reason)
    old, new = cand.core
    if len(content(old)) <= 1 and not _LATIN_RE.search(old + new):
        value = content(cand.value)
        if value not in term_index.terms and not is_dictionary_word(value):
            reasons.append(f"single-character fix and {value} is not a known term")
    if apply_word_replacements(cand.value, {cand.key: cand.value}) != cand.value:
        reasons.append("not idempotent (K occurs inside V)")
    if not reasons:  # expensive; only for otherwise-acceptable rules
        n_cross, examples = crossing_examples(corpus, cand, hits, max_zipf)
        cand.stats["crossing"] = examples
        if n_cross:
            reasons.append(f"breaks a common word at {n_cross} place(s), e.g. {examples[0]}")
    # Stage 4 reviews fixed only the flagged spots, so a low ratio mostly means "missed", not
    # "legitimately used": it demotes an otherwise clean rule to `likely` instead of `review`.
    if ratio < min_ratio:
        cand.soft_reasons.append(f"ratio {ratio:.2f}: {len(in_fixed)} left unfixed in reviewed episodes")


def _first_fixed_offset(cand: Candidate, corpus: Corpus) -> tuple[int, int]:
    hits = corpus.find(cand.value)
    fixed_eps = {ep for ep, _ in cand.support}
    for h in hits:
        if corpus.episode_of(h)[0] in fixed_eps:
            return h, len(cand.value)
    return (hits[0], len(cand.value)) if hits else (0, 0)


def select_rules(
    candidates: dict[tuple[str, str], Candidate], per_edit: list[list[tuple[str, str]]]
) -> tuple[list[Candidate], int]:
    """Per edit, the shortest auto candidate; drop rules made redundant by a shorter one."""
    from src.transcribe import apply_word_replacements

    chosen: dict[tuple[str, str], Candidate] = {}
    covered = 0
    for options in per_edit:
        usable = [candidates[o] for o in options if candidates[o].tier != "review"]
        if not usable:
            continue
        covered += 1
        best = min(usable, key=lambda c: (len(c.key), -len(c.support)))
        chosen[(best.key, best.value)] = best
    rules = sorted(chosen.values(), key=lambda c: (len(c.key), c.key))
    kept: list[Candidate] = []
    for cand in rules:
        shorter = {r.key: r.value for r in kept}
        if shorter and apply_word_replacements(cand.key, shorter) == cand.value:
            continue  # already produced by a shorter rule
        kept.append(cand)
    full = {r.key: r.value for r in kept}
    for cand in kept:
        if apply_word_replacements(cand.key, full) != cand.value:
            cand.reasons.append("interacts with another accepted rule")
    return [c for c in kept if c.tier != "review"], covered


def mine(
    transcripts_dir: Path,
    corrections_dir: Path,
    glossary_path: Path,
    reports_dir: Path,
    review_path: Path,
    out_path: Path,
    min_fixed: int,
    min_ratio: float,
    max_zipf: float,
    source_prefix: str,
    write_glossary: bool = False,
) -> int:
    candidates, per_edit, correct_terms = collect_candidates(corrections_dir, source_prefix)
    values_by_key: dict[str, Counter] = defaultdict(Counter)
    for cand in candidates.values():
        values_by_key[cand.key][cand.value] += len(cand.support)
    corpus = Corpus(transcripts_dir)
    term_index = TermIndex(correct_terms | load_known_terms(glossary_path, reports_dir))
    review = Review(review_path, candidates)

    evaluated = [c for c in candidates.values() if len(c.support) >= min_fixed]
    for i, cand in enumerate(evaluated, 1):
        evaluate(cand, corpus, values_by_key, term_index, min_fixed, min_ratio, max_zipf, review)
        if i % 500 == 0:
            print(f"  evaluated {i}/{len(evaluated)}", file=sys.stderr)
    rules, covered = select_rules(candidates, per_edit)
    accepted = {(r.key, r.value) for r in rules}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for cand in sorted(evaluated, key=lambda c: (-len(c.support), c.key)):
        if (cand.key, cand.value) in accepted:
            status = cand.tier
        else:
            status = "redundant" if cand.tier != "review" else "review"
        records.append(
            {
                "from": cand.key,
                "to": cand.value,
                "core": list(cand.core),
                "status": status,
                **cand.stats,
                "reasons": cand.reasons + cand.soft_reasons,
            }
        )
    out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    tiers = Counter(r.tier for r in rules)
    new_fixes = Counter()
    for r in rules:
        new_fixes[r.tier] += r.stats["n_new"]
    print(
        f"edits={len(per_edit)} candidates={len(candidates)} evaluated={len(evaluated)} "
        f"rules: auto={tiers['auto']} likely={tiers['likely']} edits_covered={covered} "
        f"new_fixes: auto={new_fixes['auto']} likely={new_fixes['likely']} -> {out_path}"
    )
    if write_glossary:
        write_word_replacements(glossary_path, {r.key: r.value for r in rules})
    return 0


def write_word_replacements(glossary_path: Path, rules: dict[str, str]) -> None:
    """Replace ``glossary.json``'s generated ``word_replacements`` with the selected rules."""
    glossary = json.loads(glossary_path.read_text(encoding="utf-8"))
    glossary["word_replacements"] = dict(sorted(rules.items()))
    glossary_path.write_text(json.dumps(glossary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(rules)} word_replacements -> {glossary_path}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--transcripts-dir", type=Path, default=TRANSCRIPTS_DIR)
    parser.add_argument("--corrections-dir", type=Path, default=CORRECTIONS_DIR)
    parser.add_argument("--out", type=Path, default=QUEUE_DIR / "dict_candidates.jsonl")
    parser.add_argument("--review", type=Path, default=QUEUE_DIR / "dict_review.json")
    parser.add_argument("--min-fixed", type=int, default=2)
    parser.add_argument("--min-ratio", type=float, default=0.95)
    parser.add_argument("--max-zipf", type=float, default=3.0)
    parser.add_argument("--source-prefix", default="git:", help="only mine edits whose source starts with this")
    parser.add_argument(
        "--write-glossary",
        action="store_true",
        help="replace glossary.json word_replacements with the selected auto + likely rules",
    )
    args = parser.parse_args(argv)
    return mine(
        args.transcripts_dir,
        args.corrections_dir,
        GLOSSARY_PATH,
        REPORTS_DIR,
        args.review,
        args.out,
        args.min_fixed,
        args.min_ratio,
        args.max_zipf,
        args.source_prefix,
        args.write_glossary,
    )


if __name__ == "__main__":
    raise SystemExit(main())
