"""External company lexicon + sound-alike matching (handoff step 3). Proposes, never edits.

Finds transcript spans that sound like a listed company but are written differently
(文貌 -> 穩懋, CrossTrade -> CrowdStrike) and queues them as W -> T pairs for Qwen to judge
per occurrence (``qwen_judge run --lexicon likely``).

* ``fetch`` downloads the public lists into ``data/lexicon/raw/`` (git-ignored): TWSE listed
  ``t187ap03_L``, TPEx OTC ``mopsfin_t187ap03_O``, Nasdaq Trader ``nasdaqlisted.txt`` and
  ``otherlisted.txt``. The User-Agent is a generic client name: SEC's ``company_tickers.json``
  wants a personal contact address, so the Nasdaq lists (which also keep the casing) are used.
* ``build`` parses them into ``data/lexicon/companies.json``. ``fetch`` and ``build`` use the
  standard library only, so the downloads are parsed in isolated mode::

      .venv/Scripts/python -I -X utf8 src/lexicon.py fetch
      .venv/Scripts/python -I -X utf8 src/lexicon.py build

* ``match`` (``python -m src.lexicon match``) writes ``data/corrections/queue/lexicon.jsonl``:

  - Chinese: windows of 2-4 characters whose toneless pinyin equals a Taiwan-listed short name
    or a known term (glossary, report ticker names), with zh/z, ch/c, sh/s, eng/en and ing/in
    merged (Taiwanese Mandarin).
  - English: 1-3 word Latin phrases spelled like a US-listed company (or a known term) that the
    episode's own report names: by letters and by a rough consonant key, so the mishearing
    does not have to share letters (D.Skeller -> Zscaler).
  - Not candidates: windows that cut into a common word of their segment (為什|麼 -> 威盛,
    你們|公司 -> 孟恭), 臺/台 spelling variants, English phrases that contain the name (Agentic AI)
    or are a ticker themselves (MRVL, ARKW).
  - Evidence is the episode's report: reports were written from these transcripts but name the
    companies correctly. Pairs no report backs are dropped. Tiers:

    - ``likely``: in at least two backed episodes, mostly there, and the wrong form is rare
      (zipf < 3): 臺子期 -> 台指期, 儲值股 -> 處置股, Invidia -> NVIDIA
    - ``review``: the wrong form is a word in its own right (zipf < 4) or was hand-fixed before
      (回答 -> 輝達); Qwen asks only in the backed episodes (``--min-support``)
    - ``common``: everyday words (想說 -> 祥碩); kept for reference only, never queued
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LEXICON_DIR = PROJECT_ROOT / "data" / "lexicon"
RAW_DIR = LEXICON_DIR / "raw"
COMPANIES = LEXICON_DIR / "companies.json"
USER_AGENT = "Gooaye-lexicon-script/1.0"
SOURCES = {
    "twse_t187ap03_L.json": "https://openapi.twse.com.tw/v1/opendata/t187ap03_L",
    "tpex_t187ap03_O.json": "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O",
    "nasdaqlisted.txt": "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
    "otherlisted.txt": "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
}

# ---------------------------------------------------------------------------
# fetch / build (standard library only)
# ---------------------------------------------------------------------------


def fetch(raw_dir: Path = RAW_DIR) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read()
        (raw_dir / name).write_bytes(body)
        print(f"{name}: {len(body):,} bytes")


_CJK_ONLY_RE = re.compile(r"[㐀-䶿一-鿿]+")
_US_SKIP_RE = re.compile(r"warrant|\bunits?\b|\brights?\b|preferred|\bnotes?\b|debenture|%|\bdue \d", re.I)
_US_TAIL_RE = re.compile(
    r"\s+(?:common stock|ordinary shares?|american depositary shares?|class [a-z]\b|subordinate voting|"
    r"shares of beneficial interest|depositary shares?).*$",
    re.I,
)
_US_SUFFIX_RE = re.compile(
    r"(?:,?\s+(?:inc|incorporated|corp|corporation|company|co|holdings?|ltd|limited|plc|n\.?v|s\.?a|ag|se|"
    r"l\.?p|group|technologies|technology|platforms|the)\.?)+$",
    re.I,
)


def us_core_name(security: str) -> str:
    """'CrowdStrike Holdings, Inc. - Class A Common Stock' -> 'CrowdStrike'."""
    name = _US_TAIL_RE.sub("", security.split(" - ")[0].strip()).strip(" ,")
    core = _US_SUFFIX_RE.sub("", name).strip(" ,")
    return core or name


def build(raw_dir: Path = RAW_DIR, out: Path = COMPANIES) -> dict[str, Any]:
    tw: dict[str, dict[str, str]] = {}
    for file, market, code_k, name_k, full_k in (
        ("twse_t187ap03_L.json", "TWSE", "公司代號", "公司簡稱", "公司名稱"),
        ("tpex_t187ap03_O.json", "TPEx", "SecuritiesCompanyCode", "CompanyAbbreviation", "CompanyName"),
    ):
        for row in json.loads((raw_dir / file).read_text(encoding="utf-8")):
            code, name = str(row.get(code_k, "")).strip(), str(row.get(name_k, "")).strip()
            if code and name:
                tw[code] = {"code": code, "name": name, "full": str(row.get(full_k, "")).strip(), "market": market}
    us: dict[str, dict[str, str]] = {}
    etfs: set[str] = set()
    for file, market in (("nasdaqlisted.txt", "NASDAQ"), ("otherlisted.txt", "")):
        lines = (raw_dir / file).read_text(encoding="utf-8").splitlines()
        header = lines[0].split("|")
        for line in lines[1:]:
            row = dict(zip(header, line.split("|")))
            symbol = row.get("Symbol") or row.get("ACT Symbol") or ""
            security = row.get("Security Name", "")
            if not symbol or line.startswith("File Creation Time"):
                continue
            if row.get("ETF") == "Y":
                etfs.add(symbol)
                continue
            if row.get("Test Issue") == "Y" or _US_SKIP_RE.search(security):
                continue
            exchange = market or {"A": "NYSE American", "N": "NYSE", "P": "NYSE Arca", "Z": "Cboe", "V": "IEX"}.get(
                row.get("Exchange", ""), "other"
            )
            us[symbol] = {"code": symbol, "name": us_core_name(security), "full": security.strip(), "market": exchange}
    data = {
        "_doc": "Public company lists for sound-alike matching (src/lexicon.py build); regenerate, do not hand-edit.",
        "built": date.today().isoformat(),
        "sources": SOURCES,
        "tw": sorted(tw.values(), key=lambda r: r["code"]),
        "us": sorted(us.values(), key=lambda r: r["code"]),
        "us_etf_codes": sorted(etfs),
    }
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{out}: tw={len(tw)} us={len(us)}")
    return data


# ---------------------------------------------------------------------------
# match (project modules, pypinyin, wordfreq)
# ---------------------------------------------------------------------------

MIN_LATIN_LEN = 4
MAX_TARGET_ZIPF = 3.5  # a name this common as a plain word (Apple, Taiwan, 統一) only adds noise
CROSSING_ZIPF = 3.5  # a window cutting into a word this common is a coincidence (為什|麼, 你們|公司)
LIKELY_MAX_ZIPF = 3.0
REVIEW_MAX_ZIPF = 4.0  # above this the wrong form is an everyday word (回答, 想說): tier "common"
SAMPLES = 4
TIER_ORDER = {"likely": 0, "review": 1, "common": 2}
_LATIN_PHRASE_RE = re.compile(r"[A-Za-z][A-Za-z0-9.&'\-]*(?: [A-Za-z][A-Za-z0-9.&'\-]*)*")
_LETTERS_RE = re.compile(r"[^a-z]")
_CJK_RUN_RE = re.compile(r"[㐀-䶿一-鿿]{2,}")
_FUNCTION_EDGE = set("與和及的在於之或跟為是有了")
_VARIANTS = str.maketrans("臺", "台")


def loose_syllable(s: str) -> str:
    """Toneless pinyin with the mergers of Taiwanese Mandarin: zh/z, ch/c, sh/s, eng/en, ing/in."""
    if s[:2] in ("zh", "ch", "sh"):
        s = s[0] + s[2:]
    if s.endswith(("eng", "ing")):
        s = s[:-1]
    return s


def pinyin_keys(text: str) -> list[str]:
    from pypinyin import Style, lazy_pinyin

    return [loose_syllable(s) for s in lazy_pinyin(text, style=Style.NORMAL)]


def letters(text: str) -> str:
    return _LETTERS_RE.sub("", text.lower())


def consonant_key(text: str) -> str:
    """Rough sound key: c/k/q/g -> k, z -> s, v -> f, d -> t, b -> p; vowels, h, w, y dropped after the start."""
    s = letters(text).replace("ph", "f").replace("ck", "k").replace("x", "ks")
    s = s.translate(str.maketrans("cqgzvdb", "kkksftp"))
    out = s[:1]
    for ch in s[1:]:
        if ch in "aeiouhwy" or ch == out[-1]:
            continue
        out += ch
    return out


def spelling_score(a: str, b: str) -> float:
    la, lb = letters(a), letters(b)
    if not la or not lb:
        return 0.0
    return 0.5 * SequenceMatcher(None, la, lb).ratio() + 0.5 * SequenceMatcher(None, consonant_key(a), consonant_key(b)).ratio()


def latin_phrases(text: str, max_words: int = 3) -> Iterable[str]:
    """1-3 word Latin phrases (n-grams of each run), e.g. 'Power Auto Network'."""
    for run in _LATIN_PHRASE_RE.findall(text):
        words = run.split(" ")
        for n in range(1, max_words + 1):
            for i in range(len(words) - n + 1):
                yield " ".join(words[i : i + n])


def _en_zipf(phrase: str) -> float:
    from wordfreq import zipf_frequency

    return zipf_frequency(phrase.lower(), "en")


def _zh_zipf(word: str) -> float:
    from wordfreq import zipf_frequency

    return zipf_frequency(word, "zh")


def english_mismatch(wrong: str, term: str) -> bool:
    """Not a mishearing: same letters (case/spacing), or one contains the other (CoWoS-S, Agentic AI)."""
    a, b = letters(wrong), letters(term)
    return not a or not b or a in b or b in a


@dataclass
class Pair:
    wrong: str
    term: str
    kind: str
    hits: list[tuple[str, float, str]] = field(default_factory=list)  # (episode, start, snippet)
    supported: set[str] = field(default_factory=set)

    def row(self, zipf: float, n_fixed: int, about: str, judged: bool) -> dict[str, Any]:
        eps = {ep for ep, _, _ in self.hits}
        sup_hits = [h for h in self.hits if h[0] in self.supported]
        share = len(sup_hits) / len(self.hits) if self.hits else 0.0
        if len(self.supported) >= 2 and zipf < LIKELY_MAX_ZIPF and share >= 0.5:
            tier = "likely"
        elif zipf < REVIEW_MAX_ZIPF or n_fixed >= 2:
            tier = "review"
        else:
            tier = "common"
        samples = (sup_hits or self.hits)[:SAMPLES]
        return {
            "from": self.wrong,
            "to": self.term,
            "kind": self.kind,
            "tier": tier,
            "n": len(self.hits),
            "n_eps": len(eps),
            "n_supported": len(sup_hits),
            "supported_eps": sorted(self.supported, key=lambda e: int(e[2:]) if e[2:].isdigit() else 0),
            "zipf": round(zipf, 2),
            "n_fixed": n_fixed,
            "about": about,
            "judged": judged,
            "samples": [f"{ep}@{start:.2f} {snip}" for ep, start, snip in samples],
        }


_TW_SUFFIX_RE = re.compile(r"(?:[-－]?(?:KY|DR|創)|\*)+$")


def tw_short(name: str) -> str:
    """'貿聯-KY' -> '貿聯', '國巨*' -> '國巨', '太景*-KY' -> '太景' (how people say them)."""
    return _TW_SUFFIX_RE.sub("", name).strip() or name


def chinese_targets(companies: dict[str, Any], known: set[str]) -> dict[tuple[str, ...], set[str]]:
    """Pinyin key -> names: Taiwan-listed short names, plus known terms not edged by a function word (與台股)."""
    names = {tw_short(c["name"]) for c in companies["tw"]}
    names |= {t for t in known if _CJK_ONLY_RE.fullmatch(t) and t[0] not in _FUNCTION_EDGE and t[-1] not in _FUNCTION_EDGE}
    index: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for name in names:
        if _CJK_ONLY_RE.fullmatch(name) and 2 <= len(name) <= 4 and _zh_zipf(name) < MAX_TARGET_ZIPF:
            index[tuple(pinyin_keys(name))].add(name)
    return index


def english_targets(companies: dict[str, Any], known: set[str], report_texts: Iterable[str]) -> dict[str, str]:
    """lower -> casing: US company names (and their leading words) and known Latin terms that reports use."""
    names: set[str] = set()
    for c in companies["us"]:
        words = c["name"].split()
        names |= {" ".join(words[:n]) for n in range(1, len(words) + 1)}
    names |= {t for t in known if re.fullmatch(r"[A-Za-z][A-Za-z0-9.&\-]*", t)}
    wanted = {n.lower() for n in names if len(letters(n)) >= MIN_LATIN_LEN}
    seen: Counter = Counter()
    for text in report_texts:
        for phrase in set(latin_phrases(text)):
            if phrase.lower() in wanted:
                seen[phrase] += 1
    casing: dict[str, str] = {}
    for phrase, _ in seen.most_common():
        key = phrase.lower()
        if key not in casing and _en_zipf(phrase) < MAX_TARGET_ZIPF:
            casing[key] = phrase
    return casing


def term_descriptions(companies: dict[str, Any]) -> dict[str, str]:
    """Name -> one line for Qwen: '台股上市公司 6669 緯穎科技服務股份有限公司'."""
    out: dict[str, str] = {}
    for c in companies["tw"]:
        market = "上市" if c["market"] == "TWSE" else "上櫃"
        out.setdefault(tw_short(c["name"]), f"台股{market}公司 {c['code']} {c['full']}")
    for c in companies["us"]:
        out.setdefault(c["name"].lower(), f"美股公司 {c['code']} {c['full']}")
    return out


class CrossingCheck:
    """Does a window cut into a common word of its segment (為什|麼, 你們|公司, 更新|一下)?"""

    def __init__(self, corpus: Any) -> None:
        self.corpus = corpus
        self.cache: dict[int, list[tuple[int, int]]] = {}

    def __call__(self, offset: int, length: int) -> bool:
        from src.mine_rules import _tokens

        seg_start, seg_end = self.corpus.segment_bounds(offset)
        spans = self.cache.get(seg_start)
        if spans is None:
            text = self.corpus.text[seg_start:seg_end]
            spans = [(s, e) for tok, s, e in _tokens(text) if e - s >= 2 and _zh_zipf(tok) >= CROSSING_ZIPF]
            self.cache[seg_start] = spans
        lo, hi = offset - seg_start, offset - seg_start + length
        return any(s < lo < e or s < hi < e for s, e in spans)


def match(
    transcripts_dir: Path,
    reports_dir: Path,
    glossary_path: Path,
    out: Path,
    judged: set[tuple[str, str]],
    history: dict[tuple[str, str], int],
    min_score: float = 0.72,
    companies_path: Path = COMPANIES,
) -> list[dict[str, Any]]:
    from src.corrections import episode_key
    from src.mine_rules import Corpus, load_known_terms

    companies = json.loads(companies_path.read_text(encoding="utf-8"))
    known = load_known_terms(glossary_path, reports_dir)
    reports = {
        episode_key(p.name.removesuffix("_report.json")): p.read_text(encoding="utf-8")
        for p in reports_dir.glob("EP*_report.json")
    }
    zh_index = chinese_targets(companies, known)
    zh_terms = {t for ts in zh_index.values() for t in ts}
    en_casing = english_targets(companies, known, reports.values())
    us_codes = {c["code"] for c in companies["us"]} | set(companies.get("us_etf_codes", []))
    company_words = {c["name"].lower() for c in companies["us"]} | set(en_casing)
    report_en = {ep: {p.lower() for p in latin_phrases(text)} & set(en_casing) for ep, text in reports.items()}
    about = term_descriptions(companies)

    corpus = Corpus(transcripts_dir)
    crosses = CrossingCheck(corpus)
    pairs: dict[tuple[str, str], Pair] = {}

    def add(wrong: str, term: str, kind: str, offset: int) -> None:
        ep, start = corpus.episode_of(offset)
        pair = pairs.setdefault((wrong, term), Pair(wrong, term, kind))
        pair.hits.append((ep, start, corpus.snippet(offset, len(wrong))))
        if (kind == "zh" and term in reports.get(ep, "")) or (kind == "en" and term.lower() in report_en.get(ep, ())):
            pair.supported.add(ep)

    # Chinese: pinyin windows over every CJK run
    for m in _CJK_RUN_RE.finditer(corpus.text):
        run, keys = m.group(), pinyin_keys(m.group())
        for n in (2, 3, 4):
            for i in range(len(run) - n + 1):
                for term in zh_index.get(tuple(keys[i : i + n]), ()):
                    wrong = run[i : i + n]
                    if wrong.translate(_VARIANTS) == term.translate(_VARIANTS) or wrong in zh_terms:
                        continue
                    if not crosses(m.start() + i, n):
                        add(wrong, term, "zh", m.start() + i)

    # English: phrases of an episode vs the names its report uses, then every occurrence corpus-wide
    by_ep: dict[str, Counter] = defaultdict(Counter)
    for m in _LATIN_PHRASE_RE.finditer(corpus.text):
        ep, _ = corpus.episode_of(m.start())
        by_ep[ep].update(latin_phrases(m.group()))
    en_found: dict[str, str] = {}
    for ep, phrases in by_ep.items():
        terms = report_en.get(ep, set())
        for phrase in phrases:
            if phrase in en_found or phrase.lower() in company_words or phrase in us_codes:
                continue
            if len(letters(phrase)) < MIN_LATIN_LEN:
                continue
            for t in terms:
                term = en_casing[t]
                if english_mismatch(phrase, term) or abs(len(letters(phrase)) - len(letters(term))) > max(3, len(t) // 3):
                    continue
                if spelling_score(phrase, term) >= min_score:
                    en_found[phrase] = term
                    break
    for phrase, term in en_found.items():
        for offset in corpus.find(phrase):
            add(phrase, term, "en", offset)

    rows = []
    for (wrong, term), pair in pairs.items():
        if not pair.supported:
            continue
        zipf = _zh_zipf(wrong) if pair.kind == "zh" else _en_zipf(wrong)
        desc = about.get(term if pair.kind == "zh" else term.lower(), "")
        row = pair.row(zipf, history.get((wrong, term), 0), desc, (wrong, term) in judged)
        if row["tier"] != "common" or len(row["supported_eps"]) >= 2:
            rows.append(row)
    rows.sort(key=lambda r: (TIER_ORDER[r["tier"]], -len(r["supported_eps"]), -r["n_supported"], r["from"]))
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tiers = Counter(r["tier"] for r in rows)
    units = Counter()
    for r in rows:
        units[r["tier"]] += r["n"]
    print(f"{out}: {len(rows)} pairs {dict(tiers)}, occurrences {dict(units)}; zh targets={len(zh_terms)} en targets={len(en_casing)}")
    return rows


def history_counts(queue_dir: Path) -> dict[tuple[str, str], int]:
    """(K, V) -> times hand-fixed, from ``src.mine_rules`` candidates."""
    path = queue_dir / "dict_candidates.jsonl"
    out: dict[tuple[str, str], int] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            out[(row["from"], row["to"])] = max(out.get((row["from"], row["to"]), 0), row.get("n_fixed", 0))
    return out


def judged_pairs(queue_dir: Path) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    path = queue_dir / "qwen_judgments.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            for p in json.loads(line).get("pairs", []):
                k, _, v = p.partition("→")
                out.add((k, v))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["fetch", "build", "match"])
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch()
    elif args.command == "build":
        build()
    else:
        from src.config import CORRECTIONS_DIR, GLOSSARY_PATH, REPORTS_DIR, TRANSCRIPTS_DIR

        queue = CORRECTIONS_DIR / "queue"
        match(TRANSCRIPTS_DIR, REPORTS_DIR, GLOSSARY_PATH, queue / "lexicon.jsonl", judged_pairs(queue), history_counts(queue))
    return 0


if __name__ == "__main__":
    sys.exit(main())
