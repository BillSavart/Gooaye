"""Tests for the company lexicon and sound-alike matching (src/lexicon.py); no network."""

from __future__ import annotations

import json
from pathlib import Path

from src.lexicon import (
    build,
    consonant_key,
    english_mismatch,
    loose_syllable,
    tw_short,
    match,
    pinyin_keys,
    spelling_score,
    us_core_name,
)
from src.qwen_judge import Unit, load_lexicon, within_limits


def test_us_core_name_drops_corporate_suffixes() -> None:
    assert us_core_name("CrowdStrike Holdings, Inc. - Class A Common Stock") == "CrowdStrike"
    assert us_core_name("Palantir Technologies Inc. - Class A Common Stock") == "Palantir"
    assert us_core_name("Agilent Technologies, Inc. Common Stock") == "Agilent"
    assert us_core_name("Palo Alto Networks, Inc. - Common Stock") == "Palo Alto Networks"
    assert us_core_name("Taiwan Semiconductor Manufacturing Company Ltd.") == "Taiwan Semiconductor Manufacturing"


def test_tw_short_names_drop_board_suffixes() -> None:
    assert [tw_short(n) for n in ("貿聯-KY", "國巨*", "太景*-KY", "鴻華先進-創", "台積電")] == ["貿聯", "國巨", "太景", "鴻華先進", "台積電"]


def test_build_parses_the_four_lists(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "twse_t187ap03_L.json").write_text(
        json.dumps([{"公司代號": "6669", "公司簡稱": "緯穎", "公司名稱": "緯穎科技服務股份有限公司"}], ensure_ascii=False),
        encoding="utf-8",
    )
    (raw / "tpex_t187ap03_O.json").write_text(
        json.dumps([{"SecuritiesCompanyCode": "3105", "CompanyAbbreviation": "穩懋", "CompanyName": "穩懋半導體"}]),
        encoding="utf-8",
    )
    (raw / "nasdaqlisted.txt").write_text(
        "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares\n"
        "CRWD|CrowdStrike Holdings, Inc. - Class A Common Stock|Q|N|N|100|N|N\n"
        "ARKW|ARK Next Generation Internet ETF|G|N|N|100|Y|N\n"
        "ABCDW|Abcd Corp. - Warrant|G|N|N|100|N|N\n"
        "File Creation Time: 1204202600:00|||||||\n",
        encoding="utf-8",
    )
    (raw / "otherlisted.txt").write_text(
        "ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol\n"
        "PLTR|Palantir Technologies Inc. Class A Common Stock|N|PLTR|N|100|N|PLTR\n",
        encoding="utf-8",
    )
    data = build(raw, tmp_path / "companies.json")
    assert [(c["code"], c["name"], c["market"]) for c in data["tw"]] == [("3105", "穩懋", "TPEx"), ("6669", "緯穎", "TWSE")]
    assert [(c["code"], c["name"]) for c in data["us"]] == [("CRWD", "CrowdStrike"), ("PLTR", "Palantir")]
    assert data["us_etf_codes"] == ["ARKW"]


def test_pinyin_merges_taiwanese_mandarin_pairs() -> None:
    assert [loose_syllable(s) for s in ("zhi", "chang", "shi", "ying", "feng", "ming")] == ["zi", "cang", "si", "yin", "fen", "min"]
    assert pinyin_keys("文茂") == pinyin_keys("穩懋")  # toneless: wen mao
    assert pinyin_keys("微影") == pinyin_keys("緯穎")  # same sound: only context can tell them apart

    assert pinyin_keys("臺子期") == pinyin_keys("台指期")
    assert pinyin_keys("色屏") == pinyin_keys("射頻")


def test_english_sound_alikes() -> None:
    assert consonant_key("Zscaler") == consonant_key("Sskaler")
    assert spelling_score("Pentier", "Palantir") < spelling_score("Plantier", "Palantir")
    assert spelling_score("Plantier", "Palantir") >= 0.72
    assert spelling_score("PowerAuto Network", "Palo Alto Networks") >= 0.72
    assert spelling_score("Micron", "Microsoft") < 0.72
    assert english_mismatch("Agentic AI", "Agentic") and english_mismatch("CoWoS-S", "CoWoS")
    assert not english_mismatch("Cowas", "CoWoS")


def _episode(path: Path, ep: int, texts: list[str]) -> None:
    segments = [
        {"start": float(i * 3), "end": float(i * 3 + 3), "timestamp": "00:00", "text": t, "raw_text": t}
        for i, t in enumerate(texts)
    ]
    payload = {"slug": f"EP{ep}_2026-01-01_測試", "segments": segments}
    path.joinpath(f"EP{ep}_2026-01-01_測試.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_match_needs_report_backing_and_skips_word_crossings(tmp_path: Path) -> None:
    transcripts, reports = tmp_path / "t", tmp_path / "r"
    transcripts.mkdir()
    reports.mkdir()
    companies = tmp_path / "companies.json"
    companies.write_text(
        json.dumps(
            {
                "tw": [{"code": "3105", "name": "穩懋", "full": "穩懋半導體", "market": "TPEx"}],
                "us": [{"code": "PLTR", "name": "Palantir", "full": "Palantir Technologies Inc.", "market": "NYSE"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    glossary = tmp_path / "glossary.json"
    glossary.write_text("{}", encoding="utf-8")
    for ep in (1, 2, 3):
        _episode(transcripts, ep, ["我買了穩茂跟Plantier", "還有穩茂"])
        backing = "穩懋 Palantir" if ep < 3 else "沒有"
        (reports / f"EP{ep}_2026-01-01_測試_report.json").write_text(
            json.dumps({"tickers_and_sectors": [{"name": backing}]}, ensure_ascii=False), encoding="utf-8"
        )
    out = tmp_path / "lexicon.jsonl"
    rows = match(transcripts, reports, glossary, out, set(), {}, companies_path=companies)
    by = {(r["from"], r["to"]): r for r in rows}
    zh = by[("穩茂", "穩懋")]
    assert (zh["tier"], zh["n"], zh["supported_eps"], zh["about"]) == ("likely", 6, ["EP1", "EP2"], "台股上櫃公司 3105 穩懋半導體")
    assert by[("Plantier", "Palantir")]["n"] == 3
    assert [json.loads(line)["from"] for line in out.read_text(encoding="utf-8").splitlines()][:1] == ["穩茂"]


def test_lexicon_pairs_limit_review_tier_to_backed_episodes(tmp_path: Path) -> None:
    rows = [
        {"from": "臺子期", "to": "台指期", "tier": "likely", "supported_eps": ["EP1", "EP2"], "about": ""},
        {"from": "回答", "to": "輝達", "tier": "review", "supported_eps": ["EP1", "EP2"], "about": "美股公司 NVDA"},
        {"from": "信心", "to": "欣興", "tier": "review", "supported_eps": ["EP1"], "about": ""},
        {"from": "想說", "to": "祥碩", "tier": "common", "supported_eps": ["EP1", "EP2"], "about": ""},
    ]
    (tmp_path / "lexicon.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    pairs, only, glosses = load_lexicon(tmp_path, ["likely", "review"], 2)
    assert set(pairs) == {("臺子期", "台指期"), ("回答", "輝達")}
    assert only == {("回答", "輝達"): {"EP1", "EP2"}} and glosses == {"輝達": "美股公司 NVDA"}

    def unit(ep: str, old: str, new: str) -> Unit:
        return Unit(f"{ep}@0.00#0:{old}", ep, 0.0, 0, "", old, [new], "", f"【{old}】", pairs=[f"{old}→{new}"])

    units = [unit("EP1", "回答", "輝達"), unit("EP9", "回答", "輝達"), unit("EP9", "臺子期", "台指期")]
    assert [u.id for u in within_limits(units, only)] == ["EP1@0.00#0:回答", "EP9@0.00#0:臺子期"]
