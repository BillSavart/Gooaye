"""Tests for src.qwen_correct (constrained JSON edit-list correction, handoff step 5B)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.corrections import apply_edits, load_edits
from src.qwen_correct import (
    Chunk,
    apply_corrections,
    build_chunks,
    build_prompt,
    build_sweep_chunks,
    is_listener_id_note,
    parse_timestamps,
    phonetic_similarity,
    process_chunk,
    strip_cjk_affixes,
    validate_chunk_edits,
)


def _write_episode(tmp_path: Path, ep: str, segments: list[dict], review_terms: list[dict] | None = None, tickers: list[str] | None = None):
    tdir = tmp_path / "transcripts"
    rdir = tmp_path / "reports"
    cdir = tmp_path / "corrections"
    tdir.mkdir(parents=True, exist_ok=True)
    rdir.mkdir(parents=True, exist_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)
    (tdir / f"{ep}_2024-05-01_test.json").write_text(
        json.dumps({"episode": ep, "segments": segments}, ensure_ascii=False),
        encoding="utf-8",
    )
    if review_terms is not None or tickers is not None:
        (rdir / f"{ep}_report.json").write_text(
            json.dumps(
                {
                    "review_terms": review_terms or [],
                    "tickers_and_sectors": [{"name": t} for t in (tickers or [])],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    return tdir, rdir, cdir


def test_parse_timestamps_formats():
    assert parse_timestamps("[02:40]") == [160.0]
    assert parse_timestamps("1:02:05") == [3725.0]
    assert parse_timestamps("[00:00] / [00:58]") == [0.0, 58.0]
    assert parse_timestamps("09:51, 12:34, 25:55") == [591.0, 754.0, 1555.0]
    assert parse_timestamps(692.2) == [692.2]
    assert parse_timestamps(None) == []


def test_listener_id_filter_is_precise():
    assert is_listener_id_note("聽眾 ID（音近 Low Your）", "QA 聽眾暱稱 ID")
    assert is_listener_id_note("Richie Idol（聽眾 ID 拼字待確認）", "為提問男性保養品的聽眾名稱")
    assert is_listener_id_note("Dennis（人名拼寫待確認）", "親友名字")
    # Real ASR errors in Q&A must NOT be excluded just because "聽眾" appears in the note!
    assert not is_listener_id_note("00646 元大S&P500", "聽眾提問的台股發行美股 S&P500 ETF 代號")
    assert not is_listener_id_note("Bullet Journal（子彈筆記）", "聽眾製作 2020 年度回顧筆記之名稱")
    assert not is_listener_id_note("LITE (Lumentum)", "聽眾詢問 LIT CSCO 算是光通股嗎")


def test_strip_cjk_affixes_preserves_alnum_tokens():
    assert strip_cjk_affixes("大暴瀉", "大暴漲") == ("瀉", "漲")
    assert strip_cjk_affixes("一起下班", "一起聊天") == ("下班", "聊天")
    assert strip_cjk_affixes("深淵期國債", "十年期國債") == ("深淵", "十年")
    assert strip_cjk_affixes("55元", "550元") == ("55", "550")
    assert strip_cjk_affixes("LIT", "LITE") == ("LIT", "LITE")
    assert strip_cjk_affixes("HBM41", "HBM4E") == ("HBM41", "HBM4E")
    assert strip_cjk_affixes("跌回200億", "跌回210") == ("200億", "210")
    assert strip_cjk_affixes("四巫", "四巫日") == ("四巫", "四巫日")


def test_phonetic_similarity_separates_asr_errors_from_rewrites():
    # Genuine ASR mishearings (CJK, Latin, numbers, cross-script)
    for a, b in [
        ("微保單", "未爆彈"),
        ("輪輪", "人倫"),
        ("敗", "牌"),
        ("瀉", "射"),
        ("200億", "210"),
        ("55", "550"),
        ("LIT", "LITE"),
        ("HBM41", "HBM4E"),
        ("SENHANS", "Senhance"),
        ("Blood Journal", "Bullet Journal"),
        ("TTN", "提提研"),
        ("康順", "Consum"),
        ("四巫", "四巫日"),
    ]:
        assert phonetic_similarity(a, b) >= 0.50, f"expected similar: {a} -> {b}"

    # Semantic rewrites / unrelated guesses must score low
    for a, b in [
        ("瀉", "漲"),
        ("下班", "聊天"),
        ("買進", "加碼"),
        ("公司", "企業"),
        ("回答", "蘋果"),
        ("Apple", "Google"),
        ("CPU", "Memory"),
    ]:
        assert phonetic_similarity(a, b) < 0.50, f"expected dissimilar: {a} -> {b}"


def test_validate_chunk_edits_accepts_valid_and_rejects_violations():
    chunk = Chunk(
        id="EP101@10.00-20.00",
        ep="EP101",
        date="2024-05-01",
        context_before=[{"start": 5.0, "text": "前文裡的微保單不要動"}],
        editable=[
            {"start": 10.0, "text": "這是一個微保單，他媽的真的大暴瀉啦，LIT 跟 HBM41 都是 55元"},
            {"start": 15.0, "text": "臺積電四巫來襲，跌回200億美元，然後一起下班"},
        ],
        context_after=[{"start": 25.0, "text": "後文不要動"}],
        review_notes=[{"raw_term": "微保單", "suspected_term": "未爆彈", "note": ""}],
    )
    raw = [
        # 1. Valid CJK ASR error
        {"start": 10.0, "from": "微保單", "to": "未爆彈", "confidence": "high", "type": "general", "reason": "同音"},
        # 2. Valid pure-insertion ticker fix
        {"start": 10.0, "from": "LIT", "to": "LITE", "confidence": "high", "type": "ticker", "reason": "Lumentum"},
        # 3. Valid alnum fix
        {"start": 10.0, "from": "HBM41", "to": "HBM4E", "confidence": "high", "type": "term", "reason": "HBM4E"},
        # 4. Valid dropped-zero number fix
        {"start": 10.0, "from": "55元", "to": "550元", "confidence": "medium", "type": "number", "reason": "漏零"},
        # 5. Valid spoken-number fix
        {"start": 15.0, "from": "跌回200億", "to": "跌回210", "confidence": "high", "type": "number", "reason": "兩百一"},
        # 6. Valid CJK suffix insertion
        {"start": 15.0, "from": "四巫", "to": "四巫日", "confidence": "high", "type": "term", "reason": "漏字"},
        # --- REJECTIONS ---
        # R1: editing read-only context segment
        {"start": 5.0, "from": "微保單", "to": "未爆彈", "confidence": "high", "type": "general", "reason": "越界"},
        # R2: profanity removal
        {"start": 10.0, "from": "他媽的真的", "to": "真的", "confidence": "high", "type": "general", "reason": "刪髒話"},
        # R3: particle removal
        {"start": 10.0, "from": "大暴瀉啦", "to": "大暴瀉", "confidence": "high", "type": "general", "reason": "刪語助詞"},
        # R4: phonetically unrelated guess disguised by shared prefix
        {"start": 10.0, "from": "大暴瀉", "to": "大暴漲", "confidence": "medium", "type": "general", "reason": "猜測"},
        # R5: pure 臺/台 variant
        {"start": 15.0, "from": "臺積電", "to": "台積電", "confidence": "high", "type": "company", "reason": "異體字"},
        # R6: filler swap
        {"start": 15.0, "from": "然後", "to": "所以", "confidence": "low", "type": "general", "reason": "改寫"},
        # R7: phonetically unrelated rewrite disguised by shared prefix
        {"start": 15.0, "from": "一起下班", "to": "一起聊天", "confidence": "low", "type": "general", "reason": "猜測"},
        # R8: duplicate overlap on 微保單
        {"start": 10.0, "from": "微保單", "to": "未爆彈", "confidence": "high", "type": "general", "reason": "重複"},
        # R9: ASCII word boundary violation (splitting inside HBM41)
        {"start": 10.0, "from": "HBM", "to": "HBM4", "confidence": "low", "type": "term", "reason": "切英文詞"},
    ]
    accepted, rejected = validate_chunk_edits(chunk, raw)
    assert [(e["old"], e["new"]) for e in accepted] == [
        ("微保單", "未爆彈"),
        ("LIT", "LITE"),
        ("HBM41", "HBM4E"),
        ("55元", "550元"),
        ("跌回200億", "跌回210"),
        ("四巫", "四巫日"),
    ]
    reasons = [r["reject_reason"] for r in rejected]
    assert reasons == [
        "not_editable_segment",
        "protected_profanity",
        "particle_or_filler",
        "not_similar_sound",
        "variant_only",
        "particle_or_filler",
        "not_similar_sound",
        "overlap_in_segment",
        "word_boundary",
    ]


def test_build_chunks_respects_timestamp_window_and_extra_spots(tmp_path: Path):
    segs = [
        {"start": 10.0, "text": "開場聊一下"},
        {"start": 20.0, "text": "這家 SENHANS 手術機器人很特別"},
        {"start": 30.0, "text": "另外談到一些事情"},
        {"start": 500.0, "text": "後面提到回答這個問題"},
        {"start": 510.0, "text": "我們還有一個特別的回答在這邊"},
        {"start": 900.0, "text": "結尾又提了一次 SENHANS 系統"},
    ]
    review_terms = [
        # Rare term at 00:20 -> matches seg 1 AND expands to seg 5!
        {"raw_term": "SENHANS", "suspected_term": "Senhance", "timestamp": "[00:20]", "note": "手術機器人"},
        # Term whose timestamp was at 00:10 (already fixed there!) -> MUST NOT match unrelated 回答 at 500s!
        {"raw_term": "回答", "suspected_term": "輝達", "timestamp": "[00:10]", "note": "疑似輝達"},
        # Listener ID -> excluded by default
        {"raw_term": "開場", "suspected_term": "聽眾 ID（拼字待確認）", "timestamp": "[00:10]", "note": "QA 聽眾暱稱"},
    ]
    tdir, rdir, _ = _write_episode(tmp_path, "EP136", segs, review_terms, tickers=["ASXC (Asensus)"])
    spots = tmp_path / "spots.jsonl"
    spots.write_text(
        json.dumps({"ep": "EP136", "start": 510.0, "raw_term": "回答", "suspected_term": "回頭", "note": "測試補點"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )

    chunks = build_chunks(
        transcripts_dir=tdir,
        reports_dir=rdir,
        glossary_path=tmp_path / "none.json",
        manifest_path=tmp_path / "none2.json",
        spots_file=spots,
    )
    # Expect 3 separate chunks: ~20s (SENHANS), ~510s (extra spot), ~900s (rare SENHANS expansion)
    assert len(chunks) == 3
    editable_starts = [[s["start"] for s in c.editable] for c in chunks]
    assert 20.0 in editable_starts[0]
    assert 510.0 in editable_starts[1]
    assert 900.0 in editable_starts[2]
    prompt_text = build_prompt(chunks[0])
    assert "EP136" in prompt_text
    assert "ASXC (Asensus)" in prompt_text
    assert "SENHANS" in prompt_text


def test_process_chunk_confirm_mode_marks_agreement():
    chunk = Chunk(
        id="EP100@10.00-10.00",
        ep="EP100",
        date="2024-01-01",
        context_before=[],
        editable=[{"start": 10.0, "text": "市場上有個微保單的跟一個輪輪悲劇"}],
        context_after=[],
    )
    pass1 = (
        "檢查到微保單與輪輪悲劇",
        [
            {"start": 10.0, "from": "微保單", "to": "未爆彈", "confidence": "high", "type": "general", "reason": "同音"},
            {"start": 10.0, "from": "輪輪悲劇", "to": "人倫悲劇", "confidence": "medium", "type": "general", "reason": "近音"},
        ],
    )
    # Pass 2 includes trailing context char 「的」 -> still the exact same minimal core change!
    pass2 = (
        "檢查到微保單的",
        [
            {"start": 10.0, "from": "微保單的", "to": "未爆彈的", "confidence": "high", "type": "general", "reason": "同音"},
        ],
    )
    with patch("src.qwen_correct.ask_chunk", side_effect=[pass1, pass2]) as mocked:
        row = process_chunk(chunk, "http://test", "qwen", passes=1, confirm=True)
    assert mocked.call_count == 2
    assert row["check"] == "檢查到微保單與輪輪悲劇"
    by_old = {e["old"]: e for e in row["accepted"]}
    assert by_old["微保單"]["agreed"] is True
    assert by_old["輪輪悲劇"]["agreed"] is False


def test_process_chunk_confirm_skips_pass2_when_no_pass1_edits():
    chunk = Chunk(
        id="EP100@10.00-10.00",
        ep="EP100",
        date="",
        context_before=[],
        editable=[{"start": 10.0, "text": "這段完全沒有錯字"}],
        context_after=[],
    )
    with patch("src.qwen_correct.ask_chunk", return_value=("無錯字", [])) as mocked:
        row = process_chunk(chunk, "http://test", "qwen", passes=1, confirm=True)
    assert mocked.call_count == 1
    assert row["accepted"] == []
    assert "pass2_raw" not in row


def test_apply_corrections_with_overrides_and_idempotency(tmp_path: Path):
    segs = [
        {"start": 10.0, "text": "這是一個微保單，然後 LIT 跟 HBM41 都不錯"},
    ]
    tdir, _, cdir = _write_episode(tmp_path, "EP200", segs)
    out_path = tmp_path / "qwen_correct.jsonl"
    review_path = tmp_path / "qwen_correct_review.json"

    chunk_row = {
        "id": "EP200@10.00-10.00",
        "ep": "EP200",
        "model": "qwen/qwen3.8-27b",
        "accepted": [
            {
                "id": "EP200@10.00#4:微保單",
                "ep": "EP200",
                "start": 10.0,
                "pos": 4,
                "before": "這是一個",
                "old": "微保單",
                "new": "未爆彈",
                "after": "，然後 ",
                "confidence": "high",
                "type": "general",
                "agreed": True,
            },
            {
                "id": "EP200@10.00#11:LIT",
                "ep": "EP200",
                "start": 10.0,
                "pos": 11,
                "before": "，然後 ",
                "old": "LIT",
                "new": "LITE",
                "after": " 跟 H",
                "confidence": "high",
                "type": "ticker",
                "agreed": True,
            },
            {
                "id": "EP200@10.00#17:HBM41",
                "ep": "EP200",
                "start": 10.0,
                "pos": 17,
                "before": "T 跟 ",
                "old": "HBM41",
                "new": "HBM4E",
                "after": " 都不錯",
                "confidence": "medium",
                "type": "term",
                "agreed": False,
            },
        ],
        "rejected": [],
    }
    out_path.write_text(json.dumps(chunk_row, ensure_ascii=False) + "\n", encoding="utf-8")
    # Reject 微保單 (keep original), customize HBM41 (overriding even though agreed=False!)
    review_path.write_text(
        json.dumps(
            {"overrides": {"EP200@10.00#4:微保單": "微保單", "EP200@10.00#17:HBM41": "HBM4"}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    apply_corrections(out_path, review_path, tdir, cdir, write=True, only_agreed=True)
    edits = load_edits("EP200", cdir)
    assert len(edits) == 2
    assert all(e.source == "llm:qwen/qwen3.8-27b" for e in edits)

    # Replay edits onto original segment text and verify exact expected text
    replayed_text, statuses = apply_edits(segs[0]["text"], edits)
    assert statuses == ["applied", "applied"]
    assert replayed_text == "這是一個微保單，然後 LITE 跟 HBM4 都不錯"

    # Update transcript to replayed text and run apply_corrections again -> must NOT double-apply LIT->LITEE!
    (tdir / "EP200_2024-05-01_test.json").write_text(
        json.dumps({"episode": "EP200", "segments": [{"start": 10.0, "text": replayed_text}]}, ensure_ascii=False),
        encoding="utf-8",
    )
    apply_corrections(out_path, review_path, tdir, cdir, write=True, only_agreed=True)
    assert len(load_edits("EP200", cdir)) == 2


def test_build_sweep_chunks_low_conf_and_full(tmp_path: Path):
    segs = [
        {"start": i * 3.0, "end": (i + 1) * 3.0, "text": f"段落文字第{i}句", "min_word_prob": 0.8, "avg_logprob": -0.1}
        for i in range(25)
    ]
    segs[10]["min_word_prob"] = 0.01
    segs[10]["low_confidence_words"] = [{"word": "臺亞電", "prob": 0.01}]
    segs[2]["min_word_prob"] = 0.01
    segs[2]["low_confidence_words"] = [{"word": "個", "prob": 0.01}]  # trivial function word ignored
    tdir, rdir, _ = _write_episode(tmp_path, "EP301", segs, tickers=["台達電"])
    _write_episode(tmp_path, "EP305", segs[:6], tickers=["TSM"])

    low_chunks = build_sweep_chunks(
        "low-conf",
        transcripts_dir=tdir,
        reports_dir=rdir,
        glossary_path=tmp_path / "missing.json",
        manifest_path=tmp_path / "missing_m.json",
        max_word_prob=0.05,
    )
    assert len(low_chunks) == 1
    assert low_chunks[0].ep == "EP301"
    assert low_chunks[0].id.startswith("EP301:lowconf@")
    assert any(s["start"] == 30.0 for s in low_chunks[0].editable)
    assert any("臺亞電" in n["raw_term"] for n in low_chunks[0].review_notes)

    full_chunks = build_sweep_chunks(
        "full",
        transcripts_dir=tdir,
        reports_dir=rdir,
        glossary_path=tmp_path / "missing.json",
        manifest_path=tmp_path / "missing_m.json",
        ep_range=(300, 310),
        newest_first=True,
        window_segs=10,
    )
    assert [c.ep for c in full_chunks] == ["EP305", "EP301", "EP301", "EP301"]
    assert sum(len(c.editable) for c in full_chunks if c.ep == "EP301") == 25

