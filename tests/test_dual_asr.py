"""Tests for src.dual_asr (Dual-ASR Breeze-ASR-25 cross-check & arbitration)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from src.corrections import apply_edits, load_edits
from src.dual_asr import (
    apply_dual_asr,
    arbitrate_chunk,
    build_arbitration_prompt,
    build_episode_diff_chunks,
    compute_span_disagreements,
    is_backed_by_breeze,
    report_dual_asr,
    resolve_breeze_model_path,
    run_arbitrate,
    validate_dual_asr_edits,
)


def test_resolve_breeze_model_path_explicit_and_cache(tmp_path: Path, monkeypatch):
    explicit = tmp_path / "custom_ct2"
    explicit.mkdir()
    assert resolve_breeze_model_path(explicit) == str(explicit)

    hf_home = tmp_path / "hf_cache"
    snap = hf_home / "hub" / "models--shdennlin--breeze-asr-25-ct2" / "snapshots" / "abc123" / "float16"
    snap.mkdir(parents=True)
    (snap / "model.bin").write_bytes(b"fake")
    monkeypatch.setenv("HF_HOME", str(hf_home))
    assert resolve_breeze_model_path() == str(snap)


def test_compute_span_disagreements_filters_trivial_and_padding():
    # Identical up to punctuation and trivial variant chars
    assert compute_span_disagreements("臺積電她說得很好，喔！", "台積電他說的很好哦") == []

    # Boundary padding from pad=1.5s should NOT create false replace disagreements
    a = "我們今天來聊聊台積電法說會的重點"
    b = "前面多出來的十幾個字我們今天來聊聊台積電法說會的重點後面也有很多多餘的字"
    assert compute_span_disagreements(a, b) == []

    # Boundary padding + minor edge mismatch should NOT explode due to 15 chars of padding
    a_edge = "對我們今天來聊聊台積電法說會的重點啊"
    b_edge = "前面多出來的十幾個字喔我們今天來聊聊台積電法說會的重點啦後面也有很多多餘的字"
    assert compute_span_disagreements(a_edge, b_edge) == []

    # Real non-homophone acoustic divergence IS detected
    divs = compute_span_disagreements("我覺得這家面板公司不錯", "我覺得這家聯發科公司不錯")
    assert any(d["kind"] == "acoustic_diff" and "面板" in d["a"] and "聯發科" in d["b"] for d in divs)

    # Interior dropped phrase (>= 6 chars between matching anchors) IS detected
    divs_drop = compute_span_disagreements(
        "我們今天主要看台積電法說會",
        "我們今天主要看台積電最新一季非常重要的法說會",
    )
    assert any(d["kind"] == "possible_drop" for d in divs_drop)


def test_build_episode_diff_chunks_gap_recovery_and_divergence():
    t_payload = {
        "published": "2026-05-01",
        "segments": [
            {"start": 0.0, "end": 4.0, "text": "大家好歡迎收聽股癌"},
            {"start": 4.0, "end": 8.0, "text": "今天我們來看一下美股財報"},
            # 12-second dropped speech gap in Model A!
            {"start": 20.0, "end": 25.0, "text": "那接下來聊一下台積電法說會"},
            {"start": 25.0, "end": 30.0, "text": "我覺得這家面板廠表現非常亮眼"},
            {"start": 30.0, "end": 34.0, "text": "最後祝大家投資順利"},
        ],
    }
    b_payload = {
        "segments": [
            {"start": 0.0, "end": 4.0, "text": "大家好歡迎收聽股癌"},
            {"start": 4.0, "end": 8.0, "text": "今天我們來看一下美股財報"},
            {"start": 9.0, "end": 18.0, "text": "其實台達電旗下有一家叫Ancora Semi的子公司專門做第三代半導體"},
            {"start": 20.0, "end": 25.0, "text": "那接下來聊一下台積電法說會"},
            {"start": 25.0, "end": 30.0, "text": "我覺得這家聯發科表現非常亮眼"},
            {"start": 30.0, "end": 34.0, "text": "最後祝大家投資順利"},
        ],
    }

    chunks = build_episode_diff_chunks("EP999", t_payload, b_payload, tickers=["TSM", "2330"])
    assert len(chunks) >= 1
    all_triggers = [t["kind"] for c in chunks for t in c.triggers]
    assert "gap_recovery" in all_triggers
    assert "acoustic_diff" in all_triggers
    assert chunks[0].tickers == ["TSM", "2330"]
    assert any("Ancora Semi" in s["text"] for c in chunks for s in c.breeze_segments)


def test_is_backed_by_breeze():
    breeze = "台達電旗下有一家叫做 Ancora Semi 的第三代半導體公司"
    assert is_backed_by_breeze("Ancora Semi", breeze)
    assert is_backed_by_breeze("第三代半導體公司", breeze)
    assert not is_backed_by_breeze("完全無關的文字", breeze)


def test_validate_dual_asr_edits_breeze_backed_vs_unbacked():
    chunk = {
        "id": "EP999:dual:0000:10.00",
        "ep": "EP999",
        "date": "2026-05-01",
        "editable_segments": [
            {"start": 10.0, "end": 14.0, "text": "請不吝點讚訂閱轉發打賞支持明鏡與點點欄目"},
            {"start": 14.0, "end": 18.0, "text": "他媽的這個扣瓦斯產能真的很缺"},
            {"start": 18.0, "end": 22.0, "text": "今天我們要聊一下微軟的新晶片"},
        ],
        "breeze_segments": [
            {"start": 10.0, "end": 14.0, "text": "這個是青埔二寶爸留言問說今年市場怎麼看"},
            {"start": 14.0, "end": 18.0, "text": "他媽的這個CoWoS產能真的很缺"},
            {"start": 18.0, "end": 22.0, "text": "今天我們要聊一下微軟的新晶片"},
        ],
    }

    raw_edits = [
        # 1. Breeze-backed non-homophone hallucination replacement -> ACCEPTED
        {
            "start": 10.0,
            "from": "請不吝點讚訂閱轉發打賞支持明鏡與點點欄目",
            "to": "這個是青埔二寶爸留言問說今年市場怎麼看",
            "confidence": "high",
            "type": "hallucination",
            "reason": "Breeze recovers real QA",
        },
        # 2. Protected profanity removal -> REJECTED
        {
            "start": 14.0,
            "from": "他媽的這個",
            "to": "這個",
            "confidence": "high",
            "type": "general",
            "reason": "clean",
        },
        # 3. Breeze-backed domain term fix -> ACCEPTED
        {
            "start": 14.0,
            "from": "扣瓦斯",
            "to": "CoWoS",
            "confidence": "high",
            "type": "term",
            "reason": "CoWoS",
        },
        # 4. Unbacked non-homophone hallucinated rewrite -> REJECTED
        {
            "start": 18.0,
            "from": "微軟",
            "to": "亞馬遜",
            "confidence": "high",
            "type": "company",
            "reason": "guessed",
        },
    ]

    acc, rej = validate_dual_asr_edits(raw_edits, chunk)
    assert len(acc) == 2
    assert acc[0]["breeze_backed"] is True
    assert acc[0]["to"] == "這個是青埔二寶爸留言問說今年市場怎麼看"
    assert acc[1]["to"] == "CoWoS"
    rej_reasons = {r["from"]: r["reject_reason"] for r in rej}
    assert rej_reasons["他媽的這個"] == "protected_profanity"
    assert rej_reasons["微軟"] == "not_backed_or_similar"


def test_validate_dual_asr_full_segment_delete_allowed():
    chunk = {
        "editable_segments": [
            {"start": 5.0, "end": 8.0, "text": "謝謝大家觀看我們下次見"},
        ],
        "breeze_segments": [],
    }
    acc, rej = validate_dual_asr_edits(
        [{"start": 5.0, "from": "謝謝大家觀看我們下次見", "to": "", "confidence": "high", "type": "hallucination", "reason": "outro"}],
        chunk,
    )
    assert len(acc) == 1
    assert not rej


def test_arbitrate_chunk_confirm_consensus():
    chunk = {
        "id": "EP999:dual:0000:10.00",
        "ep": "EP999",
        "date": "2026-05-01",
        "editable_segments": [{"start": 10.0, "end": 14.0, "text": "這是扣瓦斯產能"}],
        "ctx_before": [],
        "ctx_after": [],
        "breeze_segments": [{"start": 10.0, "end": 14.0, "text": "這是CoWoS產能"}],
        "tickers": ["TSM"],
    }
    prompt = build_arbitration_prompt(chunk, {"CoWoS": "台積電先進封裝"})
    assert "Breeze-ASR-25" in prompt
    assert "CoWoS" in prompt

    edit = {"start": 10.0, "from": "扣瓦斯", "to": "CoWoS", "confidence": "high", "type": "term", "reason": "tsmc"}
    with patch("src.dual_asr._call_lmstudio_arbitrate", side_effect=[("check1", [edit]), ("check2", [edit])]):
        res = arbitrate_chunk(chunk, {}, confirm=True)
    assert res["error"] is None
    assert len(res["edits"]) == 1
    assert res["edits"][0]["agreed"] is True


def test_apply_dual_asr_writes_overlay_and_respects_overrides(tmp_path: Path):
    tdir = tmp_path / "transcripts"
    cdir = tmp_path / "corrections"
    tdir.mkdir()
    cdir.mkdir()
    (tdir / "EP999_2026-05-01_test.json").write_text(
        json.dumps(
            {
                "episode": "EP999",
                "segments": [
                    {"start": 10.0, "end": 14.0, "text": "這個是扣瓦斯還有明鏡欄目"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    arb_file = tmp_path / "dual_asr_arbitrated.jsonl"
    arb_file.write_text(
        json.dumps(
            {
                "id": "EP999:dual:0000:10.00",
                "ep": "EP999",
                "model": "qwen3.5",
                "edits": [
                    {"start": 10.0, "from": "扣瓦斯", "to": "CoWoS", "agreed": True, "reason": "ok"},
                    {"start": 10.0, "from": "明鏡欄目", "to": "怪東西", "agreed": True, "reason": "override_me"},
                ],
                "error": None,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    review_file = tmp_path / "dual_asr_review.json"
    review_file.write_text(
        json.dumps({"EP999:dual:0000:10.00#1": "reject"}, ensure_ascii=False),
        encoding="utf-8",
    )

    stats_dry = apply_dual_asr(
        arbitrated_path=arb_file,
        review_path=review_file,
        transcripts_dir=tdir,
        corrections_dir=cdir,
        write=False,
        agreed_only=True,
    )
    assert stats_dry["applied"] == 1
    assert load_edits("EP999", cdir) == []

    stats_write = apply_dual_asr(
        arbitrated_path=arb_file,
        review_path=review_file,
        transcripts_dir=tdir,
        corrections_dir=cdir,
        write=True,
        agreed_only=True,
    )
    assert stats_write["applied"] == 1
    assert stats_write["episodes_written"] == 1
    saved = load_edits("EP999", cdir)
    assert len(saved) == 1
    new_text, statuses = apply_edits("這個是扣瓦斯還有明鏡欄目", saved)
    assert new_text == "這個是CoWoS還有明鏡欄目"
    assert statuses == ["applied"]


def test_run_arbitrate_and_report(tmp_path: Path):
    diffs_path = tmp_path / "diffs.jsonl"
    out_path = tmp_path / "arb.jsonl"
    chunk = {
        "id": "EP999:dual:0000:10.00",
        "ep": "EP999",
        "date": "2026-05-01",
        "editable_segments": [{"start": 10.0, "end": 14.0, "text": "這是扣瓦斯產能"}],
        "ctx_before": [],
        "ctx_after": [],
        "breeze_segments": [{"start": 10.0, "end": 14.0, "text": "這是CoWoS產能"}],
        "tickers": ["TSM"],
    }
    diffs_path.write_text(json.dumps(chunk, ensure_ascii=False) + "\n", encoding="utf-8")

    edit = {"start": 10.0, "from": "扣瓦斯", "to": "CoWoS", "confidence": "high", "type": "term", "reason": "tsmc"}
    with patch("src.dual_asr._call_lmstudio_arbitrate", side_effect=[("ok1", [edit]), ("ok2", [edit])]):
        run_arbitrate(diffs_path=diffs_path, out_path=out_path, confirm=True, workers=1)

    rep = report_dual_asr(out_path)
    assert rep == {"chunks": 1, "errors": 0, "edits": 1, "agreed": 1}


def test_apply_dual_asr_sequential_multi_edit_same_segment(tmp_path: Path):
    tdir = tmp_path / "transcripts"
    cdir = tmp_path / "corrections"
    tdir.mkdir()
    cdir.mkdir()
    orig = "這個扣瓦斯跟台績電都很強"
    (tdir / "EP998_2026-05-02_test.json").write_text(
        json.dumps(
            {"episode": "EP998", "segments": [{"start": 10.0, "end": 14.0, "text": orig}]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    arb_file = tmp_path / "dual_asr_arbitrated.jsonl"
    arb_file.write_text(
        json.dumps(
            {
                "id": "EP998:dual:0000:10.00",
                "ep": "EP998",
                "model": "qwen4-35b-a3b",
                "edits": [
                    {"start": 10.0, "from": "扣瓦斯", "to": "CoWoS", "agreed": True, "reason": "r1"},
                    {"start": 10.0, "from": "台績電", "to": "台積電", "agreed": True, "reason": "r2"},
                ],
                "error": None,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    stats = apply_dual_asr(
        arbitrated_path=arb_file,
        review_path=tmp_path / "missing_review.json",
        transcripts_dir=tdir,
        corrections_dir=cdir,
        write=True,
    )
    assert stats["applied"] == 2
    saved = load_edits("EP998", cdir)
    new_text, statuses = apply_edits(orig, saved)
    assert new_text == "這個CoWoS跟台積電都很強"
    assert all(st == "applied" for st in statuses)


