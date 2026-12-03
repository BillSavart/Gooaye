"""Tests for the correction overlay (src/corrections.py) and its transcript rebuild wiring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.corrections import (
    Edit,
    apply_edit,
    apply_edits,
    apply_overlay,
    diff_to_edits,
    episode_key,
    load_edits,
    record_change,
    save_edits,
)
from src.transcribe import Glossary, rebuild_transcript_files


def _roundtrip(base: str, target: str) -> list[Edit]:
    edits = diff_to_edits(base, target, start=12.5, source="test")
    replayed, statuses = apply_edits(base, edits)
    assert replayed == target
    assert statuses == ["applied"] * len(edits)
    return edits


@pytest.mark.parametrize(
    "base, target",
    [
        ("然後因為我不知道先向老闆怎麼樣，", "然後因為我不知道鈊象老闆怎麼樣，"),  # plain swap
        ("文貌奇蹟都在漲", "穩懋啟碁都在漲"),  # adjacent fixes
        ("文貌今天跟奇蹟都在漲", "穩懋今天跟啟碁都在漲"),  # separate fixes, later context is corrected text
        ("我覺得不錯", "我覺得還不錯"),  # insertion
        ("這個這個東西很好", "這個東西很好"),  # deletion
        ("紅海跟紅海都在講", "紅海跟鴻海都在講"),  # same string twice, only the second is wrong
        ("回答回答回答", "回答輝達回答"),  # repeated string, middle occurrence
        ("我覺得Marvel跟Pentier都不錯", "我覺得Marvell跟Palantir都不錯"),  # English word swaps
        ("COWAS產能", "CoWoS產能"),
        ("然後他媽的AIDA很強", "然後他媽的癌大很強"),
    ],
)
def test_diff_edits_replay_exactly(base: str, target: str) -> None:
    edits = _roundtrip(base, target)
    assert edits


def test_english_fixes_are_whole_words() -> None:
    edits = _roundtrip("Marvel還有Pentier", "Marvell還有Palantir")
    assert [(e.old, e.new) for e in edits] == [("Marvel", "Marvell"), ("Pentier", "Palantir")]


def test_edit_fields_match_documented_example() -> None:
    (edit,) = diff_to_edits("然後因為我不知道先向老闆怎麼樣，", "然後因為我不知道鈊象老闆怎麼樣，", 2668.42, "git:d43172a")
    assert edit.to_json() == {
        "start": 2668.42,
        "pos": 8,
        "before": "我不知道",
        "from": "先向",
        "to": "鈊象",
        "after": "老闆怎麼",
        "source": "git:d43172a",
    }


def test_already_applied_edit_is_reported_and_text_untouched() -> None:
    base, target = "我覺得文貌很強", "我覺得穩懋很強"
    (edit,) = diff_to_edits(base, target, 1.0, "test")
    assert apply_edit(target, edit) == (target, "already")


def test_substring_fix_is_not_applied_twice() -> None:
    # EP256's real edit: the fix sits at the segment end, so `after` is empty and the old word is
    # a prefix of the new one. Once the glossary fixes it upstream, replay must not give Marvelll.
    edit = Edit(start=2672.51, pos=10, before="AMD跟", old="Marvel", new="Marvell", after="", source="git:bc19257")
    assert apply_edit("AMD跟Marvel", edit) == ("AMD跟Marvell", "applied")
    assert apply_edit("AMD跟Marvell", edit) == ("AMD跟Marvell", "already")


def test_matches_never_split_latin_words() -> None:
    edit = Edit(start=0.0, pos=2, before="", old="Ida", new="癌大", after="", source="test")
    assert apply_edit("我在Florida看到", edit) == ("我在Florida看到", "conflict")
    assert apply_edit("我在Ida看到", edit) == ("我在癌大看到", "applied")


def test_already_beats_relaxed_match_elsewhere() -> None:
    # The fixed spot now reads 輝達 (full context intact); a relaxed match must not hit the other 回答.
    (edit,) = diff_to_edits("我回答你，回答很強", "我回答你，輝達很強", 1.0, "test")
    assert apply_edit("我回答你，輝達很強", edit) == ("我回答你，輝達很強", "already")


def test_relaxed_context_after_glossary_change() -> None:
    (edit,) = diff_to_edits("所以台機電跟文貌都在漲", "所以台機電跟穩懋都在漲", 1.0, "test")
    # Glossary later fixes 台機電 -> 台積電 to the left of the edit.
    text, status = apply_edit("所以台積電跟文貌都在漲", edit)
    assert (text, status) == ("所以台積電跟穩懋都在漲", "applied_relaxed")


def test_conflict_changes_nothing() -> None:
    (edit,) = diff_to_edits("我覺得文貌很強", "我覺得穩懋很強", 1.0, "test")
    other = "完全不同的一句話，沒有那個字"
    assert apply_edit(other, edit) == (other, "conflict")


def _seg(start: float, text: str) -> dict:
    return {"start": start, "end": start + 3.0, "text": text}


def test_overlay_retimes_after_resegmentation() -> None:
    edits = diff_to_edits("我覺得文貌很強", "我覺得穩懋很強", 100.0, "test")
    # Re-transcription merged/shifted segments: nothing starts at 100.0 any more.
    segments = [_seg(95.2, "前面一句"), _seg(98.7, "然後我覺得文貌很強啦"), _seg(140.0, "我覺得文貌很強")]
    report = apply_overlay(segments, edits)
    assert dict(report.counts) == {"retimed": 1}
    assert segments[1]["text"] == "然後我覺得穩懋很強啦"
    assert segments[2]["text"] == "我覺得文貌很強"  # outside the retime window


def test_overlay_reports_conflict_without_touching_segments() -> None:
    edits = diff_to_edits("我覺得文貌很強", "我覺得穩懋很強", 100.0, "test")
    segments = [_seg(100.0, "完全重轉成別的內容"), _seg(103.0, "下一句")]
    before = [dict(s) for s in segments]
    report = apply_overlay(segments, edits)
    assert dict(report.counts) == {"conflict": 1}
    assert len(report.conflicts) == 1 and not report.ok
    assert segments == before


def test_record_change_stacks_a_second_layer(tmp_path: Path) -> None:
    raw = "所以文貌跟回答都在漲"
    segment = _seg(42.0, raw)
    edits: list[Edit] = []
    record_change(edits, segment, "所以穩懋跟回答都在漲", source="dict")
    record_change(edits, segment, "所以穩懋跟輝達都在漲", source="human")
    assert [e.source for e in edits] == ["dict", "human"]

    save_edits("EP7", edits, tmp_path)
    loaded = load_edits("EP7", tmp_path)
    assert loaded == edits
    replayed = [_seg(42.0, raw)]
    report = apply_overlay(replayed, loaded)
    assert replayed[0]["text"] == "所以穩懋跟輝達都在漲"
    assert dict(report.counts) == {"applied": 2}


def test_save_edits_keeps_per_segment_order(tmp_path: Path) -> None:
    a1 = Edit(start=20.0, pos=0, before="", old="甲", new="乙", after="", source="first")
    b = Edit(start=5.0, pos=0, before="", old="丙", new="丁", after="", source="other")
    a2 = Edit(start=20.0, pos=0, before="", old="乙", new="戊", after="", source="second")
    save_edits("EP9", [a1, b, a2], tmp_path)
    assert [e.source for e in load_edits("EP9", tmp_path)] == ["other", "first", "second"]
    save_edits("EP9", [], tmp_path)
    assert not (tmp_path / "EP9.jsonl").exists()


def test_episode_key() -> None:
    assert episode_key("EP120_2021-01-23_某個標題") == "EP120"
    assert episode_key("EP1_2020-02-27") == "EP1"


def _write_transcript(path: Path) -> None:
    segments = [
        {"start": 0.0, "end": 3.0, "timestamp": "00:00", "text": "今天聊文貌", "raw_text": "今天聊文貌"},
        {
            "start": 3.0,
            "end": 6.0,
            "timestamp": "00:03",
            "text": "台積電很強",
            "raw_text": "台机店很强",
            "avg_logprob": -0.9,
        },
    ]
    payload = {
        "title": "EP5 | 測試",
        "slug": "EP5_2020-01-01_測試",
        "published": "2020-01-01",
        "published_raw": "",
        "duration": "00:10",
        "audio_url": "https://example.com/ep5.mp3",
        "link": "",
        "guid": "ep5",
        "model": "large-v3",
        "elapsed_seconds": 1.0,
        "initial_prompt": "轉錄當時的 prompt",
        "context_watch_terms": [],
        "low_confidence_segments": [],
        "text": "\n".join(s["text"] for s in segments),
        "segments": segments,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def test_rebuild_applies_overlay_and_keeps_raw_text(tmp_path: Path) -> None:
    from opencc import OpenCC

    # s2tw yields 臺機店 from the raw 台机店; the glossary maps it like the real one does.
    glossary = Glossary(initial_prompt="新的 prompt", exact_replacements={"臺機店": "台積電"}, context_watch_terms=[])
    json_path = tmp_path / "EP5_2020-01-01_測試.json"
    _write_transcript(json_path)
    corrections = tmp_path / "corrections"
    save_edits("EP5", diff_to_edits("今天聊文貌", "今天聊穩懋", 0.0, "human"), corrections)

    kwargs = dict(glossary=glossary, converter=OpenCC("s2tw"), corrections_dir=corrections)
    preview = rebuild_transcript_files(json_path, write=False, **kwargs)
    assert preview["json_changed"] and preview["md_changed"]
    assert "文貌" in json_path.read_text(encoding="utf-8")  # write=False leaves files alone

    result = rebuild_transcript_files(json_path, **kwargs)
    assert dict(result["overlay"].counts) == {"applied": 1}
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert [s["text"] for s in payload["segments"]] == ["今天聊穩懋", "台積電很強"]
    assert [s["raw_text"] for s in payload["segments"]] == ["今天聊文貌", "台机店很强"]
    assert payload["text"] == "今天聊穩懋\n台積電很強"
    assert payload["initial_prompt"] == "轉錄當時的 prompt"
    assert [s["text"] for s in payload["low_confidence_segments"]] == ["台積電很強"]
    assert "今天聊穩懋" in json_path.with_suffix(".md").read_text(encoding="utf-8")

    again = rebuild_transcript_files(json_path, **kwargs)
    assert not again["json_changed"] and not again["md_changed"]


def test_forced_retranscription_keeps_hand_fixes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from unittest.mock import patch

    from src.fetch_rss import Episode
    from src.transcribe import transcribe_episode

    glossary_path = tmp_path / "glossary.json"
    glossary_path.write_text(json.dumps({"initial_prompt": "", "exact_replacements": {}}), encoding="utf-8")
    corrections = tmp_path / "corrections"
    save_edits(
        "EP6",
        diff_to_edits("我覺得文貌很強", "我覺得穩懋很強", 10.0, "human")
        + diff_to_edits("今天不談回答", "今天不談輝達", 20.0, "human"),
        corrections,
    )
    # The new run segments differently: the first fix moved to 9.4 s, the second sentence changed.
    raw = [
        {"start": 9.4, "end": 12.0, "text": "然后我觉得文貌很强"},
        {"start": 20.0, "end": 23.0, "text": "完全不一样的句子"},
    ]
    episode = Episode(
        title="EP6 | 測試", published="2020-01-01", published_raw="", audio_url="u", duration="00:30", slug="EP6_2020-01-01"
    )
    with patch("src.transcribe._transcribe_with_faster_whisper", return_value=(raw, "zh")):
        _, json_path, skipped = transcribe_episode(
            tmp_path / "a.mp3",
            episode,
            output_dir=tmp_path,
            model="large-v3",
            backend="faster-whisper",
            preprocess_audio=False,
            glossary_path=glossary_path,
            force=True,
            corrections_dir=corrections,
        )
    assert not skipped
    segments = json.loads(json_path.read_text(encoding="utf-8"))["segments"]
    assert [s["text"] for s in segments] == ["然後我覺得穩懋很強", "完全不一樣的句子"]
    assert segments[0]["raw_text"] == "然后我觉得文貌很强"
    err = capsys.readouterr().err
    assert "retimed=1" in err and "conflict=1" in err and "'回答' -> '輝達'" in err
    assert len(load_edits("EP6", corrections)) == 2  # conflicting edit is kept for review


# ---------------------------------------------------------------------------
# Step 2: word_replacements, glossary rebase, prune
# ---------------------------------------------------------------------------


def test_word_replacements_respect_latin_word_edges() -> None:
    from src.transcribe import apply_word_replacements

    rules = {"Ida": "癌大", "COWAS": "CoWoS", "COWAS S": "CoWoS-S", "Marvel": "Marvell", "文貌": "穩懋"}
    assert apply_word_replacements("我在Florida看到Ida你好", rules) == "我在Florida看到癌大你好"
    assert apply_word_replacements("用COWAS S封裝跟COWAS", rules) == "用CoWoS-S封裝跟CoWoS"
    assert apply_word_replacements("Marvel跟Marvell", rules) == "Marvell跟Marvell"  # no cascade
    assert apply_word_replacements("文貌很強", rules) == "穩懋很強"


def test_postprocess_applies_word_replacements() -> None:
    glossary = Glossary(initial_prompt="", exact_replacements={}, context_watch_terms=[], word_replacements={"Ida": "癌大"})
    from src.transcribe import postprocess_segments

    segs = postprocess_segments([{"start": 0.0, "end": 1.0, "text": "Ida你好,Florida"}], glossary)
    assert segs[0]["text"] == "癌大你好，Florida"


@pytest.mark.parametrize(
    "old_base, target, rules",
    [
        # A new rule fixes part of a merged historical edit (春田Morata -> 村田 Murata).
        ("最大的是春田Morata跟TDK", "最大的是村田 Murata跟TDK", {"Morata": "Murata"}),
        # The rule spans the edit's left context and its old text (米 + 洪生意).
        ("那米洪生意在上次的廣告之後", "那米鴻生醫在上次的廣告之後", {"米洪": "米鴻"}),
        # Rule fixes both copies; the edit must still delete the duplicate, not count as "already".
        ("本集節目由米紅米紅生醫贊助。", "本集節目由米鴻生醫贊助。", {"米紅": "米鴻"}),
        # Rule fixes both spots; the edit's deletion of 的 must still land on the first one.
        ("介紹過那個定毛的站長，之前那個定毛站長", "介紹過那個定錨站長，之前那個定毛站長", {"定毛": "定錨"}),
    ],
)
def test_overlay_survives_new_glossary_rules(old_base: str, target: str, rules: dict[str, str]) -> None:
    from src.transcribe import apply_word_replacements

    edits = diff_to_edits(old_base, target, 5.0, "human")
    segments = [_seg(5.0, apply_word_replacements(old_base, rules))]
    report = apply_overlay(segments, edits, rebase=lambda t: apply_word_replacements(t, rules))
    assert report.ok, report.conflicts
    # Invariant: rebuilding with the rule equals applying the rule to the hand-corrected text.
    assert segments[0]["text"] == apply_word_replacements(target, rules)


def test_overlay_statuses_follow_input_order() -> None:
    edits = diff_to_edits("我覺得文貌很強", "我覺得穩懋很強", 1.0, "t") + diff_to_edits("今天聊回答", "今天聊輝達", 0.0, "t")
    segments = [_seg(0.0, "今天聊回答"), _seg(1.0, "我覺得穩懋很強")]
    report = apply_overlay(segments, edits)
    assert report.statuses == ["already", "applied"]


def test_prune_drops_only_redundant_edits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src import corrections, transcribe

    json_path = tmp_path / "EP5_2020-01-01_測試.json"
    _write_transcript(json_path)  # segment 0 raw: 今天聊文貌
    corr = tmp_path / "corrections"
    edits = diff_to_edits("今天聊文貌", "今天聊穩懋", 0.0, "git:x") + diff_to_edits("台積電很強", "台積電超強", 3.0, "git:x")
    save_edits("EP5", edits, corr)
    glossary = Glossary(
        initial_prompt="", exact_replacements={"臺機店": "台積電"}, context_watch_terms=[], word_replacements={"文貌": "穩懋"}
    )
    monkeypatch.setattr(transcribe, "load_glossary", lambda *a, **k: glossary)

    assert corrections.prune(tmp_path, corr, write=True) == 0
    assert [(e.old, e.new) for e in load_edits("EP5", corr)] == [("很", "超")]


def test_mined_rule_expansions_never_cut_latin_words() -> None:
    from src.mine_rules import expansions

    edit = Edit(start=0.0, pos=4, before="AMD跟", old="Marvel", new="Marvell", after="還有", source="git:x")
    keys = {k for k, _, _ in expansions(edit)}
    assert "Marvel" in keys and "跟Marvel還" in keys
    assert not any(k.startswith("D跟") for k in keys)  # would start inside "AMD"


def test_review_veto_scope(tmp_path: Path) -> None:
    from src.mine_rules import Candidate, Review

    def cand(key: str, value: str, core: tuple[str, str]) -> Candidate:
        return Candidate(key, value, core, (0, len(core[0])))

    cands = {
        ("微影", "緯穎"): cand("微影", "緯穎", ("微影", "緯穎")),
        ("新野", "星野"): cand("新野", "星野", ("新", "星")),
    }
    review_path = tmp_path / "dict_review.json"
    review_path.write_text(
        json.dumps(
            {
                "rejected": [{"from": "微影", "to": "緯穎"}, {"from": "新野", "to": "星野"}],
                "accepted": [{"from": "6669微影", "to": "6669緯穎"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    review = Review(review_path, cands)
    assert review.veto(cand("微影，", "緯穎，", ("微影", "緯穎")))  # whole multi-char core vetoed
    assert review.veto(cand("6669微影", "6669緯穎", ("微影", "緯穎"))) is None  # explicitly accepted
    assert review.veto(cand("新野，", "星野，", ("新", "星")))  # contains the rejected key
    assert review.veto(cand("新宇", "星宇", ("新", "星"))) is None  # same 1-char core, different word
