"""Tests for occurrence-level judging (src/qwen_judge.py); no model is called."""

from __future__ import annotations

import json
from pathlib import Path

from src.corrections import diff_to_edits, load_edits, save_edits
from src.mine_rules import Corpus
from src.qwen_judge import (
    Unit,
    apply_judgments,
    core_bounds,
    final_choices,
    find_spans,
    hinted_units,
    hints_for,
    load_hints,
    load_pairs_file,
    load_report_tickers,
    occurrence_units,
    prompt,
    round_paths,
    validation_units,
)
from src.transcribe import Glossary, rebuild_transcript_files


def _write(path: Path, texts: list[str]) -> None:
    segments = [
        {"start": float(i * 3), "end": float(i * 3 + 3), "timestamp": f"00:0{i * 3}", "text": t, "raw_text": t}
        for i, t in enumerate(texts)
    ]
    payload = {
        "title": "EP7 | 測試",
        "slug": "EP7_2020-01-01_測試",
        "published": "2020-01-01",
        "published_raw": "",
        "duration": "00:10",
        "audio_url": "https://example.com/ep7.mp3",
        "link": "",
        "guid": "ep7",
        "model": "large-v3",
        "elapsed_seconds": 1.0,
        "initial_prompt": "",
        "context_watch_terms": [],
        "low_confidence_segments": [],
        "text": "\n".join(texts),
        "segments": segments,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def test_core_bounds() -> None:
    assert core_bounds("微影，", "緯穎，") == (0, 1)
    assert core_bounds("Marvel", "Marvell") == (6, 0)


def test_pairs_rewriting_the_same_core_are_judged_once(tmp_path: Path) -> None:
    _write(tmp_path / "EP7_2020-01-01_測試.json", ["我買了微影，", "微影技術很強"])
    pairs = {("微影", "緯穎"): 3, ("微影，", "緯穎，"): 2, ("微影", "維影"): 1}
    units = occurrence_units(Corpus(tmp_path), pairs)
    assert [(u.old, u.options, u.start, u.pos) for u in units] == [
        ("微影", ["緯穎", "維影"], 0.0, 3),
        ("微影", ["緯穎", "維影"], 3.0, 0),
    ]
    assert units[0].pairs == sorted(["微影→緯穎", "微影→維影", "微影，→緯穎，"])
    assert units[0].context.endswith("我買了【微影】，／微影技術很強")
    assert (units[0].before, units[0].after) == ("我買了", "，")


def test_validation_reverts_the_hand_fix(tmp_path: Path) -> None:
    transcripts, corrections = tmp_path / "t", tmp_path / "c"
    transcripts.mkdir()
    _write(transcripts / "EP7_2020-01-01_測試.json", ["前面一段", "我買了緯穎股票"])
    save_edits("EP7", diff_to_edits("我買了微影股票", "我買了緯穎股票", 3.0, "git:abc"), corrections)
    (unit,) = validation_units(Corpus(transcripts), {("微影", "緯穎"): 1}, corrections, 10, 2, 0)
    assert (unit.old, unit.expected) == ("微影", "緯穎")
    assert unit.context == "前面一段／我買了【微影】股票"


def _judgment(unit_old: str, start: float, pos: int, before: str, after: str, answer: str) -> dict:
    return {
        "id": f"EP7@{start:.2f}#{pos}:{unit_old}",
        "ep": "EP7",
        "start": start,
        "pos": pos,
        "before": before,
        "old": unit_old,
        "options": ["緯穎"],
        "after": after,
        "pairs": ["微影→緯穎"],
        "answer": answer,
        "model": "qwen-test",
    }


def test_apply_writes_reviewed_changes_as_overlay_edits(tmp_path: Path) -> None:
    from opencc import OpenCC

    transcripts, corrections = tmp_path / "t", tmp_path / "c"
    transcripts.mkdir()
    json_path = transcripts / "EP7_2020-01-01_測試.json"
    _write(json_path, ["微影和微影", "微影技術", "還有微影", "不再骨骸茫茫"])
    rows = [
        _judgment("微影", 0.0, 0, "", "和微影", "緯穎"),
        _judgment("微影", 0.0, 3, "微影和", "", "緯穎"),
        _judgment("微影", 3.0, 0, "", "技術", "微影"),  # Qwen keeps the lithography one
        _judgment("微影", 6.0, 2, "還有", "", "unsure"),  # a human resolves it below
        _judgment("微影", 6.0, 2, "還要", "", "緯穎") | {"id": "stale"},  # text no longer matches
        _judgment("骨骸", 9.0, 2, "不再", "茫茫", "緯穎") | {"options": ["股癌"], "answer": "股癌"},
    ]
    judgments = corrections / "queue" / "qwen_judgments.jsonl"
    judgments.parent.mkdir(parents=True)
    judgments.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    review = judgments.with_name("qwen_review.json")
    # the reviewer resolves the unsure one and writes text that was not an option (股海)
    overrides = {"EP7@6.00#2:微影": "緯穎", "EP7@9.00#2:骨骸": "股海"}
    review.write_text(json.dumps({"overrides": overrides}, ensure_ascii=False), encoding="utf-8")

    apply_judgments(judgments, review, transcripts, corrections, write=False)
    assert load_edits("EP7", corrections) == []

    apply_judgments(judgments, review, transcripts, corrections, write=True)
    assert {e.source for e in load_edits("EP7", corrections)} == {"qwen:qwen-test"}
    glossary = Glossary(initial_prompt="", exact_replacements={}, context_watch_terms=[])
    result = rebuild_transcript_files(json_path, glossary=glossary, converter=OpenCC("s2tw"), corrections_dir=corrections)
    assert not result["overlay"].conflicts
    segments = json.loads(json_path.read_text(encoding="utf-8"))["segments"]
    assert [s["text"] for s in segments] == ["緯穎和緯穎", "微影技術", "還有緯穎", "不再股海茫茫"]


def test_apply_twice_does_not_reapply_an_answer_that_extends_the_old_text(tmp_path: Path) -> None:
    from opencc import OpenCC

    transcripts, corrections = tmp_path / "t", tmp_path / "c"
    transcripts.mkdir()
    json_path = transcripts / "EP7_2020-01-01_測試.json"
    _write(json_path, ["他買了Upstar"])
    row = _judgment("Upstar", 0.0, 3, "他買了", "", "Upstart")
    judgments = corrections / "queue" / "qwen_judgments.jsonl"
    judgments.parent.mkdir(parents=True)
    judgments.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    review = judgments.with_name("qwen_review.json")
    review.write_text('{"overrides": {}}', encoding="utf-8")
    glossary = Glossary(initial_prompt="", exact_replacements={}, context_watch_terms=[])
    for _ in range(2):
        apply_judgments(judgments, review, transcripts, corrections, write=True)
        rebuild_transcript_files(json_path, glossary=glossary, converter=OpenCC("s2tw"), corrections_dir=corrections)
    segments = json.loads(json_path.read_text(encoding="utf-8"))["segments"]
    assert [s["text"] for s in segments] == ["他買了Upstart"]


def _unit(before: str, old: str, options: list[str], after: str, ep: str = "EP7") -> Unit:
    return Unit(f"{ep}@0.00#0:{old}", ep, 0.0, len(before), before, old, options, after, f"{before}【{old}】{after}")


def test_find_spans_respects_latin_edges() -> None:
    assert find_spans("我買CCL跟cclx", "CCL") == [(2, 5)]
    assert find_spans("nordvpn.com.gooaye", "gooaye") == [(12, 18)]
    assert find_spans("nordvpn.comgooaye", "gooaye") == []


def test_hints_cover_options_their_surroundings_and_the_wrong_side() -> None:
    hints = {"癌大": "主持人暱稱", "鴻海": "台股 2317", "微影": "曝光技術", "緯穎": "台股 6669", "嘉澤": "3533"}
    assert hints_for(_unit("最近鴻", "海大", ["癌大"], "漲了"), hints, {}) == ["鴻海：台股 2317", "癌大：主持人暱稱"]
    assert hints_for(_unit("謝謝", "AIDA的", ["癌大的"], "分享"), hints, {}) == ["癌大：主持人暱稱"]
    assert hints_for(_unit("製程上的", "微影", ["緯穎"], "技術"), hints, {}) == ["微影：曝光技術", "緯穎：台股 6669"]
    assert hints_for(_unit("我買了", "股票", ["鼓票"], ""), hints, {}) == []


def test_report_names_mentioning_an_option_are_added(tmp_path: Path) -> None:
    report = {"tickers_and_sectors": [{"name": "嘉澤 (3533) / 連接器"}, {"name": "朋程（逐字稿：佳澤）"}, {"name": "台積電"}]}
    (tmp_path / "EP7_2020-01-01_測試_report.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    tickers = load_report_tickers(tmp_path)
    assert tickers == {"EP7": ["嘉澤 (3533) / 連接器", "朋程（逐字稿：佳澤）", "台積電"]}
    # the parenthesised ASR form must not count as a mention of 佳澤
    assert hints_for(_unit("這個", "佳澤", ["嘉澤"], "也是"), {}, tickers) == ["本集重點整理列出的標的：嘉澤 (3533) / 連接器"]
    assert hints_for(_unit("這個", "佳澤", ["嘉澤"], "也是", ep="EP8"), {}, tickers) == []


def test_prompt_without_hints_is_the_first_round_wording() -> None:
    unit = _unit("我買了", "微影", ["緯穎"], "股票")
    assert prompt(unit) == "片段：我買了【微影】股票\n\n【微影】在這裡指的是「微影」還是「緯穎」？無法判斷就答 unsure。"
    unit.hints = ["緯穎：台股 6669"]
    assert "參考資料（只是詞義說明，仍要依片段的上下文判斷）：\n- 緯穎：台股 6669\n\n【微影】" in prompt(unit)


def test_load_hints_skips_comments(tmp_path: Path) -> None:
    path = tmp_path / "hints.json"
    path.write_text(json.dumps({"_說明": "註解", "癌大": "暱稱", "空白": " "}, ensure_ascii=False), encoding="utf-8")
    assert load_hints(path) == {"癌大": "暱稱"}
    assert load_hints(tmp_path / "missing.json") == {}


def test_rechecked_answers_override_the_first_round_and_review_overrides_both(tmp_path: Path) -> None:
    first = [
        _judgment("微影", 0.0, 0, "", "和微影", "微影") | {"context": "【微影】和微影"},
        _judgment("微影", 3.0, 0, "", "技術", "微影") | {"context": "【微影】技術"},
        _judgment("微影", 6.0, 2, "還有", "", "unsure") | {"context": "還有【微影】"},
    ]
    (unit,) = hinted_units(first[:1], {"緯穎": "台股 6669"}, {})
    assert (unit.id, unit.context, unit.hints) == (first[0]["id"], "【微影】和微影", ["緯穎：台股 6669"])
    judgments, hinted, review = tmp_path / "j.jsonl", tmp_path / "h.jsonl", tmp_path / "r.json"
    judgments.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in first), encoding="utf-8")
    rechecked = [first[0] | {"answer": "緯穎"}, first[1] | {"answer": "error"}, first[2] | {"answer": "緯穎"}]
    hinted.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rechecked), encoding="utf-8")
    review.write_text(json.dumps({"overrides": {first[2]["id"]: "微影"}}, ensure_ascii=False), encoding="utf-8")
    choices = final_choices(judgments, review, hinted)
    assert [(row.get("first_answer"), answer) for row, answer in choices.values()] == [
        ("微影", "緯穎"),
        (None, "微影"),  # the re-ask failed: the first answer stands
        ("unsure", "微影"),
    ]



def test_follow_up_rounds_replace_earlier_answers_in_name_order(tmp_path: Path) -> None:
    first = [_judgment("回答", 0.0, 0, "", "大家", "回答"), _judgment("回答", 3.0, 2, "一個大", "", "回答")]
    judgments, review = tmp_path / "j.jsonl", tmp_path / "r.json"
    judgments.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in first), encoding="utf-8")
    new_spot = _judgment("回答", 6.0, 0, "", "了", "回檔")
    rounds = [tmp_path / "qwen_judgments_round_20261204-a.jsonl", tmp_path / "qwen_judgments_round_20261205-b.jsonl"]
    rounds[0].write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in (first[1] | {"answer": "輝達"}, new_spot)),
        encoding="utf-8",
    )
    rounds[1].write_text(json.dumps(first[1] | {"answer": "回檔"}, ensure_ascii=False) + "\n", encoding="utf-8")
    review.write_text(json.dumps({"overrides": {new_spot["id"]: "回答"}}, ensure_ascii=False), encoding="utf-8")
    assert round_paths(tmp_path) == rounds
    choices = final_choices(judgments, review, None, round_paths(tmp_path))
    assert [answer for _, answer in choices.values()] == ["回答", "回檔", "回答"]
    assert choices[first[1]["id"]][0]["first_answer"] == "輝達"

def test_recheck_skips_answers_that_already_had_glosses() -> None:
    from src.qwen_judge import needs_recheck

    row = {"old": "AIDA", "answer": "AIDA", "hints": []}
    assert needs_recheck(row)
    assert not needs_recheck(row | {"hints": ["癌大：主持人的暱稱"]})  # asked by run --hints already
    assert not needs_recheck(row | {"answer": "癌大"})
    assert needs_recheck(row | {"answer": "unsure"})


def test_load_pairs_file_supports_comments_and_episode_limits(tmp_path: Path) -> None:
    path = tmp_path / "pairs.txt"
    path.write_text(
        "# curated pairs\n\nCPU=CPO\n新興=欣興\tEP1, EP2\nCoplay=Cold Plate\nCoplay=Coldplay\n",
        encoding="utf-8",
    )
    pairs, limits = load_pairs_file(path)
    assert set(pairs) == {("CPU", "CPO"), ("新興", "欣興"), ("Coplay", "Cold Plate"), ("Coplay", "Coldplay")}
    assert limits == {("新興", "欣興"): {"EP1", "EP2"}}
