"""Tests for src.episode_polish (3-round local Qwen4 single-episode polish)."""

from __future__ import annotations

import json
from pathlib import Path

from src.corrections import apply_edits, load_edits
from src.episode_polish import apply_audited_edits, build_r2_windows, clean_tw, resolve_transcript_path


def test_clean_tw_normalizes_simplified_tai_and_newlines():
    assert clean_tw("這個是各國", "这个是个股\n") == "這個是個股"
    assert clean_tw("台灣公司", "臺灣公司") == "台灣公司"
    assert clean_tw("臺北", "臺北車站") == "臺北車站"  # keeps 臺 if already in `from`
    assert clean_tw("正常詞", "") == ""


def test_build_r2_windows_covers_all_segments():
    segs = [{"start": float(i), "end": float(i + 1), "text": "測" * 20} for i in range(100)]
    wins = build_r2_windows(segs, max_segs=45, max_chars=200)
    assert wins[0][1] == 0
    assert wins[-1][2] == 100
    for (_, _, hi), (_, lo2, _) in zip(wins, wins[1:]):
        assert hi == lo2


def test_apply_audited_edits_sequential_and_overrides(tmp_path: Path):
    tdir = tmp_path / "transcripts"
    cdir = tmp_path / "corrections"
    tdir.mkdir()
    cdir.mkdir()
    orig = "這個肺斑跟無日製政策都很誇張"
    (tdir / "EP997_2026-12-20.json").write_text(
        json.dumps({"episode": "EP997", "segments": [{"start": 12.0, "end": 16.0, "text": orig}]}, ensure_ascii=False),
        encoding="utf-8",
    )
    assert resolve_transcript_path("ep997", tdir).name == "EP997_2026-12-20.json"

    audited = tmp_path / "EP997_r3_audited.json"
    audited.write_text(
        json.dumps(
            [
                {
                    "i": 1,
                    "start": 12.0,
                    "from": "肺斑",
                    "to": "廢辦",
                    "verdict": {"v": "keep", "to": "廢辦", "r": "typo"},
                },
                {
                    "i": 2,
                    "start": 12.0,
                    "from": "無日製政策",
                    "to": "無日誌政策",
                    "verdict": {"v": "keep", "to": "無日誌政策", "r": "ok"},
                },
                {
                    "i": 3,
                    "start": 12.0,
                    "from": "誇張",
                    "to": "花張",
                    "verdict": {"v": "keep", "to": "花張", "r": "bad"},
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    ov = tmp_path / "overrides.json"
    ov.write_text(json.dumps({"1": "費半", "3": None}, ensure_ascii=False), encoding="utf-8")

    stats = apply_audited_edits(
        "EP997",
        audited_path=audited,
        overrides_path=ov,
        transcripts_dir=tdir,
        corrections_dir=cdir,
        write=True,
    )
    assert stats["applied"] == 2
    assert stats["overridden_reject"] == 1
    saved = load_edits("EP997", cdir)
    new_text, statuses = apply_edits(orig, saved)
    assert new_text == "這個費半跟無日誌政策都很誇張"
    assert all(st == "applied" for st in statuses)
