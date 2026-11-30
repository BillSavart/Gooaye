"""Unit tests for RSS parsing, transcription upgrades, analyzer, and full-text web builder."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.analyze import (
    escape_md_table_cell,
    filter_transcript_paths,
    render_report_markdown,
)
from src.build_web import build_site, markdown_to_html
from src.fetch_rss import (
    Episode,
    download_episode_audio,
    extract_episode_number,
    filter_episodes_by_keyword,
    filter_episodes_by_range,
    format_duration,
    make_episode_slug,
    parse_feed_bytes,
)
from src.transcribe import (
    Glossary,
    assess_transcript_quality,
    build_ffmpeg_preprocess_cmd,
    cleanup_stale_shm_wavs,
    convert_faster_whisper_segments,
    detect_backend,
    extract_low_confidence_segments,
    format_timestamp,
    group_segments_into_paragraphs,
    load_glossary,
    postprocess_segments,
    resolve_default_model,
    select_hotwords,
    select_initial_prompt,
    verify_transcript_outputs,
)


SAMPLE_RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"
     xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"
     xmlns:podcast="https://podcastindex.org/namespace/1.0">
  <channel>
    <title>Gooaye</title>
    <item>
      <title>EP510 | \xe5\x8f\xb0\xe7\xa9\x8d\xe9\x9b\xbb CoWoS \xe8\x88\x87 AI \xe4\xbe\x9b\xe6\x87\x89\xe9\x8f\x88</title>
      <guid>ep-510</guid>
      <link>https://example.com/ep510</link>
      <pubDate>Sat, 15 Feb 2025 10:00:00 +0000</pubDate>
      <itunes:duration>3665</itunes:duration>
      <enclosure url="https://cdn.example.com/ep510.mp3" length="12345678" type="audio/mpeg" />
    </item>
    <item>
      <title>EP509 \xe7\xbe\x8e\xe8\x82\xa1\xe6\xb3\x95\xe8\xaa\xaa\xe6\x9c\x83</title>
      <guid>ep-509</guid>
      <link>https://example.com/ep509</link>
      <pubDate>Wed, 12 Feb 2025 10:00:00 +0000</pubDate>
      <itunes:duration>42:10</itunes:duration>
      <enclosure url="https://cdn.example.com/ep509.mp3" length="1" type="audio/mpeg" />
      <podcast:transcript url="https://cdn.example.com/ep509.srt" type="application/srt" />
    </item>
  </channel>
</rss>
"""


def test_parse_feed_bytes_and_transcript_detection() -> None:
    episodes = parse_feed_bytes(SAMPLE_RSS)
    assert len(episodes) == 2

    ep510 = episodes[0]
    assert ep510.published == "2025-02-15"
    assert ep510.duration == "01:01:05"
    assert ep510.expected_size_bytes == 12345678
    assert ep510.transcript_url is None
    assert ep510.slug.startswith("EP510_2025-02-15")

    ep509 = episodes[1]
    assert ep509.duration == "42:10"
    # SoundOn placeholder length="1" must be treated as unknown (None)
    assert ep509.expected_size_bytes is None
    assert ep509.transcript_url == "https://cdn.example.com/ep509.srt"
    assert ep509.transcript_type == "application/srt"


def test_make_episode_slug_sanitizes_unsafe_chars() -> None:
    slug = make_episode_slug('EP 512: Test / Title? * "Quote"', "2025-03-01")
    assert slug.startswith("EP512_2025-03-01_")
    for forbidden in ['/', '\\', ':', '*', '?', '"', '<', '>', '|']:
        assert forbidden not in slug
    assert make_episode_slug("EP717 | 🦪", "2026-11-25") == "EP717_2026-11-25"


def test_filter_episodes_by_keyword() -> None:
    episodes = [
        Episode("EP717 | 🦪", "2026-11-25", "", "https://a/717.mp3", "50:31", "s717"),
        Episode("EP 511 測試", "2025-02-18", "", "https://a/511.mp3", "40:00", "s511"),
        Episode("EP510 測試", "2025-02-15", "", "https://a/510.mp3", "40:00", "s510"),
        Episode("EP10 | 測試", "2020-03-10", "", "https://a/10.mp3", "30:00", "s10"),
        Episode("EP1 | 開播", "2020-02-27", "", "https://a/1.mp3", "23:43", "s1"),
    ]
    assert [e.slug for e in filter_episodes_by_keyword(episodes, "ep510")] == ["s510"]
    assert [e.slug for e in filter_episodes_by_keyword(episodes, "ep511")] == ["s511"]
    assert [e.slug for e in filter_episodes_by_keyword(episodes, "EP1")] == ["s1"]
    assert extract_episode_number("EP1 |( *・ω・)") == 1.0
    assert [e.slug for e in filter_episodes_by_range(episodes, 1, 510)] == ["s1", "s10", "s510"]


def test_format_duration_and_timestamp() -> None:
    assert format_duration("90") == "01:30"
    assert format_duration("3661") == "01:01:01"
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(65.8) == "01:05"
    assert format_timestamp(3725) == "62:05"


def test_postprocess_segments_s2tw_glossary_and_punctuation() -> None:
    glossary = load_glossary()
    raw = [
        {
            "start": 12.4,
            "end": 18.9,
            "text": "台積店发说会提到扣哇斯产能在台湾扩充，设备股和长期对象打开循环了吗?",
        },
        {"start": 19.0, "end": 20.0, "text": "   "},
        {"start": 21.0, "end": 25.0, "text": "髮說會重点在直利率，臺幣匯率與DRAN跟NAND 卸貨價格!"},
    ]

    segments = postprocess_segments(raw, glossary)
    assert len(segments) == 2
    t0 = segments[0]["text"]
    assert "台積電" in t0
    assert "CoWoS" in t0
    assert "產能在台灣擴充" in t0
    # s2tw must NOT corrupt Taiwan financial/spoken terms like s2twp did
    assert "設備股" in t0 and "裝置股" not in t0
    assert "對象" in t0 and "物件" not in t0
    assert "打開" in t0 and "開啟" not in t0
    assert "循環" in t0 and "迴圈" not in t0
    assert t0.endswith("？")

    t1 = segments[1]["text"]
    assert "法說會" in t1
    assert "殖利率" in t1
    assert "台幣" in t1
    assert "DRAM" in t1
    assert "NAND 現貨" in t1
    assert t1.endswith("！")


def test_era_prompt_and_hotwords_selection() -> None:
    glossary = load_glossary()
    p2020 = select_initial_prompt(glossary, "2020-02-27")
    p2026 = select_initial_prompt(glossary, "2026-11-25")
    assert "新冠疫情" in p2020 and "GB200" not in p2020
    assert "CoWoS" in p2026 and "GB200" in p2026

    hw2020 = select_hotwords(glossary, "2020-02-27")
    hw2026 = select_hotwords(glossary, "2026-11-25")
    assert "謝孟恭" in hw2020 and "申根區" in hw2020
    assert "謝孟恭" in hw2026 and "CoWoS" in hw2026 and "Neocloud" in hw2026


def test_opening_normalization_and_paragraph_grouping_hard_cap() -> None:
    glossary = Glossary(
        initial_prompt="",
        exact_replacements={
            "歡迎收聽《谷外》，我是孟公": "歡迎收聽股癌，我是謝孟恭",
        },
        context_watch_terms=[],
    )
    raw = [
        {"start": 0.0, "end": 4.0, "text": "歡迎收聽《谷外》,我是孟公。"},
        {"start": 4.2, "end": 8.0, "text": "本集節目由贊助商贊助。"},
        {"start": 10.5, "end": 15.0, "text": "隔了比較長的停頓再開始下一段。"},
    ]
    segments = postprocess_segments(raw, glossary)
    assert segments[0]["text"] == "歡迎收聽股癌，我是謝孟恭。"

    paragraphs = group_segments_into_paragraphs(segments, pause_threshold=1.5)
    assert len(paragraphs) == 2
    assert paragraphs[0]["timestamp"] == "00:00"
    assert paragraphs[0]["text"] == "歡迎收聽股癌，我是謝孟恭。本集節目由贊助商贊助。"
    assert paragraphs[1]["timestamp"] == "00:10"

    # Unpunctuated long stream must still break under hard_max_chars / hard_max_seconds
    unpunctuated = [
        {"start": i * 3.0, "end": i * 3.0 + 2.9, "timestamp": format_timestamp(i * 3.0), "text": "這是一段沒有標點符號而且講話很快的測試內容"}
        for i in range(40)
    ]
    capped = group_segments_into_paragraphs(unpunctuated, hard_max_chars=250, hard_max_seconds=45.0)
    assert len(capped) >= 3
    assert all(len(p["text"]) < 300 for p in capped)


def test_detect_backend_and_default_model() -> None:
    with patch("src.transcribe.platform.system", return_value="Linux"), patch(
        "src.transcribe.importlib.util.find_spec",
        side_effect=lambda name: object() if name == "faster_whisper" else None,
    ):
        assert detect_backend("auto") == "faster-whisper"
        assert resolve_default_model("auto") == "large-v3"

    with patch("src.transcribe.platform.system", return_value="Darwin"), patch(
        "src.transcribe.importlib.util.find_spec",
        side_effect=lambda name: object() if name == "mlx_whisper" else None,
    ):
        assert detect_backend("auto") == "mlx"
        assert resolve_default_model("auto") == "mlx-community/whisper-large-v3-mlx"


def test_faster_whisper_segment_conversion_and_low_confidence() -> None:
    fake_segs = [
        SimpleNamespace(
            start=10.0,
            end=15.0,
            text="這段提到CrossTrade和月資安眠",
            avg_logprob=-0.22,
            no_speech_prob=0.01,
            words=[
                SimpleNamespace(word="這段", start=10.0, probability=0.95),
                SimpleNamespace(word="CrossTrade", start=12.1, probability=0.28),
            ],
        ),
        SimpleNamespace(
            start=16.0,
            end=20.0,
            text="這段非常清楚沒有問題",
            avg_logprob=-0.12,
            no_speech_prob=0.01,
            words=[
                SimpleNamespace(word="這段", start=16.0, probability=0.98),
                SimpleNamespace(word="清楚", start=17.5, probability=0.96),
            ],
        ),
    ]
    raw = convert_faster_whisper_segments(iter(fake_segs), word_prob_threshold=0.45)
    processed = postprocess_segments(raw, load_glossary())
    assert "月之暗面" in processed[0]["text"]
    low_conf = extract_low_confidence_segments(processed)
    assert len(low_conf) == 1
    assert low_conf[0]["timestamp"] == "00:10"
    assert low_conf[0]["low_confidence_words"][0]["word"] == "CrossTrade"


def test_ffmpeg_preprocess_cmd_and_stale_shm_cleanup(tmp_path: Path) -> None:
    cmd_none = build_ffmpeg_preprocess_cmd(Path("a.mp3"), Path("a.wav"), audio_filter="none")
    assert "-af" not in cmd_none and "pcm_s16le" in cmd_none

    cmd_hp = build_ffmpeg_preprocess_cmd(Path("a.mp3"), Path("a.wav"), audio_filter="highpass")
    assert "highpass=f=80" in cmd_hp

    cmd_ln = build_ffmpeg_preprocess_cmd(Path("a.mp3"), Path("a.wav"), audio_filter="loudnorm")
    assert any("loudnorm=" in part for part in cmd_ln)

    dead_wav = tmp_path / "gooaye_99999999_deadbeef.wav"
    live_wav = tmp_path / f"gooaye_{os.getpid()}_alive123.wav"
    dead_wav.write_bytes(b"0")
    live_wav.write_bytes(b"0")
    removed = cleanup_stale_shm_wavs(tmp_path)
    assert dead_wav in removed and not dead_wav.exists()
    assert live_wav.exists()


def test_assess_transcript_quality_detects_truncation_and_loops(tmp_path: Path) -> None:
    bad_trunc = tmp_path / "trunc.json"
    bad_trunc.write_text(
        json.dumps(
            {
                "duration": "50:00",
                "segments": [{"start": 0.0, "end": 60.0, "text": "太短了"}],
            }
        ),
        encoding="utf-8",
    )
    q_trunc = assess_transcript_quality(bad_trunc)
    assert q_trunc.ok is False
    assert any("覆蓋率" in w for w in q_trunc.warnings)

    bad_loop = tmp_path / "loop.json"
    bad_loop.write_text(
        json.dumps(
            {
                "duration": "01:00",
                "segments": [
                    {"start": i * 5.0, "end": (i + 1) * 5.0, "text": "謝謝大家收看"}
                    for i in range(10)
                ],
            }
        ),
        encoding="utf-8",
    )
    q_loop = assess_transcript_quality(bad_loop)
    assert q_loop.ok is False
    assert any("重複幻覺" in w for w in q_loop.warnings)

    bad_gap = tmp_path / "gap.json"
    bad_gap.write_text(
        json.dumps(
            {
                "duration": "10:00",
                "segments": [
                    {"start": 0.0, "end": 60.0, "text": "正常開場語音" * 30},
                    {"start": 180.0, "end": 599.0, "text": "中間漏掉兩分鐘後的語音" * 80},
                ],
            }
        ),
        encoding="utf-8",
    )
    q_gap = assess_transcript_quality(bad_gap)
    assert q_gap.ok is False
    assert q_gap.max_gap_seconds == 120.0
    assert any("單次異常長空白間隔" in w for w in q_gap.warnings)


def test_download_episode_audio_retries_incomplete_stream(tmp_path: Path) -> None:
    ep = Episode(
        title="EP1 | Test",
        published="2020-02-27",
        published_raw="",
        audio_url="https://cdn.example.com/ep1.mp3",
        duration="20:00",
        slug="EP1_2020-02-27",
        expected_size_bytes=1,  # Bogus SoundOn size
    )
    full_payload = b"A" * 4096
    attempts = {"n": 0}

    class FakeResp:
        def __init__(self, body: bytes, content_length: int) -> None:
            self._body = body
            self.headers = {"Content-Length": str(content_length)}

        def __enter__(self) -> FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def raise_for_status(self) -> None:
            pass

        def iter_content(self, chunk_size: int = 1024):
            yield self._body

    def fake_get(url: str, stream: bool = True, timeout: object = None):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return FakeResp(full_payload[:2048], len(full_payload))  # Truncated
        return FakeResp(full_payload, len(full_payload))

    with patch("src.fetch_rss.requests.get", side_effect=fake_get), patch(
        "src.fetch_rss.time.sleep", return_value=None
    ):
        path, skipped = download_episode_audio(ep, output_dir=tmp_path, retries=3)

    assert skipped is False
    assert attempts["n"] == 2
    assert path.read_bytes() == full_payload


def test_analyze_exact_ep_filter_and_table_escaping() -> None:
    paths = [
        Path("EP1_2020-02-27.json"),
        Path("EP10_2020-03-10.json"),
        Path("EP100_2021-01-01.json"),
    ]
    assert filter_transcript_paths(paths, "EP1") == [Path("EP1_2020-02-27.json")]
    assert escape_md_table_cell("EP717 | 🦪\n第二行") == r"EP717 \| 🦪 第二行"

    md = render_report_markdown(
        {
            "title": "EP717 | 🦪",
            "slug": "EP717_2026-11-25",
            "published": "2026-11-25",
            "duration": "50:31",
            "model": "large-v3",
        },
        {
            "one_liner": "重點總結",
            "tags": ["輝達"],
            "sections": [
                {"kind": "正片 | 核心", "time_range": "[10:00] - [20:00]", "summary": "第一行\n第二行", "note": "必看"}
            ],
            "macro_views": [],
            "tickers_and_sectors": [],
            "qa_items": [],
            "review_terms": [],
        },
    )
    assert r"| **集數標題** | EP717 \| 🦪 |" in md
    assert r"| 正片 \| 核心 | [10:00] - [20:00] | 第一行 第二行 | 必看 |" in md

    md_multi = render_report_markdown(
        {"title": "EP100", "slug": "EP100", "published": "2020-12-26", "duration": "40:00", "model": "large-v3"},
        {
            "one_liner": "測試多區間時間戳正規化",
            "tags": [],
            "sections": [],
            "macro_views": [],
            "tickers_and_sectors": [
                {
                    "name": "測試標的",
                    "logic": "脈絡",
                    "stance": "中性",
                    "timestamps": "[23:05-23:30, 28:40-29:00]",
                }
            ],
            "qa_items": [],
            "review_terms": [],
        },
    )
    assert "| [23:05] - [23:30], [28:40] - [29:00] |" in md_multi


def test_verify_transcript_outputs_and_build_site_fulltext(tmp_path: Path) -> None:
    tx_dir = tmp_path / "transcripts"
    rp_dir = tmp_path / "reports"
    site_dir = tmp_path / "site"
    manifest_path = tmp_path / "episodes_manifest.json"
    tx_dir.mkdir()
    rp_dir.mkdir()

    md_file = tx_dir / "EP1_2020-02-27.md"
    json_file = tx_dir / "EP1_2020-02-27.json"
    md_file.write_text("# EP1\n", encoding="utf-8")
    # Put a unique keyword deep past 3,000 chars to prove true full-text indexing
    filler = "這是台股市場觀察與總經討論內容。" * 250
    json_file.write_text(
        json.dumps(
            {
                "title": "EP1 | 開播",
                "slug": "EP1_2020-02-27",
                "published": "2020-02-27",
                "duration": "23:43",
                "audio_url": "https://cdn.example.com/ep1.mp3",
                "link": "https://example.com/ep1",
                "segments": [
                    {"start": 0.0, "end": 4.0, "timestamp": "00:00", "text": "歡迎收聽股癌，我是謝孟恭。"},
                    {"start": 10.0, "end": 14.0, "timestamp": "00:10", "text": filler},
                    {"start": 1200.0, "end": 1205.0, "timestamp": "20:00", "text": "深藏在後段的秘密關鍵詞申根區。"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    assert verify_transcript_outputs(md_file, json_file) is True

    rp_file = rp_dir / "EP1_2020-02-27_report.md"
    rp_file.write_text(
        "# 報告\n\n> **一句話總結**\n> 聊台積電與市場觀察。\n\n"
        "| 項目 | 內容 |\n| :--- | :--- |\n| **集數標題** | EP1 \\| 開播 |\n"
        "| **逐字稿** | [EP1_2020-02-27.md](../transcripts/EP1_2020-02-27.md) |\n\n"
        "## 重點\n- 觀察 `[00:10]`\n",
        encoding="utf-8",
    )
    html_fragment = markdown_to_html("測試 [17:46] 跳轉")
    assert 'data-jump-sec="1066"' in html_fragment
    range_fragment = markdown_to_html("測試 [00:00-01:17] 跳轉")
    assert 'data-jump-sec="0"' in range_fragment
    assert 'data-jump-sec="77"' in range_fragment
    list_fragment = markdown_to_html("測試 [08:10, 41:45] 與 [01:00-02:00, 03:00-04:00]")
    assert 'data-jump-sec="490"' in list_fragment
    assert 'data-jump-sec="2505"' in list_fragment
    assert 'data-jump-sec="60"' in list_fragment
    assert 'data-jump-sec="240"' in list_fragment

    manifest_path.write_text(
        json.dumps(
            [
                {
                    "title": "EP1 | 開播",
                    "published": "2020-02-27",
                    "published_raw": "",
                    "audio_url": "https://cdn.example.com/ep1.mp3",
                    "duration": "23:43",
                    "slug": "EP1_2020-02-27",
                }
            ]
        ),
        encoding="utf-8",
    )
    out = build_site(
        site_dir=site_dir,
        transcripts_dir=tx_dir,
        reports_dir=rp_dir,
        manifest_path=manifest_path,
    )
    assert (out / "index.html").exists()
    ft_chunk = out / "data" / "ft_2020.js"
    assert ft_chunk.exists()
    ft_content = ft_chunk.read_text(encoding="utf-8")
    assert "秘密關鍵詞申根區" in ft_content
    assert "[1200," in ft_content

    ep_page = (out / "episodes" / "EP1_2020-02-27.html").read_text(encoding="utf-8")
    assert 'data-jump-sec="10"' in ep_page
    assert 'id="t-10"' in ep_page
    assert "<audio" not in ep_page
    assert "ep1.mp3" not in ep_page
    assert "<td>EP1 | 開播</td>" in ep_page
    assert 'data-switch-tab="transcript"' in ep_page
    assert "歡迎收聽股癌，我是謝孟恭。" in ep_page
