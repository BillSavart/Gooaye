"""Unit tests for RSS parsing, slug generation, glossary normalization, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from src.build_web import build_site, markdown_to_html
from src.fetch_rss import (
    Episode,
    extract_episode_number,
    filter_episodes_by_keyword,
    filter_episodes_by_range,
    format_duration,
    make_episode_slug,
    parse_feed_bytes,
)
from src.transcribe import (
    Glossary,
    format_timestamp,
    group_segments_into_paragraphs,
    postprocess_segments,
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
      <pubDate>Wed, 12 Feb 2025 10:00:00 +0000</pubDate>
      <itunes:duration>42:10</itunes:duration>
      <enclosure url="https://cdn.example.com/ep509.mp3" length="98765" type="audio/mpeg" />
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


def test_postprocess_segments_opencc_and_glossary() -> None:
    glossary = Glossary(
        initial_prompt="",
        exact_replacements={
            "髮說會": "法說會",
            "扣哇斯": "CoWoS",
            "台積店": "台積電",
            "臺積店": "台積電",
        },
        context_watch_terms=[],
    )
    raw = [
        {"start": 12.4, "end": 18.9, "text": "台積店发说会提到扣哇斯产能在台湾扩充"},
        {"start": 19.0, "end": 20.0, "text": "   "},
    ]
    # Note: 发说会 -> 發說會 via s2twp; test exact replacement on 髮說會 directly too
    raw.append({"start": 21.0, "end": 25.0, "text": "髮說會重点在直利率"})

    segments = postprocess_segments(raw, glossary)
    assert len(segments) == 2
    assert segments[0]["timestamp"] == "00:12"
    assert "台積電" in segments[0]["text"]
    assert "CoWoS" in segments[0]["text"]
    assert "產能在臺灣擴充" in segments[0]["text"] or "產能在台灣擴充" in segments[0]["text"]
    assert segments[1]["timestamp"] == "00:21"
    assert "法說會" in segments[1]["text"]


def test_opening_normalization_and_paragraph_grouping() -> None:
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


def test_verify_transcript_outputs_and_build_site(tmp_path: Path) -> None:
    tx_dir = tmp_path / "transcripts"
    rp_dir = tmp_path / "reports"
    site_dir = tmp_path / "site"
    manifest_path = tmp_path / "episodes_manifest.json"
    tx_dir.mkdir()
    rp_dir.mkdir()

    md_file = tx_dir / "EP1_2020-02-27.md"
    json_file = tx_dir / "EP1_2020-02-27.json"
    md_file.write_text("# EP1\n", encoding="utf-8")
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
                    {"start": 10.0, "end": 14.0, "timestamp": "00:10", "text": "今天聊聊台積電。"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    assert verify_transcript_outputs(md_file, json_file) is True

    rp_file = rp_dir / "EP1_2020-02-27_report.md"
    rp_file.write_text(
        "# 報告\n\n> **一句話總結**\n> 聊台積電與市場觀察。\n\n## 重點\n- 觀察 `[00:10]`\n",
        encoding="utf-8",
    )
    html_fragment = markdown_to_html("測試 [17:46] 跳轉")
    assert 'data-seek="1066"' in html_fragment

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
    ep_page = (out / "episodes" / "EP1_2020-02-27.html").read_text(encoding="utf-8")
    assert 'data-seek="10"' in ep_page
    assert "歡迎收聽股癌，我是謝孟恭。" in ep_page
