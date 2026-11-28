"""Static website generator with true full-text search across all Gooaye transcripts & reports."""

from __future__ import annotations

import argparse
import collections
import functools
import html
import http.server
import json
import re
import socketserver
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import quote

from src.config import MANIFEST_PATH, REPORTS_DIR, SITE_DIR, TRANSCRIPTS_DIR
from src.fetch_rss import Episode, extract_episode_number, load_episodes_manifest, parse_duration_seconds
from src.transcribe import group_segments_into_paragraphs

_TS_PATTERN = re.compile(r"\[(\d{2,3}):(\d{2})\]")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")

# Era-spanning curated topic categories (2020 - 2026+)
TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "輝達 / AI": ("輝達", "NVIDIA", "黃仁勳", "xAI", "OpenAI", "ChatGPT", "GB200", "AI"),
    "台積電 / 半導體": ("台積電", "CoWoS", "半導體", "晶圓", "設備", "ASIC", "聯發科", "AMD", "Broadcom"),
    "記憶體": ("記憶體", "DRAM", "NAND", "HBM"),
    "總經 / 聯準會": ("聯準會", "Fed", "CPI", "PCE", "升息", "降息", "通膨", "QE", "美債", "匯率", "VIX"),
    "網通 / 散熱 / 光通訊": ("光通訊", "矽光子", "CPO", "散熱", "奇鋐", "雙鴻", "CCL", "伺服器"),
    "電動車 / 衛星 / 機器人": ("Tesla", "特斯拉", "電動車", "衛星", "SpaceX", "機器人", "資安"),
    "航運 / 疫情 / 地緣政治": ("航運", "長榮", "陽明", "疫情", "武漢肺炎", "關稅", "BIS", "中國"),
    "投資心法": ("縮圈", "部位", "風控", "槓桿", "本益比", "定期定額", "技術分析"),
}

CURATED_TOPIC_ORDER = list(TOPIC_KEYWORDS.keys())
MAX_EXTRA_TAG_CHIPS = 12


@dataclass(frozen=True)
class SiteEpisode:
    """Merged metadata, transcript, and report record for one episode."""

    slug: str
    title: str
    published: str
    year: str
    duration: str
    ep_num: float | None
    audio_url: str
    link: str
    has_transcript: bool
    has_report: bool
    summary: str
    tags: list[str]
    search_text: str


def timestamp_to_seconds(minutes_str: str, seconds_str: str) -> int:
    """Convert MM:SS strings into total seconds."""
    return int(minutes_str) * 60 + int(seconds_str)


def _safe_href(raw_url: str) -> str:
    """Allow only safe http(s), anchor, or relative links."""
    url = raw_url.strip()
    lower = url.lower()
    if lower.startswith(("http://", "https://", "#", "/", "./", "../")):
        return url
    if ":" not in url:
        return url
    return "#"


def inject_timestamp_buttons(escaped_html: str) -> str:
    """Replace [mm:ss] markers with in-page transcript-jump buttons (no audio streaming)."""
    def _repl(match: re.Match[str]) -> str:
        mm, ss = match.group(1), match.group(2)
        secs = timestamp_to_seconds(mm, ss)
        return (
            f'<button type="button" class="ts-btn" data-jump-sec="{secs}" '
            f'title="跳至逐字稿 {mm}:{ss} 附近">⏱ {mm}:{ss}</button>'
        )

    return _TS_PATTERN.sub(_repl, escaped_html)


def render_inline_markdown(text: str) -> str:
    """Escape HTML and render bold, inline code, safe links, and timestamp seek buttons."""
    escaped = html.escape(text, quote=True)

    def _link_repl(match: re.Match[str]) -> str:
        label, raw_href = match.group(1), match.group(2)
        # Convert broken relative transcript .md links inside reports into in-page tab switchers
        if "../transcripts/" in raw_href and raw_href.endswith(".md"):
            return (
                '<button type="button" class="inline-tab-link" data-switch-tab="transcript">'
                f"{label}（切換至逐字稿分頁）</button>"
            )
        href = _safe_href(html.unescape(raw_href))
        return (
            f'<a href="{html.escape(href, quote=True)}" '
            f'target="_blank" rel="noopener noreferrer">{label}</a>'
        )

    escaped = _LINK_RE.sub(_link_repl, escaped)
    escaped = _INLINE_CODE_RE.sub(r"<code>\1</code>", escaped)
    escaped = _BOLD_RE.sub(r"<strong>\1</strong>", escaped)
    return inject_timestamp_buttons(escaped)


def _split_md_table_row(line: str) -> list[str]:
    """Split a Markdown table row while respecting backslash-escaped pipes (\\|)."""
    trimmed = line.strip()
    if trimmed.startswith("|"):
        trimmed = trimmed[1:]
    if trimmed.endswith("|") and not trimmed.endswith("\\|"):
        trimmed = trimmed[:-1]
    cells = _UNESCAPED_PIPE_RE.split(trimmed)
    return [c.strip().replace("\\|", "|") for c in cells]


def markdown_to_html(md_text: str) -> str:
    """Convert report Markdown (headings, blockquotes, lists, tables, hr) to clean HTML."""
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            out.append("<hr>")
            i += 1
            continue

        # Headings
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            level = min(max(level, 1), 6)
            content = stripped[level:].strip()
            if level == 1:
                i += 1
                continue
            out.append(f"<h{level}>{render_inline_markdown(content)}</h{level}>")
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            inner = "<br>".join(render_inline_markdown(ql) for ql in quote_lines if ql)
            out.append(f'<blockquote class="summary-callout">{inner}</blockquote>')
            continue

        # Markdown Table
        if (
            stripped.startswith("|")
            and i + 1 < n
            and lines[i + 1].strip().startswith("|")
            and "---" in lines[i + 1]
        ):
            headers = _split_md_table_row(stripped)
            i += 2  # skip header and separator
            rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_split_md_table_row(lines[i]))
                i += 1
            table_html = ['<div class="table-wrap"><table><thead><tr>']
            for h_cell in headers:
                table_html.append(f"<th>{render_inline_markdown(h_cell)}</th>")
            table_html.append("</tr></thead><tbody>")
            for row in rows:
                table_html.append("<tr>")
                for idx in range(len(headers)):
                    cell = row[idx] if idx < len(row) else ""
                    table_html.append(f"<td>{render_inline_markdown(cell)}</td>")
                table_html.append("</tr>")
            table_html.append("</tbody></table></div>")
            out.append("".join(table_html))
            continue

        # Unordered list
        if stripped.startswith("- "):
            out.append("<ul>")
            while i < n and lines[i].strip().startswith("- "):
                item_text = lines[i].strip()[2:].strip()
                out.append(f"<li>{render_inline_markdown(item_text)}</li>")
                i += 1
            out.append("</ul>")
            continue

        # Ordered list (with optional indented sub-bullets)
        if re.match(r"^\d+\.\s+", stripped):
            out.append("<ol>")
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                item_head = re.sub(r"^\d+\.\s+", "", lines[i].strip())
                i += 1
                sub_bullets: list[str] = []
                while i < n and lines[i].startswith("   ") and lines[i].strip().startswith("- "):
                    sub_bullets.append(lines[i].strip()[2:].strip())
                    i += 1
                item_html = render_inline_markdown(item_head)
                if sub_bullets:
                    subs = "".join(f"<li>{render_inline_markdown(sb)}</li>" for sb in sub_bullets)
                    item_html += f"<ul>{subs}</ul>"
                out.append(f"<li>{item_html}</li>")
            out.append("</ol>")
            continue

        # Paragraph
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith(("#", ">", "|", "- ", "---"))
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            i += 1
        out.append(f"<p>{render_inline_markdown(' '.join(para_lines))}</p>")

    return "\n".join(out)


def extract_report_summary(report_md: str) -> str:
    """Pull the one-sentence summary from a Stage 4 Markdown report."""
    lines = report_md.splitlines()
    for idx, line in enumerate(lines):
        if "一句話總結" in line:
            collected: list[str] = []
            j = idx + 1
            while j < len(lines) and lines[j].strip().startswith(">"):
                txt = lines[j].strip().lstrip(">").strip()
                if txt and "一句話總結" not in txt:
                    collected.append(txt)
                j += 1
            if collected:
                return re.sub(r"\*\*", "", " ".join(collected))
    return ""


def _strip_markdown_syntax(md_text: str) -> str:
    """Produce plain searchable text from Markdown report content."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", md_text)
    text = re.sub(r"[#>*`|]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def infer_topic_tags(text: str, explicit_tags: list[str] | None = None) -> list[str]:
    """Infer topic tags from report/transcript text plus any explicit tags."""
    tags: list[str] = []
    for t in explicit_tags or []:
        cleaned = str(t).strip()
        if cleaned and cleaned not in tags:
            tags.append(cleaned)
    lowered = text.lower()
    for label, keywords in TOPIC_KEYWORDS.items():
        if any(kw.lower() in lowered for kw in keywords) and label not in tags:
            tags.append(label)
    return tags[:8]


def _render_episode_html(
    ep: SiteEpisode,
    report_html: str,
    paragraphs: list[dict[str, str]],
    prev_ep: SiteEpisode | None,
    next_ep: SiteEpisode | None,
) -> str:
    """Render a standalone episode detail HTML page."""
    nav_prev = (
        f'<a class="nav-btn" href="{quote(prev_ep.slug)}.html">← {html.escape(prev_ep.title)}</a>'
        if prev_ep and prev_ep.has_transcript
        else '<span class="nav-btn disabled">已是最早集數</span>'
    )
    nav_next = (
        f'<a class="nav-btn" href="{quote(next_ep.slug)}.html">{html.escape(next_ep.title)} →</a>'
        if next_ep and next_ep.has_transcript
        else '<span class="nav-btn disabled">已是最新收錄</span>'
    )

    tags_html = "".join(f'<span class="tag">{html.escape(t)}</span>' for t in ep.tags)
    para_blocks = []
    for p in paragraphs:
        ts = p["timestamp"]
        mm, ss = ts.split(":")
        secs = timestamp_to_seconds(mm, ss)
        para_blocks.append(
            f'<p class="tx-para" id="t-{secs}" data-ts="{html.escape(ts)}" data-sec="{secs}">'
            f'<a class="ts-badge" href="#t-{secs}" title="段落時間戳 {html.escape(ts)}">{html.escape(ts)}</a> '
            f'<span class="tx-text">{html.escape(p["text"])}</span>'
            f"</p>"
        )
    transcript_html = "\n".join(para_blocks)

    if report_html:
        report_section = report_html
        default_report_active = " active"
        default_tx_active = ""
    else:
        report_section = (
            '<div class="empty-callout">'
            "<p>此集已完成高精度逐字稿轉錄，尚未生成 AI 財經重點整理報告。</p>"
            '<p>可先切換至「完整逐字稿」分頁閱讀與搜尋，或執行 <code>.venv/bin/python -m src.analyze --ep '
            f'"{html.escape(ep.slug)}"</code> 生成重點報告。</p>'
            "</div>"
        )
        default_report_active = ""
        default_tx_active = " active"

    return f"""<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(ep.title)} — 《Gooaye 股癌》逐字稿資料庫</title>
  <link rel="stylesheet" href="../assets/style.css">
</head>
<body>
  <header class="site-header">
    <div class="container header-inner">
      <a class="brand" href="../index.html">← 回到《股癌》全集總覽</a>
      <button type="button" id="theme-toggle" class="theme-btn">切換深色/淺色</button>
    </div>
  </header>

  <main class="container episode-page">
    <section class="ep-hero">
      <div class="ep-meta">
        <span>{html.escape(ep.published)}</span>
        <span>時長 {html.escape(ep.duration)}</span>
        <span>{'已有重點報告' if ep.has_report else '僅逐字稿'}</span>
      </div>
      <h1>{html.escape(ep.title)}</h1>
      <div class="tag-row">{tags_html}</div>
    </section>

    <div class="tabs">
      <button type="button" class="tab-btn{default_report_active}" data-tab="report">財經重點整理</button>
      <button type="button" class="tab-btn{default_tx_active}" data-tab="transcript">完整逐字稿（{len(paragraphs)} 段）</button>
    </div>

    <section id="tab-report" class="tab-panel{default_report_active} report-body">
      {report_section}
    </section>

    <section id="tab-transcript" class="tab-panel{default_tx_active}">
      <div class="tx-filter-bar">
        <input type="search" id="tx-search" placeholder="在此集逐字稿內搜尋關鍵字（支援空白分隔多詞，例如：台積電 CoWoS）...">
        <span id="tx-match-count"></span>
      </div>
      <div class="transcript-body">
        {transcript_html}
      </div>
    </section>

    <nav class="ep-nav">
      {nav_prev}
      {nav_next}
    </nav>
  </main>

  <script src="../assets/app.js"></script>
</body>
</html>
"""


def _write_static_assets(assets_dir: Path) -> None:
    """Write CSS and JS assets (including lazy year-chunk full-text search) for the static site."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    css = """
:root {
  --bg: #0f1419;
  --surface: #182028;
  --surface-2: #202a35;
  --border: #2c3846;
  --text: #e7edf3;
  --muted: #93a4b7;
  --accent: #38bdf8;
  --accent-soft: rgba(56, 189, 248, 0.14);
  --green: #34d399;
  --amber: #fbbf24;
}
html[data-theme="light"] {
  --bg: #f6f8fb;
  --surface: #ffffff;
  --surface-2: #eef2f6;
  --border: #d8e0ea;
  --text: #18222f;
  --muted: #5a6a7d;
  --accent: #0284c7;
  --accent-soft: rgba(2, 132, 199, 0.1);
  --green: #059669;
  --amber: #d97706;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.75;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.container { max-width: 1120px; margin: 0 auto; padding: 0 20px; }
.site-header {
  position: sticky; top: 0; z-index: 30;
  background: var(--surface); border-bottom: 1px solid var(--border);
  backdrop-filter: blur(8px);
}
.header-inner {
  display: flex; align-items: center; justify-content: space-between;
  min-height: 58px; gap: 12px;
}
.brand { font-weight: 700; font-size: 1.05rem; color: var(--text); }
.theme-btn, .speed-btn, .tab-btn, .ts-btn, .filter-chip, .load-more-btn, .inline-tab-link {
  cursor: pointer; border: 1px solid var(--border);
  background: var(--surface-2); color: var(--text);
  border-radius: 8px; padding: 5px 11px; font-size: 0.86rem;
}
.inline-tab-link { color: var(--accent); background: var(--accent-soft); border-color: transparent; padding: 2px 8px; }
.inline-tab-link:hover { border-color: var(--accent); }
.hero { padding: 28px 0 18px; }
.hero h1 { margin: 0 0 8px; font-size: 1.85rem; }
.hero p { margin: 0; color: var(--muted); }
.stats-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 12px; margin: 20px 0;
}
.stat-card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 12px; padding: 14px 16px;
}
.stat-label { font-size: 0.82rem; color: var(--muted); }
.stat-value { font-size: 1.4rem; font-weight: 700; margin-top: 2px; }
.controls-panel {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 12px; padding: 16px; margin-bottom: 20px;
}
.search-row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }
.search-row input, .search-row select, .tx-filter-bar input {
  background: var(--bg); color: var(--text);
  border: 1px solid var(--border); border-radius: 8px;
  padding: 10px 12px; font-size: 0.95rem;
}
.search-row input { flex: 1; min-width: 240px; }
.search-hint { font-size: 0.82rem; color: var(--muted); margin: 0 0 10px; }
.chip-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.filter-chip.active, .tab-btn.active, .speed-btn.active {
  background: var(--accent-soft); border-color: var(--accent); color: var(--accent); font-weight: 600;
}
.episodes-grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr));
  gap: 14px; padding-bottom: 24px;
}
.ep-card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 12px; padding: 16px; display: flex; flex-direction: column; gap: 8px;
}
.ep-card.pending { opacity: 0.62; }
.ep-card-top { display: flex; justify-content: space-between; font-size: 0.82rem; color: var(--muted); }
.badge { padding: 2px 8px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; }
.badge-report { background: rgba(52, 211, 153, 0.16); color: var(--green); }
.badge-tx { background: var(--accent-soft); color: var(--accent); }
.badge-wait { background: var(--surface-2); color: var(--muted); }
.ep-title { font-size: 1.08rem; font-weight: 700; margin: 0; }
.ep-summary { font-size: 0.9rem; color: var(--muted); margin: 0; }
.hit-list {
  display: flex; flex-direction: column; gap: 6px;
  border-top: 1px dashed var(--border); padding-top: 8px; margin-top: 2px;
}
.hit-item {
  font-size: 0.84rem; line-height: 1.55; color: var(--text);
  background: var(--surface-2); border-radius: 8px; padding: 6px 9px;
}
.hit-link {
  font-family: ui-monospace, monospace; font-size: 0.78rem;
  margin-right: 6px; font-weight: 600;
}
.pagination-bar {
  display: flex; justify-content: center; gap: 12px; align-items: center;
  padding: 8px 0 48px;
}
.load-more-btn { padding: 9px 18px; font-size: 0.92rem; font-weight: 600; }
.load-more-btn:hover { border-color: var(--accent); color: var(--accent); }
.tag-row { display: flex; gap: 6px; flex-wrap: wrap; }
.tag {
  font-size: 0.76rem; padding: 2px 8px; border-radius: 6px;
  background: var(--surface-2); color: var(--muted); border: 1px solid var(--border);
}
.episode-page { padding: 24px 0 60px; }
.ep-hero h1 { margin: 8px 0 12px; font-size: 1.65rem; }
.ep-meta { display: flex; gap: 14px; color: var(--muted); font-size: 0.9rem; flex-wrap: wrap; }
.audio-bar {
  margin-top: 16px; background: var(--surface); border: 1px solid var(--border);
  border-radius: 12px; padding: 12px 14px;
}
.audio-bar-top { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 8px; }
.audio-label { font-size: 0.85rem; color: var(--muted); }
.audio-bar audio { width: 100%; height: 38px; }
.tabs { display: flex; gap: 10px; margin: 20px 0 16px; }
.tab-panel { display: none; background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 22px; }
.tab-panel.active { display: block; }
.summary-callout {
  margin: 0 0 18px; padding: 14px 16px; border-left: 4px solid var(--accent);
  background: var(--accent-soft); border-radius: 0 8px 8px 0;
}
.table-wrap { overflow-x: auto; margin: 14px 0; }
table { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
th, td { border: 1px solid var(--border); padding: 9px 11px; text-align: left; vertical-align: top; }
th { background: var(--surface-2); }
.ts-btn, .ts-badge {
  display: inline-flex; align-items: center; gap: 3px;
  padding: 2px 7px; font-size: 0.8rem; font-family: ui-monospace, monospace;
  color: var(--accent); background: var(--accent-soft); border-radius: 6px;
  border: 1px solid transparent; text-decoration: none;
}
.ts-btn:hover, .ts-badge:hover { border-color: var(--accent); text-decoration: none; }
.tx-filter-bar { display: flex; gap: 10px; align-items: center; margin-bottom: 16px; flex-wrap: wrap; }
.tx-filter-bar input { flex: 1; min-width: 240px; }
.tx-para { margin: 0 0 16px; padding: 4px 6px; border-radius: 6px; }
.tx-para.hidden { display: none; }
.tx-para.target-highlight { background: var(--accent-soft); outline: 1px solid var(--accent); }
mark { background: rgba(251, 191, 36, 0.35); color: inherit; padding: 0 2px; border-radius: 3px; }
.ep-nav { display: flex; justify-content: space-between; gap: 12px; margin-top: 20px; flex-wrap: wrap; }
.nav-btn {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 10px; padding: 10px 14px; font-size: 0.9rem;
}
.nav-btn.disabled { opacity: 0.45; pointer-events: none; color: var(--muted); }
.empty-callout { padding: 16px; background: var(--surface-2); border-radius: 10px; }
""".strip()

    js = """
(() => {
  const root = document.documentElement;
  const savedTheme = localStorage.getItem("gooaye-theme");
  if (savedTheme) root.setAttribute("data-theme", savedTheme);

  const themeBtn = document.getElementById("theme-toggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
      root.setAttribute("data-theme", next);
      localStorage.setItem("gooaye-theme", next);
    });
  }

  function escHtml(s) {
    return String(s || "").replace(/[&<>"]/g, (c) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]
    ));
  }

  function escapeRegex(s) {
    return s.replace(/[.*+?^${}()|[\\]\\\\]/g, "\\\\$&");
  }

  // Safely highlight raw text BEFORE HTML escaping so entities like &amp; are never corrupted.
  function highlightTerms(rawText, terms) {
    if (!terms || !terms.length) return escHtml(rawText);
    const pattern = terms.map(escapeRegex).filter(Boolean).join("|");
    if (!pattern) return escHtml(rawText);
    const re = new RegExp(pattern, "gi");
    let out = "";
    let lastIdx = 0;
    let match;
    while ((match = re.exec(rawText)) !== null) {
      if (match.index > lastIdx) {
        out += escHtml(rawText.slice(lastIdx, match.index));
      }
      out += `<mark>${escHtml(match[0])}</mark>`;
      lastIdx = re.lastIndex;
      if (match[0].length === 0) re.lastIndex += 1;
    }
    if (lastIdx < rawText.length) {
      out += escHtml(rawText.slice(lastIdx));
    }
    return out;
  }

  function formatSec(sec) {
    const s = Math.max(0, Math.floor(sec));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function parseTerms(q) {
    return q.trim().split(/\\s+/).map((t) => t.trim()).filter(Boolean);
  }

  function activateTab(target) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === target);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${target}`);
    });
  }

  function jumpToTranscriptSec(targetSec) {
    if (!Number.isFinite(targetSec) || targetSec < 0) return;
    activateTab("transcript");
    const paras = Array.from(document.querySelectorAll(".tx-para"));
    let bestPara = null;
    let bestDiff = Infinity;
    paras.forEach((p) => {
      p.classList.remove("target-highlight");
      if (p.classList.contains("hidden")) return;
      const pSec = parseInt(p.dataset.sec || "0", 10);
      const diff = Math.abs(pSec - targetSec);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestPara = p;
      }
    });
    if (bestPara) {
      bestPara.classList.add("target-highlight");
      bestPara.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });

  document.addEventListener("click", (e) => {
    const tabBtn = e.target.closest("[data-switch-tab]");
    if (tabBtn) {
      activateTab(tabBtn.dataset.switchTab);
      return;
    }
    const tsBtn = e.target.closest("[data-jump-sec]");
    if (tsBtn) {
      const sec = parseInt(tsBtn.dataset.jumpSec || "0", 10);
      jumpToTranscriptSec(sec);
    }
  });

  // Episode page: in-page transcript filter + deep-link (?t=sec&q=query)
  const txSearch = document.getElementById("tx-search");
  const txCount = document.getElementById("tx-match-count");
  if (txSearch) {
    const paras = Array.from(document.querySelectorAll(".tx-para"));
    paras.forEach((p) => {
      const span = p.querySelector(".tx-text");
      if (span) span.dataset.raw = span.textContent || "";
    });

    function runTxFilter() {
      const terms = parseTerms(txSearch.value);
      const termsLower = terms.map((t) => t.toLowerCase());
      let hits = 0;
      paras.forEach((p) => {
        const span = p.querySelector(".tx-text");
        if (!span) return;
        const raw = span.dataset.raw || "";
        if (!terms.length) {
          p.classList.remove("hidden");
          span.textContent = raw;
          return;
        }
        const rawLower = raw.toLowerCase();
        const matched = termsLower.every((t) => rawLower.includes(t));
        if (!matched) {
          p.classList.add("hidden");
          span.textContent = raw;
        } else {
          p.classList.remove("hidden");
          hits += 1;
          span.innerHTML = highlightTerms(raw, terms);
        }
      });
      if (txCount) txCount.textContent = terms.length ? `符合 ${hits} 個段落` : "";
    }

    txSearch.addEventListener("input", runTxFilter);

    // Handle deep link from global full-text search
    const params = new URLSearchParams(window.location.search);
    const qParam = params.get("q");
    const tParam = params.get("t");
    if (qParam || tParam !== null) {
      activateTab("transcript");
      if (qParam) {
        txSearch.value = qParam;
        runTxFilter();
      }
      if (tParam !== null) {
        const targetSec = parseInt(tParam, 10);
        if (Number.isFinite(targetSec) && targetSec >= 0) {
          jumpToTranscriptSec(targetSec);
        }
      }
    }
  }

  // Index page: live filtering, pagination, and lazy year-chunk full-text search
  const grid = document.getElementById("episodes-grid");
  if (grid && window.__EP_INDEX__) {
    const allItems = window.__EP_INDEX__;
    const chunkFiles = window.__FT_CHUNKS__ || {};
    window.__FT_DATA__ = window.__FT_DATA__ || {};
    const loadedChunks = new Set();
    const loadingPromises = new Map();

    const searchInput = document.getElementById("global-search");
    const statusFilter = document.getElementById("status-filter");
    const yearFilter = document.getElementById("year-filter");
    const sortSelect = document.getElementById("sort-order");
    const resultInfo = document.getElementById("result-info");
    const searchHint = document.getElementById("search-hint");
    const paginationBar = document.getElementById("pagination-bar");
    const PAGE_SIZE = 48;
    let visibleLimit = PAGE_SIZE;
    let activeTag = "";
    let debounceTimer = null;

    function loadChunk(yearKey) {
      if (loadedChunks.has(yearKey)) return Promise.resolve();
      const relSrc = chunkFiles[yearKey];
      if (!relSrc) return Promise.resolve();
      if (loadingPromises.has(yearKey)) return loadingPromises.get(yearKey);
      const p = new Promise((resolve) => {
        const s = document.createElement("script");
        s.src = relSrc;
        s.async = true;
        s.onload = () => {
          loadedChunks.add(yearKey);
          resolve();
        };
        s.onerror = () => resolve();
        document.body.appendChild(s);
      });
      loadingPromises.set(yearKey, p);
      return p;
    }

    function ensureChunksLoaded(yearVal) {
      const targetYears = yearVal === "all"
        ? Object.keys(chunkFiles)
        : (chunkFiles[yearVal] ? [yearVal] : []);
      const pending = targetYears.filter((y) => !loadedChunks.has(y));
      if (!pending.length) return Promise.resolve(false);
      if (searchHint) {
        searchHint.textContent = `正在載入全集逐字稿索引（${pending.length} 個年份分片）...`;
      }
      return Promise.all(pending.map(loadChunk)).then(() => true);
    }

    function makeSnippet(text, terms) {
      const lower = text.toLowerCase();
      let firstPos = -1;
      for (const t of terms) {
        const idx = lower.indexOf(t.toLowerCase());
        if (idx !== -1 && (firstPos === -1 || idx < firstPos)) firstPos = idx;
      }
      const start = Math.max(0, firstPos - 28);
      const end = Math.min(text.length, start + 118);
      const prefix = start > 0 ? "…" : "";
      const suffix = end < text.length ? "…" : "";
      return prefix + highlightTerms(text.slice(start, end), terms) + suffix;
    }

    function findFulltextHits(slug, terms, termsLower) {
      const entries = window.__FT_DATA__[slug];
      if (!entries) return null;
      const hits = [];
      let allTextMatched = false;

      // First try paragraph-level AND matches (most precise)
      for (let i = 0; i < entries.length; i++) {
        const [sec, txt] = entries[i];
        const low = txt.toLowerCase();
        if (termsLower.every((t) => low.includes(t))) {
          hits.push({ sec, txt });
          if (hits.length >= 3) break;
        }
      }
      if (hits.length > 0) return hits;

      // Fallback: episode-level AND across different paragraphs
      if (termsLower.length > 1) {
        const found = new Set();
        const candidateHits = [];
        for (let i = 0; i < entries.length; i++) {
          const [sec, txt] = entries[i];
          const low = txt.toLowerCase();
          let hitHere = false;
          for (const t of termsLower) {
            if (low.includes(t)) {
              found.add(t);
              hitHere = true;
            }
          }
          if (hitHere && candidateHits.length < 3) {
            candidateHits.push({ sec, txt });
          }
        }
        allTextMatched = found.size === termsLower.length;
        if (allTextMatched) return candidateHits;
      }
      return [];
    }

    document.querySelectorAll(".filter-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        activeTag = chip.dataset.tag || "";
        visibleLimit = PAGE_SIZE;
        document.querySelectorAll(".filter-chip").forEach((c) => c.classList.toggle("active", c === chip));
        render();
      });
    });

    function render() {
      const rawQ = (searchInput?.value || "").trim();
      const terms = parseTerms(rawQ);
      const termsLower = terms.map((t) => t.toLowerCase());
      const status = statusFilter?.value || "transcribed";
      const year = yearFilter?.value || "all";
      const sortOrder = sortSelect?.value || "desc";

      if (terms.length > 0) {
        ensureChunksLoaded(year).then((didLoad) => {
          if (didLoad) render();
        });
      }

      const matchedRecords = [];
      for (const item of allItems) {
        if (status === "transcribed" && !item.has_transcript) continue;
        if (status === "report" && !item.has_report) continue;
        if (status === "pending" && item.has_transcript) continue;
        if (year !== "all" && item.year !== year) continue;
        if (activeTag && !(item.tags || []).includes(activeTag)) continue;

        let ftHits = [];
        if (terms.length > 0) {
          const metaHay = `${item.title} ${item.published} ${item.summary} ${(item.tags || []).join(" ")} ${item.search_text}`.toLowerCase();
          const metaMatch = termsLower.every((t) => metaHay.includes(t));
          const ftResult = findFulltextHits(item.slug, terms, termsLower);
          if (ftResult && ftResult.length > 0) {
            ftHits = ftResult;
          } else if (!metaMatch) {
            continue;
          }
        }
        matchedRecords.push({ item, ftHits });
      }

      matchedRecords.sort((a, b) => {
        const na = a.item.ep_num ?? -1;
        const nb = b.item.ep_num ?? -1;
        return sortOrder === "asc" ? na - nb : nb - na;
      });

      if (resultInfo) {
        resultInfo.textContent = `符合 ${matchedRecords.length} / ${allItems.length} 集`;
      }
      if (searchHint) {
        const totalChunks = Object.keys(chunkFiles).length;
        if (terms.length > 0 && loadedChunks.size > 0) {
          searchHint.textContent = `已啟用全集逐字稿與報告全文搜尋（已載入 ${loadedChunks.size}/${totalChunks} 個年份分片；空白可分隔多關鍵字）`;
        } else {
          searchHint.textContent = "支援跨全集逐字稿與財經報告全文搜尋（輸入關鍵字自動載入年份全文索引，空白可分隔多詞）";
        }
      }

      const displayList = matchedRecords.slice(0, visibleLimit);
      grid.innerHTML = displayList.map(({ item, ftHits }) => {
        const badge = item.has_report
          ? '<span class="badge badge-report">逐字稿＋報告</span>'
          : item.has_transcript
            ? '<span class="badge badge-tx">已有逐字稿</span>'
            : '<span class="badge badge-wait">待轉錄</span>';
        const tagsHtml = (item.tags || []).map((t) => `<span class="tag">${escHtml(t)}</span>`).join("");
        const epHref = `episodes/${encodeURIComponent(item.slug)}.html`;
        const titleHtml = item.has_transcript
          ? `<a href="${epHref}">${highlightTerms(item.title, terms)}</a>`
          : `<span>${highlightTerms(item.title, terms)}</span>`;

        let hitsHtml = "";
        if (ftHits.length > 0 && item.has_transcript) {
          const rows = ftHits.map((h) => {
            const isReport = h.sec < 0;
            const jumpHref = isReport
              ? `${epHref}`
              : `${epHref}?t=${h.sec}&q=${encodeURIComponent(rawQ)}`;
            const badgeText = isReport ? "📄 報告" : `⏱ ${formatSec(h.sec)}`;
            return (
              `<div class="hit-item">` +
              `<a class="hit-link" href="${jumpHref}">${badgeText}</a>` +
              `${makeSnippet(h.txt, terms)}` +
              `</div>`
            );
          }).join("");
          hitsHtml = `<div class="hit-list">${rows}</div>`;
        }

        return `
          <article class="ep-card ${item.has_transcript ? "" : "pending"}">
            <div class="ep-card-top">
              <span>${escHtml(item.published)} · ${escHtml(item.duration)}</span>
              ${badge}
            </div>
            <h2 class="ep-title">${titleHtml}</h2>
            ${item.summary ? `<p class="ep-summary">${highlightTerms(item.summary, terms)}</p>` : ""}
            ${hitsHtml}
            <div class="tag-row">${tagsHtml}</div>
          </article>
        `;
      }).join("");

      if (paginationBar) {
        const remaining = matchedRecords.length - displayList.length;
        if (remaining > 0) {
          paginationBar.innerHTML = `
            <button type="button" id="btn-load-more" class="load-more-btn">載入更多（尚餘 ${remaining} 集）</button>
            <button type="button" id="btn-load-all" class="load-more-btn">一次顯示全部（${matchedRecords.length} 集）</button>
          `;
          document.getElementById("btn-load-more")?.addEventListener("click", () => {
            visibleLimit += PAGE_SIZE;
            render();
          });
          document.getElementById("btn-load-all")?.addEventListener("click", () => {
            visibleLimit = matchedRecords.length;
            render();
          });
        } else {
          paginationBar.innerHTML = "";
        }
      }
    }

    if (searchInput) {
      searchInput.addEventListener("input", () => {
        visibleLimit = PAGE_SIZE;
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(render, 150);
      });
    }
    [statusFilter, yearFilter, sortSelect].forEach((el) => {
      if (el) {
        el.addEventListener("change", () => {
          visibleLimit = PAGE_SIZE;
          render();
        });
      }
    });
    render();
  }
})();
""".strip()

    (assets_dir / "style.css").write_text(css + "\n", encoding="utf-8")
    (assets_dir / "app.js").write_text(js + "\n", encoding="utf-8")


def _select_top_filter_chips(site_records: list[SiteEpisode]) -> list[str]:
    """Build a bounded, curated filter chip list so 717 episodes never explode the UI."""
    present_tags = collections.Counter()
    for rec in site_records:
        for t in rec.tags:
            present_tags[t] += 1

    chips: list[str] = [cat for cat in CURATED_TOPIC_ORDER if present_tags.get(cat, 0) > 0]
    extras = [
        tag
        for tag, _ in present_tags.most_common()
        if tag not in chips
    ][:MAX_EXTRA_TAG_CHIPS]
    chips.extend(extras)
    return chips


def build_site(
    site_dir: Path = SITE_DIR,
    transcripts_dir: Path = TRANSCRIPTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    manifest_path: Path = MANIFEST_PATH,
) -> Path:
    """Build static HTML site and year-sharded full-text search index."""
    site_dir.mkdir(parents=True, exist_ok=True)
    episodes_dir = site_dir / "episodes"
    data_dir = site_dir / "data"
    episodes_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    _write_static_assets(site_dir / "assets")

    manifest_episodes = load_episodes_manifest(manifest_path)
    manifest_by_slug: dict[str, Episode] = {ep.slug: ep for ep in manifest_episodes}

    transcript_by_slug: dict[str, dict[str, Any]] = {}
    if transcripts_dir.exists():
        for jp in sorted(transcripts_dir.glob("*.json")):
            data = json.loads(jp.read_text(encoding="utf-8"))
            transcript_by_slug[data.get("slug") or jp.stem] = data

    all_slugs = list(manifest_by_slug.keys())
    for slug in transcript_by_slug:
        if slug not in manifest_by_slug:
            all_slugs.append(slug)

    site_records: list[SiteEpisode] = []
    episode_pages_payload: dict[str, tuple[str, list[dict[str, str]]]] = {}
    fulltext_by_year: dict[str, dict[str, list[list[Any]]]] = collections.defaultdict(dict)

    for slug in all_slugs:
        tx_data = transcript_by_slug.get(slug)
        mf_ep = manifest_by_slug.get(slug)

        title = (tx_data or {}).get("title") or (mf_ep.title if mf_ep else slug)
        published = (tx_data or {}).get("published") or (mf_ep.published if mf_ep else "")
        year = published[:4] if len(published) >= 4 and published[:4].isdigit() else "other"
        duration = (tx_data or {}).get("duration") or (mf_ep.duration if mf_ep else "unknown")
        audio_url = (tx_data or {}).get("audio_url") or (mf_ep.audio_url if mf_ep else "")
        link = (tx_data or {}).get("link") or (mf_ep.link if mf_ep else "")
        ep_num = extract_episode_number(title)

        report_md_path = reports_dir / f"{slug}_report.md"
        report_json_path = reports_dir / f"{slug}_report.json"
        has_report = report_md_path.exists()
        report_md = report_md_path.read_text(encoding="utf-8") if has_report else ""
        explicit_tags: list[str] = []
        summary = ""
        if report_json_path.exists():
            try:
                rj = json.loads(report_json_path.read_text(encoding="utf-8"))
                summary = rj.get("one_liner", "")
                explicit_tags = list(rj.get("tags") or [])
            except (json.JSONDecodeError, OSError):
                pass
        if not summary and report_md:
            summary = extract_report_summary(report_md)

        paragraphs: list[dict[str, str]] = []
        full_tx_text = ""
        ft_entries: list[list[Any]] = []
        if has_report and report_md:
            plain_report = _strip_markdown_syntax(report_md)
            if plain_report:
                ft_entries.append([-1, plain_report])

        if tx_data:
            paragraphs = group_segments_into_paragraphs(tx_data.get("segments", []))
            full_tx_text = " ".join(p["text"] for p in paragraphs)
            for p in paragraphs:
                mm, ss = p["timestamp"].split(":")
                ft_entries.append([timestamp_to_seconds(mm, ss), p["text"]])
            if not summary and paragraphs:
                summary = paragraphs[0]["text"][:110] + ("…" if len(paragraphs[0]["text"]) > 110 else "")

        if ft_entries:
            fulltext_by_year[year][slug] = ft_entries

        tags = infer_topic_tags(f"{title} {report_md} {full_tx_text[:4000]}", explicit_tags)
        # Keep lightweight metadata snippet for instant pre-chunk matching
        search_snippet = _strip_markdown_syntax(report_md)[:600] if has_report else full_tx_text[:400]

        rec = SiteEpisode(
            slug=slug,
            title=title,
            published=published,
            year=year,
            duration=duration,
            ep_num=ep_num,
            audio_url=audio_url,
            link=link,
            has_transcript=tx_data is not None,
            has_report=has_report,
            summary=summary,
            tags=tags,
            search_text=search_snippet,
        )
        site_records.append(rec)
        if tx_data is not None:
            report_html = markdown_to_html(report_md) if report_md else ""
            episode_pages_payload[slug] = (report_html, paragraphs)

    # Write year-sharded full-text index scripts (works via both HTTP and file://)
    ft_chunk_manifest: dict[str, str] = {}
    for stale in data_dir.glob("ft_*.js"):
        stale.unlink(missing_ok=True)
    for year_key in sorted(fulltext_by_year.keys(), reverse=True):
        chunk_filename = f"ft_{year_key}.js"
        chunk_json = json.dumps(
            fulltext_by_year[year_key],
            ensure_ascii=False,
            separators=(",", ":"),
        ).replace("</", "<\\/")
        chunk_js = (
            "window.__FT_DATA__=window.__FT_DATA__||{};"
            f"Object.assign(window.__FT_DATA__,{chunk_json});\n"
        )
        (data_dir / chunk_filename).write_text(chunk_js, encoding="utf-8")
        ft_chunk_manifest[year_key] = f"data/{chunk_filename}"

    # Chronological order for prev/next navigation
    chrono_records = sorted(
        site_records,
        key=lambda r: (r.ep_num if r.ep_num is not None else 999999.0, r.published, r.slug),
    )
    transcribed_chrono = [r for r in chrono_records if r.has_transcript]
    for idx, rec in enumerate(transcribed_chrono):
        prev_ep = transcribed_chrono[idx - 1] if idx > 0 else None
        next_ep = transcribed_chrono[idx + 1] if idx + 1 < len(transcribed_chrono) else None
        report_html, paragraphs = episode_pages_payload[rec.slug]
        page_html = _render_episode_html(rec, report_html, paragraphs, prev_ep, next_ep)
        (episodes_dir / f"{rec.slug}.html").write_text(page_html, encoding="utf-8")

    # Build index.html
    total_count = len(site_records)
    tx_count = sum(1 for r in site_records if r.has_transcript)
    report_count = sum(1 for r in site_records if r.has_report)
    total_hours = sum(parse_duration_seconds(r.duration) for r in site_records) / 3600.0
    years = sorted({r.year for r in site_records if r.year != "other"}, reverse=True)
    filter_chips = _select_top_filter_chips(site_records)

    index_items = [
        {
            "slug": r.slug,
            "title": r.title,
            "published": r.published,
            "year": r.year,
            "duration": r.duration,
            "ep_num": r.ep_num,
            "has_transcript": r.has_transcript,
            "has_report": r.has_report,
            "summary": r.summary,
            "tags": r.tags,
            "search_text": r.search_text,
        }
        for r in site_records
    ]
    index_json = json.dumps(index_items, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    ft_chunks_json = json.dumps(ft_chunk_manifest, ensure_ascii=False).replace("</", "<\\/")
    year_options = "\n".join(f'<option value="{y}">{y} 年</option>' for y in years)
    tag_chips = "\n".join(
        f'<button type="button" class="filter-chip" data-tag="{html.escape(t)}">{html.escape(t)}</button>'
        for t in filter_chips
    )

    index_html = f"""<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>《Gooaye 股癌》全集逐字稿與財經筆記資料庫</title>
  <link rel="stylesheet" href="assets/style.css">
</head>
<body>
  <header class="site-header">
    <div class="container header-inner">
      <span class="brand">《Gooaye 股癌》全集知識庫</span>
      <button type="button" id="theme-toggle" class="theme-btn">切換深色/淺色</button>
    </div>
  </header>

  <main class="container">
    <section class="hero">
      <h1>《Gooaye 股癌》逐字稿與財經重點整理</h1>
      <p>RTX 3090 高精度逐字稿＋AI 財經重點整理＋全集全文搜尋與時間軸文字索引</p>

      <div class="stats-grid">
        <div class="stat-card">
          <div class="stat-label">RSS 收錄集數</div>
          <div class="stat-value">{total_count} 集</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">已完成逐字稿</div>
          <div class="stat-value">{tx_count} 集</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">已完成重點報告</div>
          <div class="stat-value">{report_count} 集</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">全系列總時長</div>
          <div class="stat-value">{total_hours:.1f} 小時</div>
        </div>
      </div>
    </section>

    <section class="controls-panel">
      <div class="search-row">
        <input type="search" id="global-search" placeholder="全集全文搜尋（支援空白多詞，如：台積電 CoWoS、記憶體、申根區）...">
        <select id="status-filter">
          <option value="transcribed" selected>僅顯示已轉錄集數（{tx_count}）</option>
          <option value="report">僅顯示已有重點報告（{report_count}）</option>
          <option value="all">顯示全部集數（{total_count}）</option>
          <option value="pending">尚未轉錄集數（{total_count - tx_count}）</option>
        </select>
        <select id="year-filter">
          <option value="all">全部年份</option>
          {year_options}
        </select>
        <select id="sort-order">
          <option value="desc" selected>最新集數優先</option>
          <option value="asc">從 EP1 開始瀏覽</option>
        </select>
      </div>
      <p id="search-hint" class="search-hint">支援跨全集逐字稿與財經報告全文搜尋（輸入關鍵字自動載入年份全文索引，空白可分隔多詞）</p>
      <div class="chip-row">
        <button type="button" class="filter-chip active" data-tag="">全部主題</button>
        {tag_chips}
        <span id="result-info" style="margin-left:auto;color:var(--muted);font-size:0.85rem;"></span>
      </div>
    </section>

    <section id="episodes-grid" class="episodes-grid"></section>
    <div id="pagination-bar" class="pagination-bar"></div>
  </main>

  <script>
    window.__EP_INDEX__ = {index_json};
    window.__FT_CHUNKS__ = {ft_chunks_json};
  </script>
  <script src="assets/app.js"></script>
</body>
</html>
"""
    (site_dir / "index.html").write_text(index_html, encoding="utf-8")
    return site_dir


def serve_site(site_dir: Path = SITE_DIR, port: int = 8080) -> None:
    """Serve built static site locally over HTTP."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site_dir))
    with socketserver.ThreadingTCPServer(("127.0.0.1", port), handler) as httpd:
        print(f"網站預覽已啟動：http://127.0.0.1:{port}/ （按 Ctrl+C 關閉）")
        httpd.serve_forever()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.build_web",
        description="將逐字稿與財經分析報告編譯為支援全集全文搜尋的靜態網站（site/）",
    )
    parser.add_argument("--serve", action="store_true", help="建置完成後啟動本機預覽伺服器")
    parser.add_argument("--port", type=int, default=8080, help="預覽伺服器埠號（預設 8080）")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = build_site()
    print(f"[Build Web] 靜態網站與全集全文搜尋索引已產出：{out / 'index.html'}")
    if args.serve:
        serve_site(out, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
