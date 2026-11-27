"""Static website generator for browsing and searching all Gooaye transcripts & reports."""

from __future__ import annotations

import argparse
import functools
import html
import http.server
import json
import re
import socketserver
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from src.config import MANIFEST_PATH, REPORTS_DIR, SITE_DIR, TRANSCRIPTS_DIR
from src.fetch_rss import Episode, extract_episode_number, load_episodes_manifest, parse_duration_seconds
from src.transcribe import group_segments_into_paragraphs

_TS_PATTERN = re.compile(r"\[(\d{2,3}):(\d{2})\]")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")

TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "輝達 / AI": ("輝達", "NVIDIA", "黃仁勳", "xAI", "OpenAI", "AI"),
    "台積電 / 半導體": ("台積電", "CoWoS", "半導體", "晶圓", "設備"),
    "記憶體": ("記憶體", "DRAM", "NAND", "HBM"),
    "總經 / 政策": ("聯準會", "Fed", "CPI", "PCE", "BIS", "關稅", "VIX", "槓桿"),
    "網通 / 散熱 / 光通訊": ("光通訊", "矽光子", "散熱", "CCL", "伺服器"),
    "衛星 / 機器人 / 資安": ("衛星", "SpaceX", "Tesla", "機器人", "資安"),
    "投資心法": ("縮圈", "部位", "風控", "價值", "本益比"),
}


@dataclass(frozen=True)
class SiteEpisode:
    """Merged metadata, transcript, and report record for one episode."""

    slug: str
    title: str
    published: str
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


def inject_timestamp_buttons(escaped_html: str) -> str:
    """Replace [mm:ss] markers with interactive audio-seek buttons."""
    def _repl(match: re.Match[str]) -> str:
        mm, ss = match.group(1), match.group(2)
        secs = timestamp_to_seconds(mm, ss)
        return (
            f'<button type="button" class="ts-btn" data-seek="{secs}" '
            f'title="跳轉音檔至 {mm}:{ss}">▶ {mm}:{ss}</button>'
        )

    return _TS_PATTERN.sub(_repl, escaped_html)


def render_inline_markdown(text: str) -> str:
    """Escape HTML and render bold, inline code, links, and timestamp seek buttons."""
    escaped = html.escape(text, quote=True)
    escaped = _LINK_RE.sub(
        r'<a href="\2" target="_blank" rel="noopener noreferrer">\1</a>',
        escaped,
    )
    escaped = _INLINE_CODE_RE.sub(r"<code>\1</code>", escaped)
    escaped = _BOLD_RE.sub(r"<strong>\1</strong>", escaped)
    return inject_timestamp_buttons(escaped)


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
                # Page hero already displays the episode title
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
        if stripped.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]:
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2  # skip header and separator
            rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                row_cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(row_cells)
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


def infer_topic_tags(text: str, explicit_tags: list[str] | None = None) -> list[str]:
    """Infer topic tags from report/transcript text plus any explicit tags."""
    tags: list[str] = list(explicit_tags or [])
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
        f'<a class="nav-btn" href="{html.escape(prev_ep.slug)}.html">← {html.escape(prev_ep.title)}</a>'
        if prev_ep and prev_ep.has_transcript
        else '<span class="nav-btn disabled">已是最早集數</span>'
    )
    nav_next = (
        f'<a class="nav-btn" href="{html.escape(next_ep.slug)}.html">{html.escape(next_ep.title)} →</a>'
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
            f'<p class="tx-para" data-ts="{html.escape(ts)}">'
            f'<button type="button" class="ts-btn" data-seek="{secs}">▶ {html.escape(ts)}</button> '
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

    audio_block = ""
    if ep.audio_url:
        audio_block = f"""
        <div class="audio-bar">
          <div class="audio-bar-top">
            <span class="audio-label">原音重現（SoundOn 串流，免佔本機空間）</span>
            <div class="speed-group" aria-label="播放倍速">
              <button type="button" class="speed-btn active" data-rate="1">1.0x</button>
              <button type="button" class="speed-btn" data-rate="1.25">1.25x</button>
              <button type="button" class="speed-btn" data-rate="1.5">1.5x</button>
              <button type="button" class="speed-btn" data-rate="2">2.0x</button>
            </div>
          </div>
          <audio id="ep-audio" controls preload="none" src="{html.escape(ep.audio_url)}"></audio>
        </div>
        """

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
      {audio_block}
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
        <input type="search" id="tx-search" placeholder="在此集逐字稿內搜尋關鍵字（例如：台積電、記憶體、CoWoS）...">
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
    """Write CSS and JS assets for the static site."""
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
.theme-btn, .speed-btn, .tab-btn, .ts-btn, .filter-chip {
  cursor: pointer; border: 1px solid var(--border);
  background: var(--surface-2); color: var(--text);
  border-radius: 8px; padding: 5px 11px; font-size: 0.86rem;
}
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
.chip-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.filter-chip.active, .tab-btn.active, .speed-btn.active {
  background: var(--accent-soft); border-color: var(--accent); color: var(--accent); font-weight: 600;
}
.episodes-grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
  gap: 14px; padding-bottom: 48px;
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
.ts-btn {
  display: inline-flex; align-items: center; gap: 3px;
  padding: 2px 7px; font-size: 0.8rem; font-family: ui-monospace, monospace;
  color: var(--accent); background: var(--accent-soft); border-color: transparent;
}
.ts-btn:hover { border-color: var(--accent); }
.tx-filter-bar { display: flex; gap: 10px; align-items: center; margin-bottom: 16px; flex-wrap: wrap; }
.tx-filter-bar input { flex: 1; min-width: 240px; }
.tx-para { margin: 0 0 16px; }
.tx-para.hidden { display: none; }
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

  // Episode page: tabs, audio seek, speed, transcript filter
  const audio = document.getElementById("ep-audio");
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
    });
  });

  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!audio) return;
      audio.playbackRate = parseFloat(btn.dataset.rate || "1");
      document.querySelectorAll(".speed-btn").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  document.addEventListener("click", (e) => {
    const btn = e.target.closest(".ts-btn");
    if (!btn || !audio) return;
    const sec = parseFloat(btn.dataset.seek || "0");
    if (Number.isFinite(sec)) {
      audio.currentTime = sec;
      audio.play().catch(() => {});
    }
  });

  const txSearch = document.getElementById("tx-search");
  const txCount = document.getElementById("tx-match-count");
  if (txSearch) {
    const paras = Array.from(document.querySelectorAll(".tx-para"));
    paras.forEach((p) => {
      const span = p.querySelector(".tx-text");
      if (span) span.dataset.raw = span.textContent || "";
    });
    txSearch.addEventListener("input", () => {
      const q = txSearch.value.trim();
      const qLower = q.toLowerCase();
      let hits = 0;
      paras.forEach((p) => {
        const span = p.querySelector(".tx-text");
        if (!span) return;
        const raw = span.dataset.raw || "";
        if (!q) {
          p.classList.remove("hidden");
          span.textContent = raw;
          return;
        }
        const idx = raw.toLowerCase().indexOf(qLower);
        if (idx === -1) {
          p.classList.add("hidden");
          span.textContent = raw;
        } else {
          p.classList.remove("hidden");
          hits += 1;
          const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
          const re = new RegExp(q.replace(/[.*+?^${}()|[\\]\\\\]/g, "\\\\$&"), "gi");
          span.innerHTML = esc(raw).replace(re, (m) => `<mark>${m}</mark>`);
        }
      });
      if (txCount) txCount.textContent = q ? `符合 ${hits} 個段落` : "";
    });
  }

  // Index page: live filtering & search
  const grid = document.getElementById("episodes-grid");
  if (grid && window.__EP_INDEX__) {
    const allItems = window.__EP_INDEX__;
    const searchInput = document.getElementById("global-search");
    const statusFilter = document.getElementById("status-filter");
    const yearFilter = document.getElementById("year-filter");
    const sortSelect = document.getElementById("sort-order");
    const resultInfo = document.getElementById("result-info");
    let activeTag = "";

    document.querySelectorAll(".filter-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        activeTag = chip.dataset.tag || "";
        document.querySelectorAll(".filter-chip").forEach((c) => c.classList.toggle("active", c === chip));
        render();
      });
    });

    function esc(s) {
      return (s || "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
    }

    function render() {
      const q = (searchInput?.value || "").trim().toLowerCase();
      const status = statusFilter?.value || "transcribed";
      const year = yearFilter?.value || "all";
      const sortOrder = sortSelect?.value || "desc";

      let items = allItems.filter((item) => {
        if (status === "transcribed" && !item.has_transcript) return false;
        if (status === "report" && !item.has_report) return false;
        if (status === "pending" && item.has_transcript) return false;
        if (year !== "all" && !item.published.startsWith(year)) return false;
        if (activeTag && !(item.tags || []).includes(activeTag)) return false;
        if (q) {
          const hay = `${item.title} ${item.published} ${item.summary} ${(item.tags || []).join(" ")} ${item.search_text}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });

      items = items.slice().sort((a, b) => {
        const na = a.ep_num ?? -1;
        const nb = b.ep_num ?? -1;
        return sortOrder === "asc" ? na - nb : nb - na;
      });

      if (resultInfo) resultInfo.textContent = `顯示 ${items.length} / ${allItems.length} 集`;

      const displayItems = items.slice(0, 120);
      grid.innerHTML = displayItems.map((item) => {
        const badge = item.has_report
          ? '<span class="badge badge-report">逐字稿＋報告</span>'
          : item.has_transcript
            ? '<span class="badge badge-tx">已有逐字稿</span>'
            : '<span class="badge badge-wait">待轉錄</span>';
        const tagsHtml = (item.tags || []).map((t) => `<span class="tag">${esc(t)}</span>`).join("");
        const titleHtml = item.has_transcript
          ? `<a href="episodes/${encodeURIComponent(item.slug)}.html">${esc(item.title)}</a>`
          : `<span>${esc(item.title)}</span>`;
        return `
          <article class="ep-card ${item.has_transcript ? "" : "pending"}">
            <div class="ep-card-top">
              <span>${esc(item.published)} · ${esc(item.duration)}</span>
              ${badge}
            </div>
            <h2 class="ep-title">${titleHtml}</h2>
            ${item.summary ? `<p class="ep-summary">${esc(item.summary)}</p>` : ""}
            <div class="tag-row">${tagsHtml}</div>
          </article>
        `;
      }).join("");
    }

    [searchInput, statusFilter, yearFilter, sortSelect].forEach((el) => {
      if (el) el.addEventListener("input", render);
      if (el) el.addEventListener("change", render);
    });
    render();
  }
})();
""".strip()

    (assets_dir / "style.css").write_text(css + "\n", encoding="utf-8")
    (assets_dir / "app.js").write_text(js + "\n", encoding="utf-8")


def build_site(
    site_dir: Path = SITE_DIR,
    transcripts_dir: Path = TRANSCRIPTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    manifest_path: Path = MANIFEST_PATH,
) -> Path:
    """Build static HTML site and search index from transcripts, reports, and manifest."""
    site_dir.mkdir(parents=True, exist_ok=True)
    episodes_dir = site_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)
    _write_static_assets(site_dir / "assets")

    manifest_episodes = load_episodes_manifest(manifest_path)
    manifest_by_slug: dict[str, Episode] = {ep.slug: ep for ep in manifest_episodes}

    # Discover all transcribed JSONs (even if manifest isn't present or missing an entry)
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

    for slug in all_slugs:
        tx_data = transcript_by_slug.get(slug)
        mf_ep = manifest_by_slug.get(slug)

        title = (tx_data or {}).get("title") or (mf_ep.title if mf_ep else slug)
        published = (tx_data or {}).get("published") or (mf_ep.published if mf_ep else "")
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
            rj = json.loads(report_json_path.read_text(encoding="utf-8"))
            summary = rj.get("one_liner", "")
            explicit_tags = list(rj.get("tags") or [])
        if not summary and report_md:
            summary = extract_report_summary(report_md)

        paragraphs: list[dict[str, str]] = []
        full_tx_text = ""
        if tx_data:
            paragraphs = group_segments_into_paragraphs(tx_data.get("segments", []))
            full_tx_text = " ".join(p["text"] for p in paragraphs)
            if not summary and paragraphs:
                summary = paragraphs[0]["text"][:110] + ("…" if len(paragraphs[0]["text"]) > 110 else "")

        tags = infer_topic_tags(f"{title} {report_md} {full_tx_text[:2500]}", explicit_tags)
        search_snippet = f"{report_md} {full_tx_text}"[:2000] if (tx_data or has_report) else ""

        rec = SiteEpisode(
            slug=slug,
            title=title,
            published=published,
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
    years = sorted({r.published[:4] for r in site_records if len(r.published) >= 4}, reverse=True)
    all_tags: list[str] = []
    for r in site_records:
        for t in r.tags:
            if t not in all_tags:
                all_tags.append(t)

    index_items = [
        {
            "slug": r.slug,
            "title": r.title,
            "published": r.published,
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
    index_json = json.dumps(index_items, ensure_ascii=False).replace("</", "<\\/")
    year_options = "\n".join(f'<option value="{y}">{y} 年</option>' for y in years)
    tag_chips = "\n".join(
        f'<button type="button" class="filter-chip" data-tag="{html.escape(t)}">{html.escape(t)}</button>'
        for t in all_tags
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
      <span class="brand">《Gooaye 股癌》全集知識庫（方案 A）</span>
      <button type="button" id="theme-toggle" class="theme-btn">切換深色/淺色</button>
    </div>
  </header>

  <main class="container">
    <section class="hero">
      <h1>《Gooaye 股癌》逐字稿與財經重點整理</h1>
      <p>本機高精度轉錄＋AI 重點整理＋SoundOn 串流時間軸跳轉（免保留龐大 MP3）</p>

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
        <input type="search" id="global-search" placeholder="搜尋集數、個股、產業或重點關鍵字（如：EP1、台積電、記憶體、CoWoS）...">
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
      <div class="chip-row">
        <button type="button" class="filter-chip active" data-tag="">全部主題</button>
        {tag_chips}
        <span id="result-info" style="margin-left:auto;color:var(--muted);font-size:0.85rem;"></span>
      </div>
    </section>

    <section id="episodes-grid" class="episodes-grid"></section>
  </main>

  <script>window.__EP_INDEX__ = {index_json};</script>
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
        description="將逐字稿與財經分析報告編譯為可搜尋的靜態網站（site/）",
    )
    parser.add_argument("--serve", action="store_true", help="建置完成後啟動本機預覽伺服器")
    parser.add_argument("--port", type=int, default=8080, help="預覽伺服器埠號（預設 8080）")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = build_site()
    print(f"[Build Web] 靜態網站已產出：{out / 'index.html'}")
    if args.serve:
        serve_site(out, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
