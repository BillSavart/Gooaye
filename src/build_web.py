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
from src.fetch_rss import Episode, extract_episode_number, load_episodes_manifest
from src.transcribe import group_segments_into_paragraphs

_TS_PATTERN = re.compile(
    r"\[(\d{1,3}:[0-5]\d(?:\s*(?:[-–—~～至]|[,，、/])\s*\d{1,3}:[0-5]\d)*)\]"
)
_TS_SINGLE_RE = re.compile(r"(\d{1,3}):([0-5]\d)")
_TS_RANGE_SEP_RE = re.compile(r"\s*[-–—~～至]\s*")
_TS_LIST_SEP_RE = re.compile(r"\s*[,，、/]\s*")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")
SITE_NAME = "股癌逐字稿&筆記"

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
    """Render individual timestamps, ranges, and lists in brackets as transcript jump buttons."""
    def button(mm: str, ss: str) -> str:
        secs = timestamp_to_seconds(mm, ss)
        label = f"{int(mm):02d}:{ss}"
        return (
            f'<button type="button" class="ts-btn" data-jump-sec="{secs}" '
            f'title="跳至逐字稿 {label} 附近">{label}</button>'
        )

    def replace(match: re.Match[str]) -> str:
        inner = match.group(1)
        rendered = _TS_RANGE_SEP_RE.sub(" – ", inner)
        rendered = _TS_LIST_SEP_RE.sub(", ", rendered)
        return _TS_SINGLE_RE.sub(lambda m: button(m.group(1), m.group(2)), rendered)

    return _TS_PATTERN.sub(replace, escaped_html)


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
            table_html = ['<div class="table-wrap" tabindex="0" aria-label="報告表格"><table><thead><tr>']
            for h_cell in headers:
                table_html.append(f'<th scope="col">{render_inline_markdown(h_cell)}</th>')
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


def _render_header(home_href: str) -> str:
    return f"""<a class="skip-link" href="#main-content">跳至主內容</a>
  <header class="site-header">
    <div class="container header-inner">
      <a class="brand" href="{home_href}">
        <span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i></span>
        {html.escape(SITE_NAME)}
      </a>
      <button type="button" id="theme-toggle" class="theme-btn">
        <span class="theme-icon" aria-hidden="true"></span><span class="theme-label">深色模式</span>
      </button>
    </div>
  </header>
  <button type="button" id="back-to-top" class="back-to-top" hidden>
    <span aria-hidden="true">↑</span> 回到頂端
  </button>"""


def _render_episode_html(
    ep: SiteEpisode,
    report_html: str,
    paragraphs: list[dict[str, str]],
    prev_ep: SiteEpisode | None,
    next_ep: SiteEpisode | None,
) -> str:
    """Render a standalone episode detail HTML page."""
    nav_prev = (
        f'<a class="nav-btn" href="{quote(prev_ep.slug)}.html">'
        f'<span>← 上一集</span><strong>{html.escape(prev_ep.title)}</strong></a>'
        if prev_ep and prev_ep.has_transcript
        else '<span class="nav-btn disabled"><span>上一集</span>已是最早集數</span>'
    )
    nav_next = (
        f'<a class="nav-btn" href="{quote(next_ep.slug)}.html">'
        f'<span>下一集 →</span><strong>{html.escape(next_ep.title)}</strong></a>'
        if next_ep and next_ep.has_transcript
        else '<span class="nav-btn disabled"><span>下一集</span>已是最新收錄</span>'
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
    else:
        report_section = (
            '<div class="empty-callout">'
            '<p>這集的財經報告尚未收錄。</p>'
            '<button type="button" class="inline-tab-link" data-switch-tab="transcript">閱讀逐字稿</button>'
            "</div>"
        )

    has_report = bool(report_html)
    default_report_active = " active" if has_report else ""
    default_tx_active = "" if has_report else " active"

    return f"""<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(ep.title)} — {html.escape(SITE_NAME)}</title>
  <link rel="stylesheet" href="../assets/style.css">
</head>
<body>
  {_render_header('../index.html')}

  <main class="container episode-page" id="main-content" tabindex="-1">
    <section class="ep-hero">
      <div class="ep-meta">
        <time datetime="{html.escape(ep.published)}">{html.escape(ep.published)}</time>
        <span>{html.escape(ep.duration)}</span>
        <span class="badge {'badge-report' if has_report else 'badge-tx'}">{'已有分析報告' if has_report else '逐字稿'}</span>
      </div>
      <h1>{html.escape(ep.title)}</h1>
      <div class="tag-row">{tags_html}</div>
    </section>

    <div class="tabs" role="group" aria-label="閱讀模式">
      <button type="button" class="tab-btn{default_report_active}" id="show-report" data-tab="report"
        aria-controls="tab-report" aria-pressed="{str(has_report).lower()}">財經報告</button>
      <button type="button" class="tab-btn{default_tx_active}" id="show-transcript" data-tab="transcript"
        aria-controls="tab-transcript" aria-pressed="{str(not has_report).lower()}">逐字稿 <span>{len(paragraphs)} 段</span></button>
    </div>

    <section id="tab-report" class="tab-panel{default_report_active}" aria-labelledby="show-report">
      <div class="report-layout">
        <nav class="report-outline" aria-label="報告目錄" hidden>
          <p>報告目錄</p>
          <ul></ul>
        </nav>
        <article class="reader-panel report-body">
          {report_section}
        </article>
      </div>
    </section>

    <section id="tab-transcript" class="tab-panel reader-panel transcript-panel{default_tx_active}"
      aria-labelledby="show-transcript">
      <div class="tx-filter-bar">
        <div class="search-field">
          <span class="search-icon" aria-hidden="true"></span>
          <input type="search" id="tx-search" aria-label="搜尋本集逐字稿" placeholder="搜尋本集逐字稿">
        </div>
        <span id="tx-match-count" role="status"></span>
      </div>
      <div class="transcript-body">
        {transcript_html}
      </div>
    </section>

    <nav class="ep-nav" aria-label="切換集數">
      {nav_prev}
      {nav_next}
    </nav>
  </main>

  <script src="../assets/app.js"></script>
</body>
</html>
"""


def _write_static_assets(assets_dir: Path) -> None:
    """Copy the shared browser assets into the static site."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    source_dir = Path(__file__).with_name("web_assets")
    for name in ("style.css", "app.js"):
        (assets_dir / name).write_bytes((source_dir / name).read_bytes())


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
    chip_by_tag = {
        tag: (
            f'<button type="button" class="filter-chip" aria-pressed="false" '
            f'data-tag="{html.escape(tag)}">{html.escape(tag)}</button>'
        )
        for tag in filter_chips
    }
    tag_chips = "\n".join(chip for tag, chip in chip_by_tag.items() if tag in CURATED_TOPIC_ORDER)
    extra_chips = "\n".join(chip for tag, chip in chip_by_tag.items() if tag not in CURATED_TOPIC_ORDER)
    more_topics = (
        '<details class="more-topics"><summary>更多主題</summary>'
        f'<div class="chip-row">{extra_chips}</div></details>'
        if extra_chips
        else ""
    )

    index_html = f"""<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(SITE_NAME)}</title>
  <link rel="stylesheet" href="assets/style.css">
</head>
<body>
  {_render_header('index.html')}

  <main class="container home-page" id="main-content" tabindex="-1">
    <section class="hero" aria-labelledby="search-heading">
      <p class="hero-source">《股癌》節目資料庫</p>
      <h1 id="search-heading">搜尋逐字稿與報告</h1>
      <div class="search-field" role="search">
        <span class="search-icon" aria-hidden="true"></span>
        <input type="search" id="global-search" aria-label="搜尋逐字稿與報告" aria-describedby="search-hint"
          placeholder="搜尋標的、主題或集數">
      </div>
      <p class="search-hint">
        <span id="search-hint" role="status">以空白分隔多個關鍵字，例如「台積電 CoWoS」。</span>
        <button type="button" id="retry-search" class="search-retry" hidden>重試載入</button>
      </p>
    </section>

    <section class="library" id="episodes" aria-labelledby="library-heading">
      <div class="library-header">
        <div class="library-title">
          <h2 id="library-heading">集數列表</h2>
          <span id="result-info" class="result-info" role="status"></span>
        </div>
        <div class="library-filters" role="group" aria-label="集數篩選與排序">
          <select id="year-filter" aria-label="年份">
            <option value="all">全部年份</option>
            {year_options}
          </select>
          <select id="sort-order" aria-label="排序">
            <option value="desc" selected>最新優先</option>
            <option value="asc">最早優先</option>
          </select>
        </div>
      </div>
      <div class="topic-filters" role="group" aria-label="依主題篩選">
        <div class="chip-row primary-topics">
          <button type="button" class="filter-chip active" data-tag="" aria-pressed="true">全部主題</button>
          {tag_chips}
        </div>
        {more_topics}
      </div>
      <div id="episodes-grid" class="episodes-grid"></div>
      <div id="list-end" aria-hidden="true" hidden></div>
    </section>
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
