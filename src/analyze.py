"""Automated Stage 4 financial analysis report generator (Gemini / Codex CLI / OpenAI)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import requests

from src.config import LOGS_DIR, REPORTS_DIR, TRANSCRIPTS_DIR
from src.fetch_rss import extract_episode_number
from src.transcribe import _atomic_write_text, group_segments_into_paragraphs

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_ANALYZE_TIMEOUT = 300
DEFAULT_ANALYZE_RETRIES = 4
_RETRYABLE_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}
_EP_EXACT_QUERY = re.compile(r"^(?:ep\s*)?(\d+(?:\.\d+)?)$", re.IGNORECASE)
_TS_TOKEN_RE = re.compile(r"\b(\d{1,3}):([0-5]\d)\b")
_BRACKETED_TS_GROUP_RE = re.compile(
    r"\[\s*(\d{1,3}:[0-5]\d(?:\s*(?:[-–—~～至]|[,，、/])\s*\[?\s*\d{1,3}:[0-5]\d\s*\]?)*)\s*\]"
)

SYSTEM_PROMPT = """你是一位專業的台美股財經分析編輯，正在整理台灣知名財經 Podcast《Gooaye 股癌》（主持人：謝孟恭）的逐字稿。
請嚴格遵守以下原則：
1. 只根據逐字稿實際出現的內容整理，不可捏造數字、股名或主持人未說過的結論。
2. 進行語意校對與同音字修正（例如「黃文勳/黃瑞勳」應理解為「黃仁勳」，「NAND 卸貨」應理解為「NAND 現貨」）。
3. 若遇到極可能是 ASR 誤聽的冷門公司名、代號或專有名詞且無法從上下文 100% 確定，請保留原詞並放入 review_terms 清單標註時間戳，供人工回聽確認；也請特別檢查附帶的低信心詞彙提示。
4. 所有觀點、個股邏輯與 QA 項目都必須附上準確的 [mm:ss] 時間戳。
5. 請使用台灣正體中文（繁體中文）與台灣財經慣用詞。

請輸出單一合法 JSON 物件，符合以下欄位結構（不要加上多餘前言或結語）：
{
  "one_liner": "一句話總結本集核心脈絡（40-90字）",
  "tags": ["3到6個精簡核心主題/族群標籤，如 輝達、台積電、記憶體、總經、部位管理"],
  "sections": [
    {
      "kind": "工商業配 | 生活閒聊 | 投資心法 | 正片開始 | 供應鏈拆解 | 族群輪動 | 美股焦點 | QA問答",
      "time_range": "[mm:ss] - [mm:ss]",
      "summary": "段落摘要",
      "note": "閱讀建議（例如：可快速略過 / 核心重點）"
    }
  ],
  "macro_views": [
    {
      "title": "總經/政策/大盤小標題",
      "time_range": "[mm:ss] - [mm:ss]",
      "summary": "詳細觀點整理"
    }
  ],
  "tickers_and_sectors": [
    {
      "name": "標的或產業名稱",
      "logic": "提及脈絡與核心邏輯",
      "stance": "多空立場與風險提示（例如：中性偏多 / 偏空減碼 / 觀望）",
      "timestamps": "[mm:ss]"
    }
  ],
  "qa_items": [
    {
      "topic": "聽眾提問標題（含聽眾暱稱）",
      "time_range": "[mm:ss] - [mm:ss]",
      "summary": "提問核心與主持人回覆重點"
    }
  ],
  "review_terms": [
    {
      "timestamp": "[mm:ss]",
      "raw_term": "逐字稿原詞",
      "suspected_term": "推測正確詞彙或待確認",
      "note": "複核說明"
    }
  ]
}"""

GEMINI_SAFETY_SETTINGS = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]


def escape_md_table_cell(value: Any) -> str:
    """Escape pipe characters and collapse newlines so Markdown tables stay intact."""
    text = str(value if value is not None else "").strip()
    text = re.sub(r"\r?\n+", " ", text)
    # Escape unescaped pipes without double-escaping already-escaped ones
    text = re.sub(r"(?<!\\)\|", r"\\|", text)
    return text


def normalize_bracketed_timestamps(value: Any) -> str:
    """Ensure all mm:ss timestamps are cleanly wrapped in [mm:ss] without malformed nested brackets."""
    text = str(value if value is not None else "").strip()
    if not text:
        return ""
    text = _BRACKETED_TS_GROUP_RE.sub(
        lambda m: m.group(1).replace("[", "").replace("]", ""),
        text,
    )
    text = re.sub(r"\[\s*(\d{1,3}:[0-5]\d)\s*\]", r"\1", text)
    text = _TS_TOKEN_RE.sub(lambda m: f"[{int(m.group(1)):02d}:{m.group(2)}]", text)
    text = re.sub(r"\]\s*[-–—~～至]\s*\[", "] - [", text)
    text = re.sub(r"\]\s*[,，、/]\s*\[", "], [", text)
    return text


def build_transcript_prompt_text(transcript_payload: dict[str, Any]) -> str:
    """Format transcript JSON into compact timestamped paragraphs for LLM analysis."""
    paragraphs = group_segments_into_paragraphs(transcript_payload.get("segments", []))
    parts = [
        f"集數標題：{transcript_payload.get('title', '')}",
        f"發布日期：{transcript_payload.get('published', '')}",
        f"節目時長：{transcript_payload.get('duration', '')}",
    ]

    watch_terms = transcript_payload.get("context_watch_terms", [])
    if watch_terms:
        parts.append("\n語意校對參考詞表：")
        for w in watch_terms:
            parts.append(
                f"- {w.get('suspect', '')} -> {w.get('candidate', '')}: {w.get('note', '')}"
            )

    low_conf = transcript_payload.get("low_confidence_segments", [])
    if low_conf:
        # Prioritize segments with the lowest word probabilities or logprobs (cap to top 30)
        ranked = sorted(
            low_conf,
            key=lambda s: (
                float(s.get("min_word_prob", 1.0)),
                float(s.get("avg_logprob", 0.0)),
            ),
        )[:30]
        parts.append("\nASR 低信心片段提示（請留意可能的同音誤辨與專有名詞）：")
        for item in ranked:
            words_desc = ""
            if item.get("low_confidence_words"):
                words_desc = " [低信心詞: " + ", ".join(
                    f"{w['word']}({w['prob']})" for w in item["low_confidence_words"][:5]
                ) + "]"
            parts.append(f"- [{item.get('timestamp', '00:00')}] {item.get('text', '')}{words_desc}")

    parts.append("\n逐字稿內容：")
    parts.extend(f"[{p['timestamp']}] {p['text']}" for p in paragraphs)
    return "\n".join(parts)


def _strip_json_fences(raw_text: str) -> str:
    """Extract JSON string from optional markdown code fences or surrounding prose."""
    cleaned = raw_text.strip()
    match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if match:
        return match.group(1)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _should_retry(exc: Exception) -> bool:
    if isinstance(exc, requests.HTTPError):
        resp = exc.response
        return resp is not None and resp.status_code in _RETRYABLE_STATUS_CODES
    return isinstance(exc, (requests.RequestException, json.JSONDecodeError, TimeoutError))


def call_gemini_json(
    prompt_text: str,
    api_key: str,
    model: str,
    timeout: int = DEFAULT_ANALYZE_TIMEOUT,
    retries: int = DEFAULT_ANALYZE_RETRIES,
) -> dict[str, Any]:
    """Call Gemini generateContent REST API using header auth, safety settings, and retries."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
        "safetySettings": GEMINI_SAFETY_SETTINGS,
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                feedback = data.get("promptFeedback") or data
                raise RuntimeError(f"Gemini 未回傳任何候選結果：{feedback}")
            cand = candidates[0]
            finish_reason = cand.get("finishReason", "")
            parts = (cand.get("content") or {}).get("parts") or []
            text_chunks = [p["text"] for p in parts if isinstance(p, dict) and p.get("text")]
            if not text_chunks:
                raise RuntimeError(f"Gemini 回傳空內容 (finishReason={finish_reason})")
            parsed = json.loads(_strip_json_fences("\n".join(text_chunks)))
            if not isinstance(parsed, dict):
                raise json.JSONDecodeError("Expected JSON object", str(parsed), 0)
            return parsed
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max(1, retries) or not _should_retry(exc):
                raise
            time.sleep(min(2 ** (attempt + 1), 30))
    raise last_exc  # pragma: no cover


def call_openai_compatible_json(
    prompt_text: str,
    api_key: str,
    model: str,
    base_url: str,
    timeout: int = DEFAULT_ANALYZE_TIMEOUT,
    retries: int = DEFAULT_ANALYZE_RETRIES,
) -> dict[str, Any]:
    """Call an OpenAI-compatible chat completions endpoint with retries and parse JSON."""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text},
        ],
    }
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            parsed = json.loads(_strip_json_fences(content))
            if not isinstance(parsed, dict):
                raise json.JSONDecodeError("Expected JSON object", str(parsed), 0)
            return parsed
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max(1, retries) or not _should_retry(exc):
                raise
            time.sleep(min(2 ** (attempt + 1), 30))
    raise last_exc  # pragma: no cover


def call_codex_cli_json(
    prompt_text: str,
    model: str | None = None,
    codex_bin: str | None = None,
    timeout: int = DEFAULT_ANALYZE_TIMEOUT,
    retries: int = 2,
) -> dict[str, Any]:
    """Run local `codex exec` non-interactively and parse JSON from the final message."""
    binary = codex_bin or shutil.which("codex") or str(Path.home() / ".local/bin/codex")
    if not Path(binary).exists():
        raise RuntimeError(f"找不到 codex CLI：{binary}")

    combined_prompt = f"{SYSTEM_PROMPT}\n\n---\n\n{prompt_text}\n"
    last_exc: Exception | None = None

    for attempt in range(max(1, retries)):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            out_file = Path(tmp.name)
        try:
            cmd = [
                binary,
                "exec",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "-o",
                str(out_file),
            ]
            if model:
                cmd.extend(["-m", model])
            cmd.append("-")

            proc = subprocess.run(
                cmd,
                input=combined_prompt,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"codex exec 失敗 (exit={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
                )
            raw_out = out_file.read_text(encoding="utf-8").strip() if out_file.exists() else ""
            if not raw_out:
                raw_out = proc.stdout.strip()
            parsed = json.loads(_strip_json_fences(raw_out))
            if not isinstance(parsed, dict):
                raise json.JSONDecodeError("Expected JSON object", raw_out, 0)
            return parsed
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max(1, retries):
                raise
            time.sleep(2 ** (attempt + 1))
        finally:
            out_file.unlink(missing_ok=True)
    raise last_exc  # pragma: no cover


def render_report_markdown(
    transcript_payload: dict[str, Any],
    analysis: dict[str, Any],
) -> str:
    """Render structured analysis dictionary into Markdown matching Stage 4 spec."""
    title = transcript_payload.get("title", transcript_payload.get("slug", ""))
    slug = transcript_payload.get("slug", "")
    published = transcript_payload.get("published", "")
    duration = transcript_payload.get("duration", "")
    model = transcript_payload.get("model", "")

    lines: list[str] = [
        f"# 《Gooaye 股癌》{title} 財經分析與重點整理報告",
        "",
        "> **一句話總結**",
        f"> {str(analysis.get('one_liner', '')).strip()}",
        "",
    ]

    tags = analysis.get("tags") or []
    if tags:
        lines.append("**主題標籤**：" + " ".join(f"`{str(t).strip()}`" for t in tags if str(t).strip()))
        lines.append("")

    lines.extend(
        [
            "## 1. 單集基本資訊",
            "",
            "| 項目 | 內容 |",
            "| :--- | :--- |",
            f"| **集數標題** | {escape_md_table_cell(title)} |",
            f"| **發布日期** | {escape_md_table_cell(published)} |",
            f"| **節目時長** | {escape_md_table_cell(duration)} |",
            f"| **逐字稿檔案** | [{slug}.md](../transcripts/{slug}.md) |",
            f"| **轉錄模型** | `{escape_md_table_cell(model)}` |",
            "",
            "---",
            "",
            "## 2. 節目結構分段索引",
            "",
            "| 段落類型 | 時間區間 | 重點摘要 | 備註 |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for sec in analysis.get("sections", []):
        lines.append(
            f"| {escape_md_table_cell(sec.get('kind', ''))} "
            f"| {escape_md_table_cell(normalize_bracketed_timestamps(sec.get('time_range', '')))} "
            f"| {escape_md_table_cell(sec.get('summary', ''))} "
            f"| {escape_md_table_cell(sec.get('note', ''))} |"
        )

    lines.extend(["", "---", "", "## 3. 總經、政策與大盤觀點", ""])
    for mv in analysis.get("macro_views", []):
        lines.append(
            f"- **{str(mv.get('title', '')).strip()}** {normalize_bracketed_timestamps(mv.get('time_range', ''))}："
            f"{str(mv.get('summary', '')).strip()}"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. 個股、產業與供應鏈拆解表",
            "",
            "| 標的 / 產業 | 提及脈絡與核心邏輯 | 多空立場 / 風險提示 | 時間戳 |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for item in analysis.get("tickers_and_sectors", []):
        lines.append(
            f"| {escape_md_table_cell(item.get('name', ''))} "
            f"| {escape_md_table_cell(item.get('logic', ''))} "
            f"| {escape_md_table_cell(item.get('stance', ''))} "
            f"| {escape_md_table_cell(normalize_bracketed_timestamps(item.get('timestamps', '')))} |"
        )

    lines.extend(["", "---", "", "## 5. QA 聽眾問答重點", ""])
    qa_items = analysis.get("qa_items", [])
    if qa_items:
        for idx, qa in enumerate(qa_items, start=1):
            lines.append(
                f"{idx}. **{str(qa.get('topic', '')).strip()}** "
                f"{normalize_bracketed_timestamps(qa.get('time_range', ''))}"
            )
            lines.append(f"   - {str(qa.get('summary', '')).strip()}")
    else:
        lines.append("- 本集無聽眾 QA 問答環節。")

    review_terms = analysis.get("review_terms", [])
    lines.extend(["", "---", "", "## 6. 語音辨識待複核清單", ""])
    if review_terms:
        lines.extend(
            [
                "| 時間戳 | 逐字稿原文 | 推測正確詞彙 / 意義 | 複核說明 |",
                "| :--- | :--- | :--- | :--- |",
            ]
        )
        for rt in review_terms:
            lines.append(
                f"| {escape_md_table_cell(normalize_bracketed_timestamps(rt.get('timestamp', '')))} "
                f"| {escape_md_table_cell(rt.get('raw_term', ''))} "
                f"| {escape_md_table_cell(rt.get('suspected_term', ''))} "
                f"| {escape_md_table_cell(rt.get('note', ''))} |"
            )
    else:
        lines.append("- 本集無特別標註之疑難同音誤辨項目。")

    lines.append("")
    return "\n".join(lines)


def _existing_report_valid(md_out: Path, json_out: Path) -> bool:
    """Return True if an existing report is present and valid."""
    if not md_out.exists() or md_out.stat().st_size == 0:
        return False
    if json_out.exists():
        try:
            data = json.loads(json_out.read_text(encoding="utf-8"))
            return isinstance(data, dict) and bool(data.get("one_liner"))
        except (json.JSONDecodeError, OSError):
            return False
    return True


def analyze_transcript_file(
    json_path: Path,
    reports_dir: Path = REPORTS_DIR,
    provider: str = "auto",
    model: str | None = None,
    base_url: str | None = None,
    timeout: int = DEFAULT_ANALYZE_TIMEOUT,
    force: bool = False,
) -> tuple[Path, Path, bool]:
    """Generate structured JSON + Markdown financial analysis for one transcript."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    slug = json_path.stem
    md_out = reports_dir / f"{slug}_report.md"
    json_out = reports_dir / f"{slug}_report.json"

    if not force and _existing_report_valid(md_out, json_out):
        return md_out, json_out, True

    transcript_payload = json.loads(json_path.read_text(encoding="utf-8"))
    prompt_text = build_transcript_prompt_text(transcript_payload)

    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")
    has_codex = bool(shutil.which("codex") or (Path.home() / ".local/bin/codex").exists())

    chosen = provider
    if chosen == "auto":
        if gemini_key:
            chosen = "gemini"
        elif openai_key:
            chosen = "openai"
        elif has_codex:
            chosen = "codex"
        else:
            raise RuntimeError(
                "未偵測到 GEMINI_API_KEY / GOOGLE_API_KEY、OPENAI_API_KEY 或本機 codex CLI。"
                "請設定環境變數或指定 --provider。"
            )

    if chosen == "gemini":
        if not gemini_key:
            raise RuntimeError("使用 gemini provider 需要設定 GEMINI_API_KEY 或 GOOGLE_API_KEY")
        analysis = call_gemini_json(
            prompt_text,
            api_key=gemini_key,
            model=model or DEFAULT_GEMINI_MODEL,
            timeout=timeout,
        )
    elif chosen == "openai":
        api_key = openai_key or "local-no-key"
        analysis = call_openai_compatible_json(
            prompt_text,
            api_key=api_key,
            model=model or DEFAULT_OPENAI_MODEL,
            base_url=base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            timeout=timeout,
        )
    elif chosen == "codex":
        analysis = call_codex_cli_json(
            prompt_text,
            model=model,
            timeout=timeout,
        )
    else:
        raise ValueError(f"Unsupported provider: {chosen}")

    _atomic_write_text(
        json_out,
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n",
    )
    md_content = render_report_markdown(transcript_payload, analysis)
    _atomic_write_text(md_out, md_content)
    return md_out, json_out, False


def _sort_transcripts_chronologically(paths: list[Path]) -> list[Path]:
    """Sort transcript JSON paths by EP number ascending."""
    def sort_key(p: Path) -> tuple[float, str]:
        ep_num = extract_episode_number(p.stem.replace("_", " "))
        return (ep_num if ep_num is not None else 999999.0, p.name)

    return sorted(paths, key=sort_key)


def filter_transcript_paths(paths: list[Path], keyword: str) -> list[Path]:
    """Match transcript paths using exact EP number when numeric, else case-insensitive substring."""
    needle = keyword.strip().lower()
    if not needle:
        return []
    ep_query = _EP_EXACT_QUERY.match(needle)
    if ep_query:
        target_num = float(ep_query.group(1))
        exact = [
            p for p in paths if extract_episode_number(p.stem.replace("_", " ")) == target_num
        ]
        if exact:
            return exact
    return [p for p in paths if needle in p.stem.lower()]


def filter_transcript_paths_by_range(
    paths: list[Path],
    start_ep: float,
    end_ep: float,
) -> list[Path]:
    """Return transcript paths whose EP number falls in [start_ep, end_ep]."""
    low, high = min(start_ep, end_ep), max(start_ep, end_ep)
    matched: list[Path] = []
    for p in paths:
        num = extract_episode_number(p.stem.replace("_", " "))
        if num is not None and low <= num <= high:
            matched.append(p)
    return _sort_transcripts_chronologically(matched)


def _record_analyze_failure(slug: str, error: Exception, log_dir: Path = LOGS_DIR) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "analyze_failures.jsonl"
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "slug": slug,
        "error": repr(error),
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return log_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.analyze",
        description="批次為已轉錄逐字稿產出 Stage 4 財經分析報告（Gemini / Codex / OpenAI）",
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", action="store_true", help="分析所有尚未產出報告的逐字稿")
    target.add_argument("--ep", type=str, help="依精準集數編號或關鍵字（如 EP1 或 EP717）分析")
    target.add_argument(
        "--range",
        type=float,
        nargs=2,
        metavar=("START_EP", "END_EP"),
        help="依集數區間分析（例如 --range 1 100）",
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "openai", "codex"],
        default="auto",
        help="LLM 供應商（auto / gemini / openai / codex，預設自動偵測）",
    )
    parser.add_argument("--model", type=str, default=None, help="指定 LLM 模型名稱")
    parser.add_argument("--base-url", type=str, default=None, help="OpenAI 相容 API URL")
    parser.add_argument("--timeout", type=int, default=DEFAULT_ANALYZE_TIMEOUT, help="單集請求逾時秒數")
    parser.add_argument("--workers", type=int, default=4, help="並行請求數量（預設 4）")
    parser.add_argument("--force", action="store_true", help="覆寫已存在的報告")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    all_jsons = _sort_transcripts_chronologically(list(TRANSCRIPTS_DIR.glob("*.json")))
    if not all_jsons:
        print("找不到任何逐字稿 JSON，請先執行 src.pipeline。", file=sys.stderr)
        return 1

    if args.ep:
        targets = filter_transcript_paths(all_jsons, args.ep)
        if not targets:
            print(f"找不到符合 '{args.ep}' 的逐字稿。", file=sys.stderr)
            return 1
    elif args.range:
        targets = filter_transcript_paths_by_range(all_jsons, args.range[0], args.range[1])
        if not targets:
            print(f"找不到 EP{args.range[0]:g}～EP{args.range[1]:g} 區間內的逐字稿。", file=sys.stderr)
            return 1
    else:
        targets = all_jsons

    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        future_map = {
            pool.submit(
                analyze_transcript_file,
                path,
                REPORTS_DIR,
                args.provider,
                args.model,
                args.base_url,
                args.timeout,
                args.force,
            ): path
            for path in targets
        }
        for future in concurrent.futures.as_completed(future_map):
            src_path = future_map[future]
            try:
                md_out, _, skipped = future.result()
                status = "Skip" if skipped else "Done"
                print(f"[{status}] {src_path.stem} -> {md_out}")
            except Exception as exc:
                failures += 1
                _record_analyze_failure(src_path.stem, exc)
                print(f"[Error] {src_path.stem}: {exc}", file=sys.stderr)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
