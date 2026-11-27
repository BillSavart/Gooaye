"""Automated Stage 4 financial analysis report generator (Gemini / OpenAI-compatible)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import requests

from src.config import REPORTS_DIR, TRANSCRIPTS_DIR
from src.fetch_rss import extract_episode_number
from src.transcribe import group_segments_into_paragraphs

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"

SYSTEM_PROMPT = """你是一位專業的台美股財經分析編輯，正在整理台灣知名財經 Podcast《Gooaye 股癌》（主持人：謝孟恭）的逐字稿。
請嚴格遵守以下原則：
1. 只根據逐字稿實際出現的內容整理，不可捏造數字、股名或主持人未說過的結論。
2. 進行語意校對與同音字修正（例如「黃文勳/黃瑞勳」應理解為「黃仁勳」，「NAND 卸貨」應理解為「NAND 現貨」）。
3. 若遇到極可能是 ASR 誤聽的冷門公司名、代號或專有名詞且無法從上下文 100% 確定，請保留原詞並放入 review_terms 清單標註時間戳，供人工回聽確認。
4. 所有觀點、個股邏輯與 QA 項目都必須附上準確的 [mm:ss] 時間戳。
5. 請使用台灣正體中文（繁體中文）與台灣財經慣用詞。

請輸出單一合法 JSON 物件，符合以下欄位結構：
{
  "one_liner": "一句話總結本集核心脈絡（40-90字）",
  "tags": ["3到6個主題/族群/關鍵字標籤，如 AI、輝達、記憶體、部位管理"],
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


def build_transcript_prompt_text(transcript_payload: dict[str, Any]) -> str:
    """Format transcript JSON into compact timestamped paragraphs for LLM analysis."""
    paragraphs = group_segments_into_paragraphs(transcript_payload.get("segments", []))
    header = (
        f"集數標題：{transcript_payload.get('title', '')}\n"
        f"發布日期：{transcript_payload.get('published', '')}\n"
        f"節目時長：{transcript_payload.get('duration', '')}\n\n"
        "語意校對參考詞表：\n"
    )
    watch_lines = [
        f"- {w.get('suspect', '')} -> {w.get('candidate', '')}: {w.get('note', '')}"
        for w in transcript_payload.get("context_watch_terms", [])
    ]
    body_lines = [f"[{p['timestamp']}] {p['text']}" for p in paragraphs]
    return header + "\n".join(watch_lines) + "\n\n逐字稿內容：\n" + "\n\n".join(body_lines)


def _strip_json_fences(raw_text: str) -> str:
    """Extract JSON string from optional markdown code fences."""
    cleaned = raw_text.strip()
    match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if match:
        return match.group(1)
    return cleaned


def call_gemini_json(prompt_text: str, api_key: str, model: str) -> dict[str, Any]:
    """Call Gemini generateContent REST API and parse JSON response."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    resp = requests.post(url, params={"key": api_key}, json=payload, timeout=180)
    resp.raise_for_status()
    data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(_strip_json_fences(text))


def call_openai_compatible_json(
    prompt_text: str,
    api_key: str,
    model: str,
    base_url: str,
) -> dict[str, Any]:
    """Call an OpenAI-compatible chat completions endpoint and parse JSON."""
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
    resp = requests.post(endpoint, headers=headers, json=payload, timeout=180)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return json.loads(_strip_json_fences(content))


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
        f"> {analysis.get('one_liner', '')}",
        "",
    ]

    tags = analysis.get("tags") or []
    if tags:
        lines.append("**主題標籤**：" + " ".join(f"`{t}`" for t in tags))
        lines.append("")

    lines.extend(
        [
            "## 1. 單集基本資訊",
            "",
            "| 項目 | 內容 |",
            "| :--- | :--- |",
            f"| **集數標題** | {title} |",
            f"| **發布日期** | {published} |",
            f"| **節目時長** | {duration} |",
            f"| **逐字稿檔案** | [{slug}.md](../transcripts/{slug}.md) |",
            f"| **轉錄模型** | `{model}` |",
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
            f"| {sec.get('kind', '')} | {sec.get('time_range', '')} | "
            f"{sec.get('summary', '')} | {sec.get('note', '')} |"
        )

    lines.extend(["", "---", "", "## 3. 總經、政策與大盤觀點", ""])
    for mv in analysis.get("macro_views", []):
        lines.append(
            f"- **{mv.get('title', '')}** {mv.get('time_range', '')}：{mv.get('summary', '')}"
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
            f"| {item.get('name', '')} | {item.get('logic', '')} | "
            f"{item.get('stance', '')} | {item.get('timestamps', '')} |"
        )

    lines.extend(["", "---", "", "## 5. QA 聽眾問答重點", ""])
    for idx, qa in enumerate(analysis.get("qa_items", []), start=1):
        lines.append(f"{idx}. **{qa.get('topic', '')}** {qa.get('time_range', '')}")
        lines.append(f"   - {qa.get('summary', '')}")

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
                f"| {rt.get('timestamp', '')} | {rt.get('raw_term', '')} | "
                f"{rt.get('suspected_term', '')} | {rt.get('note', '')} |"
            )
    else:
        lines.append("- 本集無特別標註之疑難同音誤辨項目。")

    lines.append("")
    return "\n".join(lines)


def analyze_transcript_file(
    json_path: Path,
    reports_dir: Path = REPORTS_DIR,
    provider: str = "auto",
    model: str | None = None,
    base_url: str | None = None,
    force: bool = False,
) -> tuple[Path, Path, bool]:
    """Generate structured JSON + Markdown financial analysis for one transcript."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    slug = json_path.stem
    md_out = reports_dir / f"{slug}_report.md"
    json_out = reports_dir / f"{slug}_report.json"

    if md_out.exists() and not force:
        return md_out, json_out, True

    transcript_payload = json.loads(json_path.read_text(encoding="utf-8"))
    prompt_text = build_transcript_prompt_text(transcript_payload)

    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")

    chosen = provider
    if chosen == "auto":
        if gemini_key:
            chosen = "gemini"
        elif openai_key:
            chosen = "openai"
        else:
            raise RuntimeError(
                "未偵測到 GEMINI_API_KEY / GOOGLE_API_KEY 或 OPENAI_API_KEY。"
                "請設定環境變數後再執行 python -m src.analyze。"
            )

    if chosen == "gemini":
        if not gemini_key:
            raise RuntimeError("使用 gemini provider 需要設定 GEMINI_API_KEY 或 GOOGLE_API_KEY")
        analysis = call_gemini_json(
            prompt_text,
            api_key=gemini_key,
            model=model or DEFAULT_GEMINI_MODEL,
        )
    elif chosen == "openai":
        api_key = openai_key or "local-no-key"
        analysis = call_openai_compatible_json(
            prompt_text,
            api_key=api_key,
            model=model or DEFAULT_OPENAI_MODEL,
            base_url=base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
    else:
        raise ValueError(f"Unsupported provider: {chosen}")

    json_out.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    md_content = render_report_markdown(transcript_payload, analysis)
    md_out.write_text(md_content, encoding="utf-8")
    return md_out, json_out, False


def _sort_transcripts_chronologically(paths: list[Path]) -> list[Path]:
    """Sort transcript JSON paths by EP number ascending."""
    def sort_key(p: Path) -> tuple[float, str]:
        ep_num = extract_episode_number(p.stem.replace("_", " "))
        return (ep_num if ep_num is not None else 999999.0, p.name)

    return sorted(paths, key=sort_key)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.analyze",
        description="批次為已轉錄逐字稿產出 Stage 4 財經分析報告",
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", action="store_true", help="分析所有尚未產出報告的逐字稿")
    target.add_argument("--ep", type=str, help="依集數關鍵字（如 EP1 或 EP717）分析")
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "openai"],
        default="auto",
        help="LLM 供應商（預設依環境變數自動偵測）",
    )
    parser.add_argument("--model", type=str, default=None, help="指定 LLM 模型名稱")
    parser.add_argument("--base-url", type=str, default=None, help="OpenAI 相容 API URL")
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
        needle = args.ep.strip().lower()
        targets = [p for p in all_jsons if needle in p.stem.lower()]
        if not targets:
            print(f"找不到符合 '{args.ep}' 的逐字稿。", file=sys.stderr)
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
                print(f"[Error] {src_path.stem}: {exc}", file=sys.stderr)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
