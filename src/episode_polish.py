r"""Three-round local Qwen4-35B iterative transcript polish for a single episode.

Workflow for a newly transcribed episode (e.g. EP723):
    1. Run Whisper large-v3 and Breeze-ASR-25 transcription first.
    2. Start LM Studio server (port 1235) and load `qwen4-35b-a3b`.
    3. Run 3-round polish (resumable per chunk/window):
         .venv\Scripts\python.exe -m src.episode_polish --ep EP723 --workers 2
    4. Unload local model (`lms unload --all`), inspect the generated
       `data/corrections/queue/episode_polish/EP723/EP723_r3_report.txt`,
       optionally write an overrides JSON `{index: null | "exact_to"}`, then apply:
         .venv\Scripts\python.exe -m src.episode_polish --ep EP723 --apply --write
         .venv\Scripts\python.exe -m src.corrections rebuild --ep EP723
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Sequence

import opencc

from src.config import CORRECTIONS_DIR, TRANSCRIPTS_DIR
from src.corrections import load_edits, record_change, save_edits
from src.dual_asr import (
    BREEZE_DIR,
    DEFAULT_MODEL,
    DEFAULT_URL,
    QUEUE_DIR,
    run_arbitrate,
    run_diff,
)

POLISH_QUEUE_DIR = QUEUE_DIR / "episode_polish"

_S2TW = opencc.OpenCC("s2tw")
_TW2S = opencc.OpenCC("tw2s")
_TRAD_ALLOW = set("台裡為著群峰才秘麵菸啟線衛併汙採託敘註夥裏")
_PUNCT_WS_RE = re.compile(r"[\s，。、？！：；「」『』（）(),.?!:;\"'—–\-…]+")
_YT_HALLUC_RE = re.compile(
    r"(請不吝點讚|點讚訂閱|訂閱並開啟小鈴鐺|開啟小鈴鐺|謝謝觀看|感謝收看|字幕組|字幕由|未完待續)"
)

R2_SYSTEM = """你是台灣財經 Podcast《Gooaye 股癌》（主持人：謝孟恭／主委／癌大）的資深逐字稿校對編輯。
我會提供一段連續的 Whisper 逐字稿（含時間戳 [s] 與原文），以及對應時間區間的 Breeze-ASR-25 對照聽寫。
請找出所有「確實是語音辨識誤聽、錯別字、同音誤植、專有名詞／公司／股名／英文誤辨、明顯漏詞漏句、或 Whisper 重複幻覺」的片段。

## 嚴格原則（寧缺勿濫）
1. 只修**確實有錯**的地方：不要為了文筆改口語虛字（的/了/嘛/啊/呢/就/會/很/那/其實/然後），不要改動原本已自然通順的句子。
2. 不可盲信 Breeze：若 Whisper 原文更通順準確（特別是財經專名、台式口語、年份、QA 慣用語），保留 Whisper，不要提出修正。
3. 台灣正體中文：一律用「台」不用「臺」，絕不可輸出簡體字，絕不可含換行符號。
4. 保留原音髒話（幹/他媽/靠北/靠杯/狗幹/雞巴）；若 Whisper 明顯消音或誤聽髒話（如「幫他→就是媽的」），可依 Breeze 還原。
5. `from` 必須是對應 `start` 片段中**完全一字不差的子字串**（建議含前後 2–4 字作錨點），`to` 為替換後的單行字串；若是純重複幻覺整段刪除則 `from` 為整段原文、`to` 為空字串 `""`。
6. 若本窗沒有需要修改的錯誤，回傳空陣列 `edits: []`。"""

R2_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "number"},
                    "from": {"type": "string"},
                    "to": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["start", "from", "to", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["edits"],
    "additionalProperties": False,
}

R3_SYSTEM = """你是《Gooaye 股癌》總編輯，對前兩輪產生的候選逐字稿修正執行「寧缺勿濫」嚴格終審。
規則：
1. 若原文已自然通順合理（或只是口語虛字微調、Breeze 誤聽覆蓋 Whisper、沒必要的標點／格式變動），一律 **reject**！
2. 嚴防跨段重複：若 `to` 貼入了 `prev` 或 `next` 已出現的詞句，**reject** 或用 **fix** 裁掉重複部分！
3. 原文確實誤聽但候選 `to` 有小錯字／簡體字／「臺」字／不夠精確時，用 **fix** 輸出最終精確單行台灣正體字串。
4. 明確錯字、同音誤辨、財經／科技／品牌／英文專名修正、確實漏詞漏句或重複幻覺刪除則 **keep**。
對本批每個編號 `i` 都必須回傳 `keep`、`reject` 或 `fix`（僅 `fix` 需填 `to`）。理由 `r` 精簡在 4–12 字。"""

R3_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "i": {"type": "integer"},
                    "v": {"type": "string", "enum": ["keep", "reject", "fix"]},
                    "to": {"type": "string"},
                    "r": {"type": "string"},
                },
                "required": ["i", "v", "to", "r"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


def clean_tw(frm: str, to: str) -> str:
    """Strip newlines, convert strictly Simplified Chinese chars to Taiwan Traditional, and normalize 臺->台."""
    if not to:
        return to
    to = to.replace("\r", "").replace("\n", "")
    out: list[str] = []
    for ch in to:
        if "\u4e00" <= ch <= "\u9fff" and ch not in _TRAD_ALLOW:
            conv = _S2TW.convert(ch)
            if conv != ch and _TW2S.convert(conv) == ch:
                out.append(conv)
                continue
        out.append(ch)
    cleaned = "".join(out)
    if "臺" in cleaned and "臺" not in frm:
        cleaned = cleaned.replace("臺", "台")
    return cleaned


def resolve_transcript_path(ep_key: str, transcripts_dir: Path = TRANSCRIPTS_DIR) -> Path:
    """Find the transcript JSON for an episode key like `EP722`."""
    norm = ep_key.upper()
    matches = sorted(transcripts_dir.glob(f"{norm}_*.json"))
    if not matches:
        raise FileNotFoundError(f"找不到逐字稿：{transcripts_dir / (norm + '_*.json')}")
    return matches[0]


def breeze_for_span(breeze_segs: Sequence[dict[str, Any]], t0: float, t1: float, max_chars: int = 900) -> str:
    """Return concatenated Breeze-ASR-25 text overlapping [t0 - 2s, t1 + 2s]."""
    chosen = [
        str(b["text"]).strip()
        for b in breeze_segs
        if float(b["end"]) >= t0 - 2.0 and float(b["start"]) <= t1 + 2.0
    ]
    return " / ".join(chosen)[:max_chars]


def _call_qwen_json(
    system: str,
    user: str,
    schema: dict[str, Any],
    name: str,
    url: str,
    model: str,
    max_tokens: int = 1024,
    timeout: float = 300.0,
) -> dict[str, Any]:
    body = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": name, "strict": True, "schema": schema},
        },
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.load(resp)
            return json.loads(payload["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")[:240]
            last_exc = RuntimeError(f"HTTP {exc.code}: {detail or exc.reason}")
        except Exception as exc:
            last_exc = exc
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def build_r2_windows(segs: Sequence[dict[str, Any]], max_segs: int = 45, max_chars: int = 580) -> list[tuple[int, int, int]]:
    """Partition segments into sliding windows for Round-2 full-transcript sweep."""
    windows: list[tuple[int, int, int]] = []
    i = 0
    while i < len(segs):
        j = i
        chars = 0
        while j < len(segs) and (j - i < max_segs) and chars < max_chars:
            chars += len(str(segs[j]["text"]))
            j += 1
        if j == i:
            j = i + 1
        windows.append((len(windows), i, j))
        i = j
    return windows


def run_three_round_polish(
    ep_key: str,
    transcript_path: Path | None = None,
    breeze_path: Path | None = None,
    work_dir: Path | None = None,
    url: str = DEFAULT_URL,
    model: str = DEFAULT_MODEL,
    workers: int = 2,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run Round 1 (Dual-ASR consensus), Round 2 (full-transcript sweep), and Round 3 (strict audit)."""
    ep = ep_key.upper()
    t_path = transcript_path or resolve_transcript_path(ep)
    b_path = breeze_path or (BREEZE_DIR / f"{ep}.json")
    if not b_path.is_file():
        raise FileNotFoundError(
            f"找不到 Breeze-ASR-25 轉錄檔：{b_path}（請先執行 python -m src.dual_asr transcribe --ep {ep}）"
        )

    out_dir = work_dir or (POLISH_QUEUE_DIR / ep)
    out_dir.mkdir(parents=True, exist_ok=True)
    diffs_path = out_dir / f"{ep}_diffs.jsonl"
    r1_out = out_dir / f"{ep}_r1_dual.jsonl"
    r2_out = out_dir / f"{ep}_r2_full.jsonl"
    r3_json = out_dir / f"{ep}_r3_audited.json"
    r3_txt = out_dir / f"{ep}_r3_report.txt"

    t_data = json.loads(t_path.read_text(encoding="utf-8"))
    segs: list[dict[str, Any]] = t_data["segments"]
    b_segs: list[dict[str, Any]] = json.loads(b_path.read_text(encoding="utf-8"))["segments"]
    windows = build_r2_windows(segs)

    if not diffs_path.is_file():
        run_diff(breeze_dir=b_path.parent, transcripts_dir=t_path.parent, out_path=diffs_path, ep_keys=[ep])
    diff_cnt = sum(1 for l in diffs_path.read_text(encoding="utf-8").splitlines() if l.strip())

    print(f"[{ep}] segs={len(segs)}, breeze={len(b_segs)}, R1_diffs={diff_cnt}, R2_windows={len(windows)}", flush=True)
    if dry_run:
        return {"ep": ep, "segs": len(segs), "r1_diffs": diff_cnt, "r2_windows": len(windows), "dry_run": True}

    # --- ROUND 1: Dual-ASR 2-pass consensus arbitration ---
    print(f"\n=== ROUND 1: Dual-ASR Consensus Arbitration ({ep}) ===", flush=True)
    run_arbitrate(
        diffs_path=diffs_path,
        out_path=r1_out,
        url=url,
        model=model,
        confirm=True,
        workers=workers,
    )

    # --- ROUND 2: Full-episode sliding-window sweep with aligned Breeze ---
    done_wids: set[int] = set()
    if r2_out.is_file():
        for line in r2_out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("error"):
                    done_wids.add(int(row["wid"]))

    todo_w = [w for w in windows if w[0] not in done_wids]
    print(
        f"\n=== ROUND 2: Full-Transcript Qwen4 Sweep (total={len(windows)}, done={len(done_wids)}, todo={len(todo_w)}) ===",
        flush=True,
    )

    def _run_window(w_tuple: tuple[int, int, int]) -> dict[str, Any]:
        wid, lo, hi = w_tuple
        t0_wall = time.time()
        sub = segs[lo:hi]
        t_lo, t_hi = float(sub[0]["start"]), float(sub[-1]["end"])
        prev_ctx = " ".join(str(s["text"]) for s in segs[max(0, lo - 2) : lo])
        next_ctx = " ".join(str(s["text"]) for s in segs[hi : min(len(segs), hi + 2)])
        brz = breeze_for_span(b_segs, t_lo, t_hi, max_chars=900)
        lines = [f"前文：{prev_ctx}", "\nWhisper 待校對片段："]
        for s in sub:
            lines.append(f"[{float(s['start']):.2f}] {s['text']}")
        lines.append(f"\n後文：{next_ctx}")
        lines.append(f"\nBreeze-ASR-25 對照聽寫：\n{brz}")
        prompt = "\n".join(lines)
        try:
            parsed = _call_qwen_json(R2_SYSTEM, prompt, R2_SCHEMA, "r2_edits", url, model, max_tokens=1024)
            valid: list[dict[str, Any]] = []
            for e in parsed.get("edits", []):
                st = float(e["start"])
                frm = str(e["from"])
                to = clean_tw(frm, str(e["to"]))
                if not frm or frm == to:
                    continue
                if to and _PUNCT_WS_RE.sub("", frm) == _PUNCT_WS_RE.sub("", to):
                    continue
                if _YT_HALLUC_RE.search(to) and not _YT_HALLUC_RE.search(frm):
                    continue
                s_match = min(sub, key=lambda x: abs(float(x["start"]) - st))
                if abs(float(s_match["start"]) - st) > 0.15 or frm not in str(s_match["text"]):
                    continue
                valid.append(
                    {
                        "start": round(float(s_match["start"]), 3),
                        "from": frm,
                        "to": to,
                        "reason": str(e.get("reason", ""))[:100],
                    }
                )
            return {"wid": wid, "elapsed": round(time.time() - t0_wall, 2), "edits": valid, "error": None}
        except Exception as exc:
            return {"wid": wid, "elapsed": round(time.time() - t0_wall, 2), "edits": [], "error": str(exc)}

    if todo_w:
        lock = threading.Lock()
        done_c = 0
        ed_c = 0
        err_c = 0
        t_s = time.time()
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool, r2_out.open("a", encoding="utf-8", newline="\n") as fh:
            pending = {pool.submit(_run_window, w) for w in todo_w}
            while pending:
                d_futs, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for f in d_futs:
                    res = f.result()
                    with lock:
                        fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                        fh.flush()
                        done_c += 1
                        if res["error"]:
                            err_c += 1
                            print(f"  ! R2 error W{res['wid']}: {res['error']}", file=sys.stderr, flush=True)
                        else:
                            ed_c += len(res["edits"])
                        if done_c % 5 == 0 or done_c == len(todo_w):
                            rate = done_c / max(0.01, time.time() - t_s)
                            eta = (len(todo_w) - done_c) / max(1e-6, rate) / 60.0
                            print(
                                f"  [R2 {done_c}/{len(todo_w)}] edits={ed_c} errs={err_c} ({rate:.2f} win/s, ETA={eta:.1f}m)",
                                flush=True,
                            )

    # --- MERGE Round 1 + Round 2 candidates ---
    seg_by_start = {round(float(s["start"]), 3): idx for idx, s in enumerate(segs)}
    merged: dict[tuple[float, str, str], dict[str, Any]] = {}

    for src_path, is_r1 in ((r1_out, True), (r2_out, False)):
        if not src_path.is_file():
            continue
        for line in src_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("error"):
                continue
            for e in row.get("edits", []):
                st = round(float(e["start"]), 3)
                frm = str(e["from"])
                to = clean_tw(frm, str(e["to"]))
                if not frm or frm == to or st not in seg_by_start or frm not in str(segs[seg_by_start[st]]["text"]):
                    continue
                key = (st, frm, to)
                tag = ("R1_A" if e.get("agreed") else "R1") if is_r1 else "R2"
                if key in merged:
                    if tag not in merged[key]["src"]:
                        merged[key]["src"].append(tag)
                else:
                    merged[key] = {"start": st, "from": frm, "to": to, "src": [tag], "reason": str(e.get("reason", ""))[:90]}

    cands = sorted(merged.values(), key=lambda x: (x["start"], x["from"]))
    for idx, c in enumerate(cands, 1):
        c["i"] = idx
        s_idx = seg_by_start[c["start"]]
        c["seg"] = str(segs[s_idx]["text"])
        c["prev"] = str(segs[s_idx - 1]["text"])[-30:] if s_idx > 0 else ""
        c["next"] = str(segs[s_idx + 1]["text"])[:30] if s_idx < len(segs) - 1 else ""
        c["breeze"] = breeze_for_span(b_segs, c["start"], c["start"] + 2.0, max_chars=180)

    # --- ROUND 3: Strict Pass-2 Self-Audit ---
    print(f"\n=== ROUND 3: Strict Pass-2 Self-Audit ({len(cands)} merged candidates) ===", flush=True)
    batches = [cands[k : k + 6] for k in range(0, len(cands), 6)]
    verdicts_by_i: dict[int, dict[str, Any]] = {}

    def _run_audit_batch(b_items: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
        lines = [f"請嚴格二審以下 {len(b_items)} 筆候選修正：\n"]
        for it in b_items:
            lines.append(
                f"#{it['i']} [@{it['start']:.2f} | {'+'.join(it['src'])}]\n"
                f"CTX: {it['prev']} <<< {it['seg']} >>> {it['next']}\n"
                f"CHG: {it['from']} ==> {it['to']}\n"
                f"BRZ: {it['breeze']}\n"
                f"WHY: {it['reason']}"
            )
        parsed = _call_qwen_json(R3_SYSTEM, "\n\n".join(lines), R3_SCHEMA, "r3_audit", url, model, max_tokens=896)
        by_i = {it["i"]: it for it in b_items}
        out: list[tuple[int, dict[str, Any]]] = []
        seen: set[int] = set()
        for vo in parsed.get("verdicts", []):
            i_val = vo.get("i")
            if i_val not in by_i or i_val in seen:
                continue
            seen.add(i_val)
            it = by_i[i_val]
            v = str(vo.get("v", "reject"))
            r_txt = str(vo.get("r", ""))[:60]
            if v == "fix":
                nt = clean_tw(it["from"], str(vo.get("to", "")))
                if not nt or nt == it["from"] or (_YT_HALLUC_RE.search(nt) and not _YT_HALLUC_RE.search(it["from"])):
                    out.append((i_val, {"v": "reject", "r": r_txt}))
                else:
                    out.append((i_val, {"v": "fix", "to": nt, "r": r_txt}))
            elif v == "keep":
                if _YT_HALLUC_RE.search(it["to"]) and not _YT_HALLUC_RE.search(it["from"]):
                    out.append((i_val, {"v": "reject", "r": "guard_yt"}))
                else:
                    out.append((i_val, {"v": "keep", "to": it["to"], "r": r_txt}))
            else:
                out.append((i_val, {"v": "reject", "r": r_txt}))
        for it in b_items:
            if it["i"] not in seen:
                out.append((it["i"], {"v": "reject", "r": "missing_in_r3"}))
        return out

    if batches:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for res_list in pool.map(_run_audit_batch, batches):
                for i_val, dec in res_list:
                    verdicts_by_i[i_val] = dec

    counts: Counter = Counter()
    final_records: list[dict[str, Any]] = []
    report_lines: list[str] = []
    for c in cands:
        d = verdicts_by_i[c["i"]]
        counts[d["v"]] += 1
        final_records.append({**c, "verdict": d})
        final_to = d.get("to", "") if d["v"] != "reject" else ""
        report_lines.append(
            f"#{c['i']:3d} [{d['v'].upper():6s}] @{c['start']:7.2f} ({'+'.join(c['src'])}) "
            f"{c['prev'][-12:]} << {c['from']!r} ==> {c['to']!r}"
            + (f" | FIX:{final_to!r}" if d["v"] == "fix" else "")
            + f" >> {c['next'][:12]} | r={d.get('r', '')}"
        )

    r3_json.write_text(json.dumps(final_records, ensure_ascii=False, indent=1), encoding="utf-8")
    r3_txt.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n=== ALL 3 ROUNDS COMPLETE ({ep}) ===\nSummary: {dict(counts)} (total={len(cands)})", flush=True)
    print(f"Report: {r3_txt}", flush=True)
    return {"ep": ep, "total": len(cands), "summary": dict(counts), "report_path": str(r3_txt)}


def apply_audited_edits(
    ep_key: str,
    audited_path: Path | None = None,
    overrides_path: Path | None = None,
    transcripts_dir: Path = TRANSCRIPTS_DIR,
    corrections_dir: Path = CORRECTIONS_DIR,
    write: bool = False,
) -> dict[str, int]:
    """Apply vetted Round-3 edits (plus optional human overrides JSON) into data/corrections/<EP>.jsonl."""
    ep = ep_key.upper()
    a_path = audited_path or (POLISH_QUEUE_DIR / ep / f"{ep}_r3_audited.json")
    records = json.loads(a_path.read_text(encoding="utf-8"))

    overrides: dict[int, Any] = {}
    if overrides_path and overrides_path.is_file():
        raw_ov = json.loads(overrides_path.read_text(encoding="utf-8"))
        overrides = {int(k): v for k, v in raw_ov.items()}

    t_path = resolve_transcript_path(ep, transcripts_dir)
    segs = json.loads(t_path.read_text(encoding="utf-8"))["segments"]
    edits = load_edits(ep, corrections_dir)
    stats: Counter = Counter()

    for rec in records:
        idx = int(rec["i"])
        st = float(rec["start"])
        frm = str(rec["from"])
        if idx in overrides:
            ov = overrides[idx]
            if ov is None or ov is False or ov == "reject":
                stats["overridden_reject"] += 1
                continue
            to = clean_tw(frm, str(ov))
            note = "episode_polish+override"
        else:
            v = rec["verdict"]["v"]
            if v == "reject":
                stats["rejected"] += 1
                continue
            to = clean_tw(frm, str(rec["verdict"]["to"]))
            note = str(rec["verdict"].get("r", "episode_polish"))

        if to == frm:
            stats["noop"] += 1
            continue
        s = min(segs, key=lambda x: abs(float(x["start"]) - st))
        if abs(float(s["start"]) - st) > 0.15 or frm not in str(s["text"]):
            stats["skipped"] += 1
            continue
        new_text = str(s["text"]).replace(frm, to, 1)
        if new_text == s["text"]:
            stats["noop"] += 1
            continue
        new_eds = record_change(edits, s, new_text, source="qwen4:3round+breeze25", note=note)
        s["text"] = new_text
        stats["applied"] += 1
        stats["overlay_records"] += len(new_eds)

    if write and stats["overlay_records"]:
        save_edits(ep, edits, corrections_dir)
        stats["written"] = 1

    print(f"[{ep}] apply_audited_edits (write={write}): {dict(stats)}", flush=True)
    return dict(stats)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Three-round local Qwen4 single-episode transcript polish")
    ap.add_argument("--ep", required=True, help="Episode key, e.g. EP723")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--apply", action="store_true", help="Apply vetted Round-3 edits to data/corrections/<EP>.jsonl")
    ap.add_argument("--write", action="store_true", help="Actually persist overlay edits (with --apply)")
    ap.add_argument("--overrides", type=Path, default=None, help="Optional JSON overrides {index: null | corrected_to}")
    args = ap.parse_args(argv)

    if args.apply:
        apply_audited_edits(args.ep, overrides_path=args.overrides, write=args.write)
    else:
        run_three_round_polish(args.ep, url=args.url, model=args.model, workers=args.workers, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
