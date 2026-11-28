"""RSS feed parser and audio downloader for the Gooaye podcast."""

from __future__ import annotations

import email.utils
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import feedparser
import requests

from src.config import (
    AUDIO_DIR,
    DEFAULT_CONNECT_TIMEOUT,
    DEFAULT_DOWNLOAD_RETRIES,
    DEFAULT_READ_TIMEOUT,
    DEFAULT_REQUEST_TIMEOUT,
    DOWNLOAD_CHUNK_SIZE,
    MANIFEST_PATH,
    MIN_VALID_AUDIO_BYTES,
    RSS_FEED_URL,
)

PODCAST_NS = "https://podcastindex.org/namespace/1.0"
_EP_PATTERN = re.compile(r"\b(ep\s*\d+(?:\.\d+)?)\b", re.IGNORECASE)
_EP_EXACT_QUERY = re.compile(r"^(?:ep\s*)?(\d+(?:\.\d+)?)$", re.IGNORECASE)
_KEEP_SLUG_CHARS = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff\u3400-\u4dbf_-]+")
_RETRYABLE_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class Episode:
    """Metadata for a single podcast episode."""

    title: str
    published: str
    published_raw: str
    audio_url: str
    duration: str
    slug: str
    link: str = ""
    guid: str = ""
    expected_size_bytes: int | None = None
    transcript_url: str | None = None
    transcript_type: str | None = None


def _normalize_timeout(timeout: int | float | tuple[float, float]) -> tuple[float, float]:
    """Convert scalar timeout into (connect_timeout, read_timeout) tuple."""
    if isinstance(timeout, tuple):
        return (float(timeout[0]), float(timeout[1]))
    val = float(timeout)
    return (min(float(DEFAULT_CONNECT_TIMEOUT), val), max(val, float(DEFAULT_READ_TIMEOUT)))


def _valid_size_bytes(raw: Any) -> int | None:
    """Return byte length if it is a plausible audio file size, else None."""
    if raw is None:
        return None
    text = str(raw).strip()
    if text.isdigit():
        val = int(text)
        if val >= MIN_VALID_AUDIO_BYTES:
            return val
    return None


def _should_retry_exception(exc: Exception) -> bool:
    """Determine whether an HTTP/IO error is transient and safe to retry."""
    if isinstance(exc, requests.HTTPError):
        resp = exc.response
        return resp is not None and resp.status_code in _RETRYABLE_STATUS_CODES
    return isinstance(exc, (requests.RequestException, OSError))


def parse_published_date(entry: Any) -> str:
    """Return an ISO YYYY-MM-DD date string from a feedparser entry when possible."""
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed:
        return time.strftime("%Y-%m-%d", parsed)

    raw = (entry.get("published") or entry.get("updated") or "").strip()
    if raw:
        try:
            dt = email.utils.parsedate_to_datetime(raw)
            return dt.strftime("%Y-%m-%d")
        except (TypeError, ValueError):
            pass
    return "unknown-date"


def format_duration(raw_duration: str | None) -> str:
    """Normalize iTunes duration strings (seconds or HH:MM:SS) for display."""
    if not raw_duration:
        return "unknown"
    text = str(raw_duration).strip()
    if not text:
        return "unknown"
    if text.isdigit():
        total_seconds = int(text)
        hours, rem = divmod(total_seconds, 3600)
        minutes, seconds = divmod(rem, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"
    return text


def make_episode_slug(title: str, published_date: str) -> str:
    """Create a filesystem-safe slug preserving EP number and publication date."""
    ep_match = _EP_PATTERN.search(title)
    ep_part = ""
    if ep_match:
        ep_part = re.sub(r"\s+", "", ep_match.group(1)).upper()

    cleaned = _KEEP_SLUG_CHARS.sub("_", title)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_.-")
    # Avoid duplicating EP prefix if it already starts the cleaned title
    if ep_part and cleaned.upper().startswith(ep_part):
        remainder = cleaned[len(ep_part) :].lstrip("_- ")
    else:
        remainder = cleaned

    parts = [p for p in (ep_part, published_date, remainder[:60].rstrip("_-")) if p]
    slug = "_".join(parts) if parts else published_date
    return slug[:120].rstrip("_.")


def _extract_xml_transcripts(xml_bytes: bytes) -> dict[str, tuple[str, str | None]]:
    """Map episode guid/title to (transcript_url, type) from <podcast:transcript> tags."""
    transcripts: dict[str, tuple[str, str | None]] = {}
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return transcripts

    for item in root.findall("./channel/item"):
        t_elem = item.find(f"{{{PODCAST_NS}}}transcript")
        if t_elem is None:
            continue
        t_url = (t_elem.attrib.get("url") or "").strip()
        if not t_url:
            continue
        t_type = t_elem.attrib.get("type")
        guid_elem = item.find("guid")
        title_elem = item.find("title")
        if guid_elem is not None and guid_elem.text:
            transcripts[guid_elem.text.strip()] = (t_url, t_type)
        if title_elem is not None and title_elem.text:
            transcripts[title_elem.text.strip()] = (t_url, t_type)
    return transcripts


def _extract_audio_enclosure(entry: Any) -> tuple[str, int | None]:
    """Return (audio_url, byte_length) from feedparser entry enclosures/links."""
    enclosures = entry.get("enclosures") or []
    for enc in enclosures:
        href = (enc.get("href") or enc.get("url") or "").strip()
        enc_type = (enc.get("type") or "").lower()
        if href and (enc_type.startswith("audio/") or href.lower().endswith((".mp3", ".m4a", ".wav"))):
            return href, _valid_size_bytes(enc.get("length"))

    for link in entry.get("links") or []:
        if link.get("rel") == "enclosure" and link.get("href"):
            return link["href"].strip(), _valid_size_bytes(link.get("length"))

    return "", None


def parse_feed_bytes(xml_bytes: bytes) -> list[Episode]:
    """Parse raw RSS XML bytes into a list of Episode objects (newest first)."""
    parsed = feedparser.parse(xml_bytes)
    xml_transcripts = _extract_xml_transcripts(xml_bytes)
    episodes: list[Episode] = []

    for entry in parsed.entries:
        title = (entry.get("title") or "Untitled").strip()
        published = parse_published_date(entry)
        published_raw = (entry.get("published") or "").strip()
        audio_url, expected_size = _extract_audio_enclosure(entry)
        if not audio_url:
            continue

        guid = (entry.get("id") or entry.get("guid") or "").strip()
        link = (entry.get("link") or "").strip()
        duration = format_duration(entry.get("itunes_duration"))
        slug = make_episode_slug(title, published)

        t_url: str | None = None
        t_type: str | None = None
        if guid in xml_transcripts:
            t_url, t_type = xml_transcripts[guid]
        elif title in xml_transcripts:
            t_url, t_type = xml_transcripts[title]
        elif entry.get("podcast_transcript"):
            pt = entry["podcast_transcript"]
            if isinstance(pt, list) and pt:
                pt = pt[0]
            if isinstance(pt, dict):
                t_url = pt.get("url")
                t_type = pt.get("type")

        episodes.append(
            Episode(
                title=title,
                published=published,
                published_raw=published_raw,
                audio_url=audio_url,
                duration=duration,
                slug=slug,
                link=link,
                guid=guid,
                expected_size_bytes=expected_size,
                transcript_url=t_url,
                transcript_type=t_type,
            )
        )

    return episodes


def fetch_episodes(
    feed_url: str = RSS_FEED_URL,
    limit: int | None = None,
    timeout: int | tuple[float, float] = DEFAULT_REQUEST_TIMEOUT,
    retries: int = DEFAULT_DOWNLOAD_RETRIES,
) -> list[Episode]:
    """Fetch and parse the SoundOn RSS feed into Episode metadata with retries."""
    req_timeout = _normalize_timeout(timeout)
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            resp = requests.get(feed_url, timeout=req_timeout)
            resp.raise_for_status()
            episodes = parse_feed_bytes(resp.content)
            if limit is not None and limit >= 0:
                return episodes[:limit]
            return episodes
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max(1, retries) or not _should_retry_exception(exc):
                raise
            time.sleep(min(2**attempt, 16))
    raise last_exc  # pragma: no cover


def extract_episode_number(title: str) -> float | None:
    """Extract numeric episode identifier from title (e.g. 'EP717 | ...' -> 717.0)."""
    match = _EP_PATTERN.search(title)
    if not match:
        return None
    num_text = re.sub(r"[^0-9.]", "", match.group(1))
    try:
        return float(num_text)
    except ValueError:
        return None


def parse_duration_seconds(raw_duration: str | None) -> int:
    """Convert normalized duration string ('MM:SS' or 'HH:MM:SS') into total seconds."""
    if not raw_duration or raw_duration == "unknown":
        return 0
    text = str(raw_duration).strip()
    if text.isdigit():
        return int(text)
    parts = text.split(":")
    if all(p.isdigit() for p in parts):
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
    return 0


def save_episodes_manifest(
    episodes: list[Episode],
    path: Path = MANIFEST_PATH,
) -> Path:
    """Persist episode metadata list atomically to JSON for offline indexing and website builds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(ep) for ep in episodes]
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)
    return path


def load_episodes_manifest(path: Path = MANIFEST_PATH) -> list[Episode]:
    """Load saved episode metadata list from JSON if present."""
    if not path.exists():
        return []
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    episodes: list[Episode] = []
    for item in raw_items:
        cleaned = dict(item)
        cleaned["expected_size_bytes"] = _valid_size_bytes(cleaned.get("expected_size_bytes"))
        episodes.append(Episode(**cleaned))
    return episodes


def filter_episodes_by_keyword(episodes: list[Episode], keyword: str) -> list[Episode]:
    """Return episodes matching an exact EP number or title substring (case-insensitive)."""
    needle = keyword.strip().lower()
    if not needle:
        return []

    ep_query = _EP_EXACT_QUERY.match(needle)
    if ep_query:
        target_num = float(ep_query.group(1))
        exact_matches = [
            ep for ep in episodes if extract_episode_number(ep.title) == target_num
        ]
        if exact_matches:
            return exact_matches

    compact_needle = re.sub(r"\s+", "", needle)
    matches: list[Episode] = []
    for ep in episodes:
        title_lower = ep.title.lower()
        title_compact = re.sub(r"\s+", "", title_lower)
        if needle in title_lower or compact_needle in title_compact:
            matches.append(ep)
    return matches


def filter_episodes_by_range(
    episodes: list[Episode],
    start_ep: float,
    end_ep: float,
    ascending: bool = True,
) -> list[Episode]:
    """Return episodes whose EP number falls in [start_ep, end_ep]."""
    low, high = min(start_ep, end_ep), max(start_ep, end_ep)
    matched: list[tuple[float, Episode]] = []
    for ep in episodes:
        num = extract_episode_number(ep.title)
        if num is not None and low <= num <= high:
            matched.append((num, ep))
    matched.sort(key=lambda item: item[0], reverse=not ascending)
    return [item[1] for item in matched]


def _infer_audio_extension(audio_url: str) -> str:
    """Infer file extension from URL path, defaulting to .mp3."""
    path = urlparse(audio_url).path
    suffix = Path(path).suffix.lower()
    if suffix in {".mp3", ".m4a", ".wav", ".aac", ".ogg"}:
        return suffix
    return ".mp3"


def _fetch_remote_content_length(
    url: str,
    timeout: int | tuple[float, float],
    session: requests.Session | None = None,
) -> int | None:
    """Try HTTP HEAD to retrieve Content-Length without downloading the body."""
    client = session or requests
    try:
        head_resp = client.head(url, allow_redirects=True, timeout=_normalize_timeout(timeout))
        head_resp.raise_for_status()
        return _valid_size_bytes(head_resp.headers.get("Content-Length"))
    except requests.RequestException:
        return None


def download_episode_audio(
    episode: Episode,
    output_dir: Path = AUDIO_DIR,
    timeout: int | tuple[float, float] = DEFAULT_REQUEST_TIMEOUT,
    force: bool = False,
    retries: int = DEFAULT_DOWNLOAD_RETRIES,
    session: requests.Session | None = None,
) -> tuple[Path, bool]:
    """Stream-download an episode's audio file idempotently with integrity checks and retries.

    Returns:
        (audio_path, skipped): skipped is True when an existing file matches
        the expected remote file size.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    ext = _infer_audio_extension(episode.audio_url)
    dest_path = output_dir / f"{episode.slug}{ext}"
    req_timeout = _normalize_timeout(timeout)

    expected_size = _valid_size_bytes(episode.expected_size_bytes)
    if dest_path.exists() and not force:
        local_size = dest_path.stat().st_size
        if local_size >= MIN_VALID_AUDIO_BYTES:
            remote_size = _fetch_remote_content_length(
                episode.audio_url, timeout=req_timeout, session=session
            )
            reference_size = remote_size or expected_size
            if reference_size and local_size == reference_size:
                return dest_path, True
            if not reference_size:
                return dest_path, True

    part_path = output_dir / f"{episode.slug}{ext}.{os.getpid()}.part"
    client = session or requests
    last_exc: Exception | None = None

    for attempt in range(max(1, retries)):
        try:
            with client.get(episode.audio_url, stream=True, timeout=req_timeout) as resp:
                resp.raise_for_status()
                remote_size = _valid_size_bytes(resp.headers.get("Content-Length")) or expected_size
                if (
                    dest_path.exists()
                    and not force
                    and remote_size
                    and dest_path.stat().st_size == remote_size
                ):
                    return dest_path, True

                bytes_written = 0
                with part_path.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                        if chunk:
                            f.write(chunk)
                            bytes_written += len(chunk)

                if bytes_written < MIN_VALID_AUDIO_BYTES:
                    raise IOError(
                        f"Downloaded audio too small ({bytes_written} bytes) for {episode.slug}"
                    )
                if remote_size and bytes_written != remote_size:
                    raise IOError(
                        f"Incomplete download for {episode.slug}: "
                        f"wrote {bytes_written} of {remote_size} bytes"
                    )

            part_path.replace(dest_path)
            return dest_path, False
        except Exception as exc:
            last_exc = exc
            if part_path.exists():
                try:
                    part_path.unlink()
                except OSError:
                    pass
            if attempt + 1 >= max(1, retries) or not _should_retry_exception(exc):
                raise
            time.sleep(min(2**attempt, 16))

    raise last_exc  # pragma: no cover


def download_rss_transcript(
    episode: Episode,
    output_dir: Path,
    timeout: int | tuple[float, float] = DEFAULT_REQUEST_TIMEOUT,
) -> Path | None:
    """Download <podcast:transcript> if present in the RSS entry."""
    if not episode.transcript_url:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(urlparse(episode.transcript_url).path).suffix or ".txt"
    dest_path = output_dir / f"{episode.slug}_rss_transcript{ext}"
    resp = requests.get(episode.transcript_url, timeout=_normalize_timeout(timeout))
    resp.raise_for_status()
    dest_path.write_bytes(resp.content)
    return dest_path
