"""Shared configuration constants for the Gooaye transcript pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
AUDIO_DIR = DATA_DIR / "audio"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"
REPORTS_DIR = DATA_DIR / "reports"
LOGS_DIR = DATA_DIR / "logs"
MANIFEST_PATH = DATA_DIR / "episodes_manifest.json"
SITE_DIR = PROJECT_ROOT / "site"
GLOSSARY_PATH = PROJECT_ROOT / "glossary.json"

RSS_FEED_URL = (
    "https://feeds.soundon.fm/podcasts/954689a5-3096-43a4-a80b-7810b219cef3.xml"
)

# High-accuracy default per user preference ("ensure accuracy even if runtime is long")
HIGH_ACCURACY_MODEL = "mlx-community/whisper-large-v3-mlx"
FAST_MODEL = "mlx-community/whisper-large-v3-turbo"
DEFAULT_MODEL = HIGH_ACCURACY_MODEL

DEFAULT_REQUEST_TIMEOUT = 30
DOWNLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB
