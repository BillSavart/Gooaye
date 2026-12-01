"""Shared configuration constants for the Gooaye transcript pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
AUDIO_DIR = DATA_DIR / "audio"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"
REPORTS_DIR = DATA_DIR / "reports"
CORRECTIONS_DIR = DATA_DIR / "corrections"
LOGS_DIR = DATA_DIR / "logs"
MANIFEST_PATH = DATA_DIR / "episodes_manifest.json"
SITE_DIR = PROJECT_ROOT / "site"
GLOSSARY_PATH = PROJECT_ROOT / "glossary.json"

RSS_FEED_URL = (
    "https://feeds.soundon.fm/podcasts/954689a5-3096-43a4-a80b-7810b219cef3.xml"
)

# Backends and model defaults
TRANSCRIBE_BACKENDS = ("auto", "mlx", "faster-whisper")

# macOS MLX defaults
HIGH_ACCURACY_MODEL = "mlx-community/whisper-large-v3-mlx"
FAST_MODEL = "mlx-community/whisper-large-v3-turbo"
DEFAULT_MODEL = HIGH_ACCURACY_MODEL

# Ubuntu / CUDA faster-whisper defaults
FASTER_WHISPER_DEFAULT_MODEL = "large-v3"
FASTER_WHISPER_FAST_MODEL = "large-v3-turbo"
FASTER_WHISPER_DEFAULT_BEAM_SIZE = 5
FASTER_WHISPER_DEFAULT_PATIENCE = 1.0
FASTER_WHISPER_DEFAULT_BEST_OF = 5

# Audio preprocessing (16kHz mono PCM WAV in /dev/shm on Linux)
AUDIO_PREPROCESS_FILTERS = ("none", "highpass", "loudnorm")
DEFAULT_AUDIO_PREPROCESS_FILTER = "none"
PREPROCESS_AUDIO_DEFAULT = True
SHM_MIN_FREE_BYTES = 1024**3  # 1 GiB

# OpenCC conversion profile: s2tw converts Simplified -> Taiwan Traditional characters
# without s2twp's overly aggressive IT phrase substitutions (e.g. 設備->裝置, 對象->物件).
OPENCC_CONFIG = "s2tw"

# Low-confidence & quality verification thresholds
LOW_CONFIDENCE_WORD_PROB = 0.25
LOW_CONFIDENCE_SEG_LOGPROB = -0.45
MIN_DURATION_COVERAGE_RATIO = 0.70
MIN_CHARS_PER_MINUTE = 40.0
MAX_CONSECUTIVE_DUPLICATE_SEGMENTS = 6
MAX_UNEXPLAINED_SPEECH_GAP_SECONDS = 15.0
MAX_LONG_SPEECH_GAPS = 3
MAX_SINGLE_SPEECH_GAP_SECONDS = 30.0

# Network / download settings
DEFAULT_REQUEST_TIMEOUT = 30
DEFAULT_CONNECT_TIMEOUT = 10
DEFAULT_READ_TIMEOUT = 60
DEFAULT_DOWNLOAD_RETRIES = 4
DOWNLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB
MIN_VALID_AUDIO_BYTES = 1024
