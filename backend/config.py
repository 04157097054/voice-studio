"""Configuración centralizada de VozLocal Studio."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
VOICES_DIR = Path(os.getenv("VOICES_DIR", str(BASE_DIR / "voices")))
OUTPUTS_DIR = Path(os.getenv("OUTPUTS_DIR", str(BASE_DIR / "outputs")))
FRONTEND_DIR = Path(os.getenv("FRONTEND_DIR", str(BASE_DIR / "frontend")))

# Garantizar que los directorios locales existan al iniciar
VOICES_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Parámetros de audio
TARGET_SAMPLE_RATE = 24000
MIN_VOICE_DURATION_SEC = 6.0
RECOMMENDED_MAX_VOICE_DURATION_SEC = 15.0
MAX_VOICE_DURATION_SEC = 30.0
MAX_UPLOAD_MB = 25
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".webm", ".ogg", ".m4a"}
SILENCE_THRESHOLD_DB = -40.0
SILENCE_PAD_MS = 150
CROSSFADE_MS = 30

# Parámetros del motor TTS y hardware
DEFAULT_ENGINE = os.getenv("TTS_ENGINE", "xtts_v2")
DEFAULT_LANGUAGE = "es"
SUPPORTED_LANGUAGES: dict[str, str] = {
    "es": "Español",
    "en": "Inglés",
    "fr": "Francés",
    "de": "Alemán",
    "it": "Italiano",
    "pt": "Portugués",
}

MIN_SPEED = 0.8
MAX_SPEED = 1.3
DEFAULT_SPEED = 1.0

MIN_TEMPERATURE = 0.1
MAX_TEMPERATURE = 1.0
DEFAULT_TEMPERATURE = 0.65

MAX_CHUNK_CHARS = 210
MIN_CUDA_VRAM_GB = float(os.getenv("MIN_CUDA_VRAM_GB", "3.5"))
MIN_FREE_VRAM_GB = float(os.getenv("MIN_FREE_VRAM_GB", "2.5"))
FORCE_DEVICE = os.getenv("FORCE_DEVICE", "auto").strip().lower()
