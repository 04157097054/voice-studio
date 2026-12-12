"""Endpoints de salud y diagnóstico de hardware/sistema."""

from __future__ import annotations

from fastapi import APIRouter

from backend.config import (
    MAX_SPEED,
    MAX_TEMPERATURE,
    MAX_UPLOAD_MB,
    MAX_VOICE_DURATION_SEC,
    MIN_SPEED,
    MIN_TEMPERATURE,
    MIN_VOICE_DURATION_SEC,
    RECOMMENDED_MAX_VOICE_DURATION_SEC,
    SUPPORTED_LANGUAGES,
)
from backend.hardware import (
    check_coqui_tts_installed,
    detect_hardware,
    get_ffmpeg_path,
)
from backend.schemas import EngineStatus, SystemStatusResponse
from backend.tts_engine import get_tts_engine

router = APIRouter(tags=["system"])


@router.get("/health")
async def health_check() -> dict[str, str]:
    """Verificación rápida de disponibilidad del servicio."""
    return {"status": "ok", "service": "VozLocal Studio"}


@router.get("/system", response_model=SystemStatusResponse)
async def system_status() -> SystemStatusResponse:
    """Devuelve información de GPU/CPU, ffmpeg, motor TTS y límites configurados."""
    ffmpeg_path = get_ffmpeg_path()
    hardware = detect_hardware()
    engine = get_tts_engine()
    engine_data = engine.get_status()

    return SystemStatusResponse(
        ffmpeg_available=ffmpeg_path is not None,
        ffmpeg_path=ffmpeg_path,
        coqui_tts_installed=check_coqui_tts_installed(),
        hardware=hardware,
        engine=EngineStatus(**engine_data),
        supported_languages=SUPPORTED_LANGUAGES,
        limits={
            "min_voice_duration_sec": MIN_VOICE_DURATION_SEC,
            "recommended_max_voice_duration_sec": RECOMMENDED_MAX_VOICE_DURATION_SEC,
            "max_voice_duration_sec": MAX_VOICE_DURATION_SEC,
            "max_upload_mb": MAX_UPLOAD_MB,
            "min_speed": MIN_SPEED,
            "max_speed": MAX_SPEED,
            "min_temperature": MIN_TEMPERATURE,
            "max_temperature": MAX_TEMPERATURE,
        },
    )
