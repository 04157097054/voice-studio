"""Esquemas Pydantic v2 para la API de VozLocal Studio."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from backend.config import (
    DEFAULT_LANGUAGE,
    DEFAULT_SPEED,
    DEFAULT_TEMPERATURE,
    MAX_SPEED,
    MAX_TEMPERATURE,
    MIN_SPEED,
    MIN_TEMPERATURE,
)


class HardwareInfo(BaseModel):
    """Estado de aceleración de hardware detectado."""

    selected_device: Literal["cuda", "cpu"]
    torch_installed: bool
    cuda_available: bool
    gpu_name: str | None = None
    total_vram_gb: float | None = None
    free_vram_gb: float | None = None
    compute_capability: str | None = None
    fallback_reason: str | None = None


class EngineStatus(BaseModel):
    """Estado actual del motor de síntesis TTS."""

    engine_name: str
    sample_rate: int
    is_loaded: bool
    active_device: str
    fallback_reason: str | None = None


class SystemStatusResponse(BaseModel):
    """Resumen completo del sistema para el frontend."""

    service_name: str = "VozLocal Studio"
    ffmpeg_available: bool
    ffmpeg_path: str | None = None
    coqui_tts_installed: bool
    hardware: HardwareInfo
    engine: EngineStatus
    supported_languages: dict[str, str]
    limits: dict[str, float | int]


class VoiceProfile(BaseModel):
    """Perfil de voz clonada almacenado localmente."""

    id: str
    name: str
    description: str = ""
    filename: str
    duration_sec: float
    sample_rate: int
    created_at: str
    warning: str | None = None


class VoiceListResponse(BaseModel):
    """Lista de perfiles de voz disponibles."""

    voices: list[VoiceProfile]


class TTSGenerateRequest(BaseModel):
    """Petición para sintetizar texto a voz."""

    voice_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=20000)
    language: str = Field(default=DEFAULT_LANGUAGE, min_length=2, max_length=10)
    speed: float = Field(default=DEFAULT_SPEED, ge=MIN_SPEED, le=MAX_SPEED)
    temperature: float = Field(
        default=DEFAULT_TEMPERATURE, ge=MIN_TEMPERATURE, le=MAX_TEMPERATURE
    )
    output_format: Literal["wav", "mp3"] = "wav"


class TTSJobStatus(BaseModel):
    """Estado en tiempo real de un trabajo de síntesis TTS."""

    job_id: str
    status: Literal[
        "queued",
        "loading_model",
        "synthesizing",
        "stitching",
        "completed",
        "failed",
    ]
    progress: int = Field(ge=0, le=100)
    message: str
    current_chunk: int = 0
    total_chunks: int = 0
    output_id: str | None = None
    error: str | None = None
    elapsed_seconds: float | None = None


class OutputRecord(BaseModel):
    """Registro de un audio sintetizado guardado en /outputs."""

    id: str
    voice_id: str
    voice_name: str
    text_preview: str
    language: str
    speed: float
    temperature: float
    duration_sec: float
    sample_rate: int
    wav_filename: str
    mp3_filename: str | None = None
    chunks_count: int
    device_used: str
    created_at: str


class OutputListResponse(BaseModel):
    """Lista de audios generados en caché local."""

    outputs: list[OutputRecord]
