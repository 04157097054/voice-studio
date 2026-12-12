"""Endpoints de generación TTS, estado de trabajos y gestión de /outputs."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import FileResponse

from backend.audio_utils import AudioProcessingError
from backend.config import SUPPORTED_LANGUAGES
from backend.schemas import (
    OutputListResponse,
    TTSGenerateRequest,
    TTSJobStatus,
)

router = APIRouter(tags=["tts"])


@router.post(
    "/tts/generate",
    response_model=TTSJobStatus,
    status_code=status.HTTP_202_ACCEPTED,
)
async def generate_tts(
    request: Request, payload: TTSGenerateRequest
) -> TTSJobStatus:
    """Encola un trabajo de síntesis TTS con clonación de voz."""
    if payload.language not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Idioma '{payload.language}' no soportado. Usa uno de: {', '.join(SUPPORTED_LANGUAGES)}.",
        )

    job_manager = request.app.state.job_manager
    try:
        return job_manager.create_job(payload)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get("/tts/jobs/{job_id}", response_model=TTSJobStatus)
async def get_tts_job(request: Request, job_id: str) -> TTSJobStatus:
    """Consulta el progreso actual de un trabajo de síntesis."""
    job = request.app.state.job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Trabajo de síntesis no encontrado.",
        )
    return job


@router.get("/outputs", response_model=OutputListResponse)
async def list_outputs(request: Request) -> OutputListResponse:
    """Lista los audios sintetizados guardados en /outputs."""
    store = request.app.state.output_store
    return OutputListResponse(outputs=store.list_outputs())


@router.get("/outputs/{output_id}/audio")
async def stream_output_audio(request: Request, output_id: str) -> FileResponse:
    """Sirve el archivo WAV generado para reproducción directa en el navegador."""
    store = request.app.state.output_store
    wav_path = store.get_wav_path(output_id)
    if wav_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Audio generado no encontrado.",
        )
    return FileResponse(
        path=wav_path,
        media_type="audio/wav",
        filename=wav_path.name,
    )


@router.get("/outputs/{output_id}/download")
async def download_output(
    request: Request,
    output_id: str,
    format: Literal["wav", "mp3"] = Query(default="wav"),
) -> FileResponse:
    """Descarga el audio generado en WAV o MP3 (conversión bajo demanda)."""
    store = request.app.state.output_store
    record = store.get_output(output_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Audio generado no encontrado.",
        )

    if format == "wav":
        wav_path = store.get_wav_path(output_id)
        if wav_path is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="El archivo WAV no existe en disco.",
            )
        return FileResponse(
            path=wav_path,
            media_type="audio/wav",
            filename=f"vozlocal_{output_id}.wav",
        )

    try:
        mp3_path = store.ensure_mp3(output_id)
    except AudioProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": exc.code, "message": exc.message},
        ) from exc

    if mp3_path is None or not mp3_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No se pudo localizar o convertir el archivo MP3.",
        )

    return FileResponse(
        path=mp3_path,
        media_type="audio/mpeg",
        filename=f"vozlocal_{output_id}.mp3",
    )


@router.delete("/outputs/{output_id}")
async def delete_output(request: Request, output_id: str) -> dict[str, bool]:
    """Elimina un audio del caché /outputs."""
    deleted = request.app.state.output_store.delete_output(output_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Audio generado no encontrado.",
        )
    return {"deleted": True}
