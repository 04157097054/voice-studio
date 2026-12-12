"""Endpoints CRUD para perfiles de voz clonada."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse

from backend.audio_utils import AudioProcessingError
from backend.schemas import VoiceListResponse, VoiceProfile

router = APIRouter(prefix="/voices", tags=["voices"])


@router.get("", response_model=VoiceListResponse)
async def list_voices(request: Request) -> VoiceListResponse:
    """Lista todos los perfiles de voz guardados localmente en /voices."""
    store = request.app.state.voice_store
    return VoiceListResponse(voices=store.list_voices())


@router.post("", response_model=VoiceProfile, status_code=status.HTTP_201_CREATED)
async def create_voice(
    request: Request,
    name: str = Form(..., min_length=1, max_length=80),
    description: str = Form(default="", max_length=240),
    file: UploadFile = File(...),
) -> VoiceProfile:
    """Recibe una muestra de voz (6-15s), la normaliza a mono 24kHz y la guarda."""
    store = request.app.state.voice_store
    file_bytes = await file.read()
    try:
        return store.create_voice(
            name=name,
            description=description,
            file_bytes=file_bytes,
            original_filename=file.filename or "muestra.wav",
        )
    except AudioProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": exc.code, "message": exc.message},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "validation_error", "message": str(exc)},
        ) from exc


@router.get("/{voice_id}/audio")
async def get_voice_audio(request: Request, voice_id: str) -> FileResponse:
    """Sirve el audio normalizado de un perfil de voz para preescucha."""
    store = request.app.state.voice_store
    wav_path = store.get_voice_wav_path(voice_id)
    if wav_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Perfil de voz no encontrado.",
        )
    return FileResponse(
        path=wav_path,
        media_type="audio/wav",
        filename=wav_path.name,
    )


@router.delete("/{voice_id}")
async def delete_voice(request: Request, voice_id: str) -> dict[str, bool]:
    """Elimina un perfil de voz y su muestra WAV local."""
    store = request.app.state.voice_store
    deleted = store.delete_voice(voice_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Perfil de voz no encontrado.",
        )
    return {"deleted": True}
