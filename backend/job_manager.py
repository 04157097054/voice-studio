"""Gestor de trabajos en segundo plano para síntesis TTS sin bloquear FastAPI."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from backend.audio_utils import stitch_audio_chunks
from backend.config import CROSSFADE_MS, MAX_CHUNK_CHARS
from backend.output_store import OutputStore
from backend.schemas import TTSGenerateRequest, TTSJobStatus
from backend.text_chunker import chunk_text
from backend.tts_engine import get_tts_engine
from backend.voice_store import VoiceStore

logger = logging.getLogger(__name__)


class TTSJobManager:
    """Cola de ejecución secuencial para trabajos de clonación y síntesis."""

    def __init__(self, voice_store: VoiceStore, output_store: OutputStore) -> None:
        self.voice_store = voice_store
        self.output_store = output_store
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-worker")
        self._lock = threading.Lock()
        self._jobs: dict[str, TTSJobStatus] = {}

    def _update_job(self, job_id: str, **fields) -> None:
        with self._lock:
            current = self._jobs.get(job_id)
            if current is None:
                return
            self._jobs[job_id] = current.model_copy(update=fields)

    def get_job(self, job_id: str) -> TTSJobStatus | None:
        with self._lock:
            return self._jobs.get(job_id)

    def create_job(self, request: TTSGenerateRequest) -> TTSJobStatus:
        voice = self.voice_store.get_voice(request.voice_id)
        if voice is None:
            raise KeyError("El perfil de voz seleccionado no existe.")

        chunks = chunk_text(request.text, max_chars=MAX_CHUNK_CHARS)
        if not chunks:
            raise ValueError("El texto no contiene caracteres sintetizables.")

        job_id = uuid.uuid4().hex[:12]
        status = TTSJobStatus(
            job_id=job_id,
            status="queued",
            progress=2,
            message="Trabajo en cola, preparando síntesis...",
            current_chunk=0,
            total_chunks=len(chunks),
        )
        with self._lock:
            # Limitar historial en memoria
            if len(self._jobs) > 100:
                oldest_key = next(iter(self._jobs))
                self._jobs.pop(oldest_key, None)
            self._jobs[job_id] = status

        self._executor.submit(self._run_job, job_id, request)
        return status

    def _run_job(self, job_id: str, request: TTSGenerateRequest) -> None:
        started_at = time.perf_counter()
        try:
            voice = self.voice_store.get_voice(request.voice_id)
            speaker_wav = self.voice_store.get_voice_wav_path(request.voice_id)
            if voice is None or speaker_wav is None:
                raise RuntimeError("No se encontró el archivo WAV del perfil de voz.")

            chunks = chunk_text(request.text, max_chars=MAX_CHUNK_CHARS)
            total = len(chunks)

            engine = get_tts_engine()
            self._update_job(
                job_id,
                status="loading_model",
                progress=8,
                message="Cargando modelo TTS en memoria (primera vez puede tardar unos segundos)...",
                total_chunks=total,
            )

            def on_load_msg(msg: str) -> None:
                self._update_job(job_id, message=msg)

            engine.ensure_loaded(progress_cb=on_load_msg)

            synthesized_parts: list[tuple[np.ndarray, int]] = []
            for idx, chunk in enumerate(chunks, start=1):
                progress = 15 + int(((idx - 1) / max(1, total)) * 73)
                self._update_job(
                    job_id,
                    status="synthesizing",
                    progress=progress,
                    current_chunk=idx,
                    total_chunks=total,
                    message=f"Sintetizando fragmento {idx} de {total}...",
                )
                wav_chunk = engine.synthesize_chunk(
                    text=chunk.text,
                    speaker_wav=speaker_wav,
                    language=request.language,
                    speed=request.speed,
                    temperature=request.temperature,
                )
                synthesized_parts.append((wav_chunk, chunk.pause_after_ms))

            self._update_job(
                job_id,
                status="stitching",
                progress=92,
                current_chunk=total,
                total_chunks=total,
                message="Uniendo fragmentos con crossfade y normalizando audio final...",
            )

            final_audio = stitch_audio_chunks(
                synthesized_parts,
                sr=engine.sample_rate,
                crossfade_ms=CROSSFADE_MS,
            )
            if len(final_audio) == 0:
                raise RuntimeError("El motor TTS no devolvió muestras de audio válidas.")

            record = self.output_store.save_output(
                final_audio,
                sample_rate=engine.sample_rate,
                voice_id=voice.id,
                voice_name=voice.name,
                text=request.text,
                language=request.language,
                speed=request.speed,
                temperature=request.temperature,
                chunks_count=total,
                device_used=engine.active_device,
                generate_mp3=(request.output_format == "mp3"),
            )

            elapsed = round(time.perf_counter() - started_at, 2)
            self._update_job(
                job_id,
                status="completed",
                progress=100,
                current_chunk=total,
                total_chunks=total,
                output_id=record.id,
                elapsed_seconds=elapsed,
                message=f"Audio generado correctamente en {elapsed:.1f}s.",
            )
        except Exception as exc:
            logger.exception("Error en trabajo TTS %s", job_id)
            elapsed = round(time.perf_counter() - started_at, 2)
            self._update_job(
                job_id,
                status="failed",
                progress=100,
                error=str(exc),
                elapsed_seconds=elapsed,
                message=f"Error durante la síntesis: {exc}",
            )

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
