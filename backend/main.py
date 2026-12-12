"""Punto de entrada FastAPI para VozLocal Studio."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import FRONTEND_DIR, OUTPUTS_DIR, VOICES_DIR
from backend.job_manager import TTSJobManager
from backend.output_store import OutputStore
from backend.routers import system, tts, voices
from backend.voice_store import VoiceStore


def create_app(
    *,
    voices_dir: Path | None = None,
    outputs_dir: Path | None = None,
    frontend_dir: Path | None = None,
) -> FastAPI:
    """Construye la aplicación FastAPI con almacenamiento local y ciclo de vida limpio."""
    resolved_voices = Path(voices_dir or VOICES_DIR)
    resolved_outputs = Path(outputs_dir or OUTPUTS_DIR)
    resolved_frontend = Path(frontend_dir or FRONTEND_DIR)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        app.state.job_manager.shutdown()

    app = FastAPI(
        title="VozLocal Studio",
        description="Estudio local open-source de clonación de voz y TTS natural en español",
        version="1.0.0",
        lifespan=lifespan,
    )

    voice_store = VoiceStore(voices_dir=resolved_voices)
    output_store = OutputStore(outputs_dir=resolved_outputs)
    job_manager = TTSJobManager(voice_store=voice_store, output_store=output_store)

    app.state.voice_store = voice_store
    app.state.output_store = output_store
    app.state.job_manager = job_manager

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "http://127.0.0.1",
            "http://localhost",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    app.include_router(system.router, prefix="/api")
    app.include_router(voices.router, prefix="/api")
    app.include_router(tts.router, prefix="/api")

    if resolved_frontend.exists():
        app.mount(
            "/static",
            StaticFiles(directory=str(resolved_frontend)),
            name="static",
        )

    @app.get("/", include_in_schema=False)
    async def serve_index():
        index_file = resolved_frontend / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return JSONResponse(
            {
                "service": "VozLocal Studio",
                "message": "Interfaz web no encontrada; API disponible en /api/health",
            }
        )

    return app


app = create_app()
