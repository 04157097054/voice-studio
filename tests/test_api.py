"""Pruebas de integración end-to-end de la API FastAPI usando TTS_ENGINE=mock."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from backend.audio_utils import is_ffmpeg_available
from backend.main import create_app
from backend.tts_engine import reset_tts_engine


def _sample_wav_bytes(duration_sec: float = 7.0) -> bytes:
    sr = 24000
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    tone = 0.35 * np.sin(2.0 * np.pi * 190.0 * t)
    buf = io.BytesIO()
    sf.write(buf, tone, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TTS_ENGINE", "mock")
    reset_tts_engine()
    app = create_app(
        voices_dir=tmp_path / "voices",
        outputs_dir=tmp_path / "outputs",
    )
    with TestClient(app) as test_client:
        yield test_client
    reset_tts_engine()


def test_health_system_and_frontend_root(client: TestClient):
    res_root = client.get("/")
    assert res_root.status_code == 200
    assert "VozLocal Studio" in res_root.text

    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "ok"

    res_sys = client.get("/api/system")
    assert res_sys.status_code == 200
    data = res_sys.json()
    assert data["engine"]["engine_name"] == "mock"
    assert "es" in data["supported_languages"]


def test_voice_upload_validation_and_tts_flow(client: TestClient):
    # 1. Rechazo de muestra demasiado corta
    short_res = client.post(
        "/api/voices",
        data={"name": "Voz Corta", "description": "Prueba"},
        files={"file": ("corta.wav", _sample_wav_bytes(2.0), "audio/wav")},
    )
    assert short_res.status_code == 400
    assert short_res.json()["detail"]["code"] == "too_short"

    # 2. Subida válida (7 segundos)
    create_res = client.post(
        "/api/voices",
        data={"name": "Voz Narrativa", "description": "Muestra limpia"},
        files={"file": ("muestra.wav", _sample_wav_bytes(7.0), "audio/wav")},
    )
    assert create_res.status_code == 201
    voice = create_res.json()
    voice_id = voice["id"]
    assert voice["sample_rate"] == 24000

    # 3. Preescucha de perfil
    preview_res = client.get(f"/api/voices/{voice_id}/audio")
    assert preview_res.status_code == 200
    assert preview_res.headers["content-type"].startswith("audio/wav")

    # 4. Generar TTS con texto largo en español
    gen_res = client.post(
        "/api/tts/generate",
        json={
            "voice_id": voice_id,
            "text": (
                "¡Hola! Esta es una prueba de síntesis en español con puntuación natural.\n\n"
                "¿Verdad que las pausas entre párrafos suenan mucho mejor?"
            ),
            "language": "es",
            "speed": 1.05,
            "temperature": 0.7,
            "output_format": "wav",
        },
    )
    assert gen_res.status_code == 202
    job_id = gen_res.json()["job_id"]

    # 5. Polling hasta completar
    final_job = None
    for _ in range(40):
        poll_res = client.get(f"/api/tts/jobs/{job_id}")
        assert poll_res.status_code == 200
        final_job = poll_res.json()
        if final_job["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert final_job is not None
    assert final_job["status"] == "completed", final_job
    output_id = final_job["output_id"]
    assert output_id

    # 6. Verificar listado y reproducción WAV
    list_res = client.get("/api/outputs")
    assert list_res.status_code == 200
    outputs = list_res.json()["outputs"]
    assert any(o["id"] == output_id for o in outputs)

    stream_res = client.get(f"/api/outputs/{output_id}/audio")
    assert stream_res.status_code == 200

    dl_wav = client.get(f"/api/outputs/{output_id}/download?format=wav")
    assert dl_wav.status_code == 200
    assert len(dl_wav.content) > 1000

    if is_ffmpeg_available():
        dl_mp3 = client.get(f"/api/outputs/{output_id}/download?format=mp3")
        assert dl_mp3.status_code == 200
        assert dl_mp3.headers["content-type"].startswith("audio/mpeg")
        assert len(dl_mp3.content) > 500

    # 7. Limpieza
    assert client.delete(f"/api/outputs/{output_id}").status_code == 200
    assert client.delete(f"/api/voices/{voice_id}").status_code == 200
