"""Pruebas para normalización, recorte de silencios, crossfade y conversión MP3."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from backend.audio_utils import (
    AudioProcessingError,
    convert_wav_to_mp3,
    is_ffmpeg_available,
    normalize_reference_audio,
    stitch_audio_chunks,
)
from backend.config import TARGET_SAMPLE_RATE


def _make_wav_bytes(
    duration_sec: float,
    sr: int = 44100,
    channels: int = 2,
    leading_silence_sec: float = 0.0,
    trailing_silence_sec: float = 0.0,
) -> bytes:
    lead = np.zeros(int(sr * leading_silence_sec), dtype=np.float32)
    trail = np.zeros(int(sr * trailing_silence_sec), dtype=np.float32)
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    tone = 0.4 * np.sin(2.0 * np.pi * 220.0 * t)
    mono = np.concatenate([lead, tone, trail])
    if channels == 2:
        data = np.column_stack([mono, mono])
    else:
        data = mono
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_normalize_reference_trims_silence_and_converts_mono_24khz(tmp_path: Path):
    wav_bytes = _make_wav_bytes(
        duration_sec=7.5,
        sr=44100,
        channels=2,
        leading_silence_sec=1.5,
        trailing_silence_sec=1.5,
    )
    out_wav = tmp_path / "clean.wav"
    meta = normalize_reference_audio(wav_bytes, "muestra.wav", out_wav)

    assert out_wav.exists()
    assert meta["sample_rate"] == TARGET_SAMPLE_RATE
    assert 7.0 <= meta["duration_sec"] <= 8.2

    info = sf.info(str(out_wav))
    assert info.channels == 1
    assert info.samplerate == TARGET_SAMPLE_RATE


def test_rejects_too_short_sample(tmp_path: Path):
    wav_bytes = _make_wav_bytes(duration_sec=2.5, sr=24000, channels=1)
    with pytest.raises(AudioProcessingError) as exc_info:
        normalize_reference_audio(wav_bytes, "corta.wav", tmp_path / "out.wav")
    assert exc_info.value.code == "too_short"


def test_stitch_audio_chunks_with_pauses_and_crossfade():
    t = np.linspace(0.0, 0.5, int(TARGET_SAMPLE_RATE * 0.5), endpoint=False, dtype=np.float32)
    tone = 0.5 * np.sin(2.0 * np.pi * 200.0 * t)
    stitched = stitch_audio_chunks([(tone, 200), (tone, 0), (tone, 0)])
    assert len(stitched) > int(TARGET_SAMPLE_RATE * 1.4)
    assert float(np.max(np.abs(stitched))) <= 0.96


def test_convert_wav_to_mp3_with_ffmpeg(tmp_path: Path):
    if not is_ffmpeg_available():
        pytest.skip("ffmpeg no disponible en este entorno")
    wav_path = tmp_path / "src.wav"
    mp3_path = tmp_path / "dest.mp3"
    wav_path.write_bytes(_make_wav_bytes(duration_sec=2.0, sr=24000, channels=1))

    result = convert_wav_to_mp3(wav_path, mp3_path)
    assert result.exists()
    assert result.stat().st_size > 1000
