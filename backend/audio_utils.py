"""Utilidades de procesamiento de audio: normalización, limpieza de silencios, crossfade y exportación."""

from __future__ import annotations

import io
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from backend.config import (
    ALLOWED_AUDIO_EXTENSIONS,
    CROSSFADE_MS,
    MAX_UPLOAD_MB,
    MAX_VOICE_DURATION_SEC,
    MIN_VOICE_DURATION_SEC,
    RECOMMENDED_MAX_VOICE_DURATION_SEC,
    SILENCE_PAD_MS,
    SILENCE_THRESHOLD_DB,
    TARGET_SAMPLE_RATE,
)
from backend.hardware import get_ffmpeg_path


class AudioProcessingError(ValueError):
    """Error controlado durante la validación o transformación de audio."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def is_ffmpeg_available() -> bool:
    """Indica si ffmpeg está disponible en el sistema."""
    return get_ffmpeg_path() is not None


def _try_import_pydub() -> Any | None:
    """Importa pydub de forma segura (en Python 3.13+ puede fallar por falta de audioop)."""
    try:
        from pydub import AudioSegment  # type: ignore[import-untyped]

        return AudioSegment
    except Exception:
        return None


def _run_ffmpeg_to_wav(input_path: Path, output_wav_path: Path, sample_rate: int) -> None:
    """Convierte cualquier formato soportado a WAV mono PCM 16-bit usando ffmpeg."""
    ffmpeg_bin = get_ffmpeg_path()
    if not ffmpeg_bin:
        raise AudioProcessingError(
            "ffmpeg_missing",
            "No se encontró ffmpeg en el sistema. Instálalo (ej. 'winget install Gyan.FFmpeg') para procesar MP3, WebM u otros formatos.",
        )

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not output_wav_path.exists():
        detail = (proc.stderr or "").strip() or "formato no soportado o archivo corrupto"
        raise AudioProcessingError(
            "decode_error",
            f"No se pudo decodificar el archivo de audio con ffmpeg: {detail}",
        )


def _decode_to_mono_float(
    input_bytes: bytes,
    filename: str,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """Decodifica bytes de audio a array float32 mono a la frecuencia objetivo."""
    if not input_bytes:
        raise AudioProcessingError("decode_error", "El archivo de audio está vacío.")

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    if len(input_bytes) > max_bytes:
        raise AudioProcessingError(
            "invalid_format",
            f"El archivo supera el límite máximo permitido de {MAX_UPLOAD_MB} MB.",
        )

    ext = Path(filename or "audio.wav").suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        allowed_str = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise AudioProcessingError(
            "invalid_format",
            f"Formato '{ext or 'desconocido'}' no admitido. Usa uno de: {allowed_str}.",
        )

    # Ruta rápida sin ffmpeg para WAV si ya está a sample_rate objetivo o re-muestreable
    if ext == ".wav":
        try:
            data, sr = sf.read(io.BytesIO(input_bytes), dtype="float32", always_2d=True)
            mono = data.mean(axis=1).astype(np.float32)
            if sr == target_sr:
                return mono, sr
            if not is_ffmpeg_available():
                return _resample_linear(mono, sr, target_sr), target_sr
        except Exception:
            # Si soundfile falla con un WAV poco estándar, intentamos con ffmpeg/pydub abajo
            pass

    # Intentar con pydub si está operativo y ffmpeg disponible
    audio_segment_cls = _try_import_pydub()
    if audio_segment_cls is not None and is_ffmpeg_available():
        try:
            fmt = ext.lstrip(".")
            seg = audio_segment_cls.from_file(io.BytesIO(input_bytes), format=fmt)
            seg = seg.set_channels(1).set_frame_rate(target_sr).set_sample_width(2)
            raw = np.frombuffer(seg.raw_data, dtype=np.int16).astype(np.float32) / 32768.0
            return raw, target_sr
        except Exception:
            # Fallback directo a CLI de ffmpeg
            pass

    if not is_ffmpeg_available():
        raise AudioProcessingError(
            "ffmpeg_missing",
            "Se requiere ffmpeg para convertir archivos MP3/WebM/OGG. Instala ffmpeg y reinicia el servidor.",
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_in = Path(tmp_dir) / f"input{ext}"
        tmp_out = Path(tmp_dir) / "normalized.wav"
        tmp_in.write_bytes(input_bytes)
        _run_ffmpeg_to_wav(tmp_in, tmp_out, target_sr)
        data, sr = sf.read(tmp_out, dtype="float32", always_2d=False)
        return np.asarray(data, dtype=np.float32), int(sr)


def _resample_linear(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Re-muestreo lineal de respaldo para archivos WAV cuando no hay ffmpeg."""
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32)
    new_len = max(1, int(round(len(audio) * target_sr / orig_sr)))
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def trim_silence(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = SILENCE_THRESHOLD_DB,
    pad_ms: int = SILENCE_PAD_MS,
) -> np.ndarray:
    """Recorta silencios excesivos al inicio y al final manteniendo un margen respiratorio."""
    if len(audio) == 0:
        return audio

    frame_len = max(1, int(sr * 0.02))  # ventanas de 20 ms
    hop_len = max(1, frame_len // 2)
    threshold_amp = float(10.0 ** (threshold_db / 20.0))

    active_frames: list[int] = []
    for idx in range(0, len(audio), hop_len):
        frame = audio[idx : idx + frame_len]
        if len(frame) == 0:
            continue
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms >= threshold_amp:
            active_frames.append(idx)

    if not active_frames:
        return np.array([], dtype=np.float32)

    pad_samples = int(sr * (pad_ms / 1000.0))
    start_sample = max(0, active_frames[0] - pad_samples)
    end_sample = min(len(audio), active_frames[-1] + frame_len + pad_samples)
    return audio[start_sample:end_sample].astype(np.float32)


def normalize_peak(audio: np.ndarray, target_dbfs: float = -1.0) -> np.ndarray:
    """Normaliza la amplitud pico al nivel dBFS indicado evitando recorte."""
    if len(audio) == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-6:
        return audio.astype(np.float32)
    target_amp = float(10.0 ** (target_dbfs / 20.0))
    return (audio * (target_amp / peak)).astype(np.float32)


def normalize_reference_audio(
    input_bytes: bytes,
    filename: str,
    output_wav_path: Path,
) -> dict[str, Any]:
    """Normaliza la muestra de voz (mono, 24 kHz, sin silencios) y valida duración."""
    audio, sr = _decode_to_mono_float(input_bytes, filename, TARGET_SAMPLE_RATE)
    trimmed = trim_silence(audio, sr, SILENCE_THRESHOLD_DB, SILENCE_PAD_MS)

    if len(trimmed) == 0:
        raise AudioProcessingError(
            "too_short",
            "No se detectó voz audible en la grabación. Verifica tu micrófono o sube un archivo con voz clara.",
        )

    duration_sec = round(len(trimmed) / float(sr), 2)
    if duration_sec < MIN_VOICE_DURATION_SEC:
        raise AudioProcessingError(
            "too_short",
            f"La muestra de voz tras limpiar silencios dura {duration_sec:.1f}s. "
            f"Se requiere un mínimo de {MIN_VOICE_DURATION_SEC:.0f} segundos (recomendado: 6 a 15 segundos).",
        )

    if duration_sec > MAX_VOICE_DURATION_SEC:
        raise AudioProcessingError(
            "too_long",
            f"La muestra dura {duration_sec:.1f}s y supera el máximo permitido de "
            f"{MAX_VOICE_DURATION_SEC:.0f} segundos. Recórtala entre 6 y 15 segundos para obtener mejor fidelidad.",
        )

    normalized = normalize_peak(trimmed, target_dbfs=-1.0)
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_wav_path), normalized, sr, subtype="PCM_16")

    warning: str | None = None
    if duration_sec > RECOMMENDED_MAX_VOICE_DURATION_SEC:
        warning = (
            f"La muestra dura {duration_sec:.1f}s; aunque es válida, el rango óptimo para "
            f"XTTS-v2 es de {MIN_VOICE_DURATION_SEC:.0f} a {RECOMMENDED_MAX_VOICE_DURATION_SEC:.0f} segundos."
        )

    return {
        "duration_sec": duration_sec,
        "sample_rate": sr,
        "warning": warning,
    }


def _apply_edge_fades(audio: np.ndarray, fade_samples: int) -> np.ndarray:
    """Aplica fade-in y fade-out coseno suave en los bordes de un fragmento."""
    if len(audio) == 0 or fade_samples <= 1:
        return audio
    n = min(fade_samples, len(audio) // 2)
    if n <= 1:
        return audio
    out = audio.copy()
    t = np.linspace(0.0, np.pi / 2.0, n, dtype=np.float32)
    fade_in = np.sin(t) ** 2
    fade_out = np.cos(t) ** 2
    out[:n] *= fade_in
    out[-n:] *= fade_out
    return out


def stitch_audio_chunks(
    chunks: list[tuple[np.ndarray, int]],
    sr: int = TARGET_SAMPLE_RATE,
    crossfade_ms: int = CROSSFADE_MS,
) -> np.ndarray:
    """Une fragmentos de voz con crossfade suave y pausas naturales entre oraciones/párrafos."""
    if not chunks:
        return np.array([], dtype=np.float32)

    fade_samples = max(1, int(sr * (crossfade_ms / 1000.0)))
    result: np.ndarray | None = None
    pending_pause_samples = 0

    for raw_chunk, pause_after_ms in chunks:
        chunk = np.asarray(raw_chunk, dtype=np.float32).reshape(-1)
        if len(chunk) == 0:
            continue

        # Limpiar silencios largos generados por el modelo manteniendo un margen de 20 ms
        cleaned = trim_silence(chunk, sr, threshold_db=-45.0, pad_ms=20)
        if len(cleaned) == 0:
            cleaned = chunk

        if result is None:
            result = _apply_edge_fades(cleaned, fade_samples)
        elif pending_pause_samples > 0:
            faded = _apply_edge_fades(cleaned, fade_samples)
            pause = np.zeros(pending_pause_samples, dtype=np.float32)
            result = np.concatenate([result, pause, faded])
        else:
            # Unión por crossfade cuando el corte ocurrió dentro de una oración
            overlap = min(fade_samples, len(result) // 3, len(cleaned) // 3)
            if overlap > 1:
                t = np.linspace(0.0, np.pi / 2.0, overlap, dtype=np.float32)
                w_out = np.cos(t) ** 2
                w_in = np.sin(t) ** 2
                blended = result[-overlap:] * w_out + cleaned[:overlap] * w_in
                result = np.concatenate([result[:-overlap], blended, cleaned[overlap:]])
            else:
                result = np.concatenate([result, cleaned])

        pending_pause_samples = max(0, int(sr * (pause_after_ms / 1000.0)))

    if result is None or len(result) == 0:
        return np.array([], dtype=np.float32)

    # Pequeño respiro final de 80 ms para cierre natural
    tail_pad = np.zeros(int(sr * 0.08), dtype=np.float32)
    result = np.concatenate([result, tail_pad])
    return normalize_peak(result, target_dbfs=-0.5)


def save_wav(audio: np.ndarray, wav_path: Path, sr: int = TARGET_SAMPLE_RATE) -> float:
    """Guarda un array float32 en WAV PCM 16-bit y devuelve la duración en segundos."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(audio, dtype=np.float32).reshape(-1)
    sf.write(str(wav_path), data, sr, subtype="PCM_16")
    return round(len(data) / float(sr), 2)


def convert_wav_to_mp3(
    wav_path: Path,
    mp3_path: Path,
    bitrate: str = "192k",
) -> Path:
    """Convierte un archivo WAV existente a MP3 usando pydub o ffmpeg CLI."""
    if not wav_path.exists():
        raise AudioProcessingError("decode_error", "El archivo WAV origen no existe.")

    if not is_ffmpeg_available():
        raise AudioProcessingError(
            "ffmpeg_missing",
            "No se puede exportar a MP3 porque ffmpeg no está instalado. Descarga el WAV o instala ffmpeg.",
        )

    mp3_path.parent.mkdir(parents=True, exist_ok=True)

    audio_segment_cls = _try_import_pydub()
    if audio_segment_cls is not None:
        try:
            seg = audio_segment_cls.from_wav(str(wav_path))
            seg.export(str(mp3_path), format="mp3", bitrate=bitrate)
            if mp3_path.exists():
                return mp3_path
        except Exception:
            pass

    ffmpeg_bin = get_ffmpeg_path()
    assert ffmpeg_bin is not None
    tmp_mp3 = mp3_path.with_suffix(".tmp.mp3")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(wav_path),
        "-codec:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        str(tmp_mp3),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not tmp_mp3.exists():
        if tmp_mp3.exists():
            tmp_mp3.unlink(missing_ok=True)
        detail = (proc.stderr or "").strip() or "error desconocido al codificar MP3"
        raise AudioProcessingError("decode_error", f"Error al convertir a MP3: {detail}")

    os.replace(tmp_mp3, mp3_path)
    return mp3_path
