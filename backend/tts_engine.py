"""Motor TTS modular e intercambiable (XTTS-v2 por defecto, con contrato para F5-TTS y modo mock)."""

from __future__ import annotations

import logging
import os
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

import numpy as np

from backend.config import DEFAULT_ENGINE, TARGET_SAMPLE_RATE
from backend.hardware import detect_hardware

logger = logging.getLogger(__name__)


class TTSEngineError(RuntimeError):
    """Error controlado del motor de síntesis TTS."""


class BaseTTSEngine(ABC):
    """Contrato abstracto para motores de clonación de voz y TTS."""

    engine_name: str
    sample_rate: int = TARGET_SAMPLE_RATE

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Indica si los pesos del modelo están cargados en memoria."""

    @property
    @abstractmethod
    def active_device(self) -> str:
        """Dispositivo en uso ('cuda' o 'cpu')."""

    @property
    @abstractmethod
    def fallback_reason(self) -> str | None:
        """Motivo si se realizó fallback a CPU."""

    @abstractmethod
    def ensure_loaded(
        self, progress_cb: Callable[[str], None] | None = None
    ) -> None:
        """Carga el modelo de forma perezosa y segura."""

    @abstractmethod
    def synthesize_chunk(
        self,
        text: str,
        speaker_wav: Path,
        language: str,
        speed: float,
        temperature: float,
    ) -> np.ndarray:
        """Sintetiza un fragmento de texto y retorna audio mono float32."""

    def get_status(self) -> dict[str, Any]:
        """Retorna el estado actual del motor."""
        return {
            "engine_name": self.engine_name,
            "sample_rate": self.sample_rate,
            "is_loaded": self.is_loaded,
            "active_device": self.active_device,
            "fallback_reason": self.fallback_reason,
        }

    def unload(self) -> None:
        """Libera recursos del modelo si aplica."""


class XTTSv2Engine(BaseTTSEngine):
    """Implementación modular de Coqui XTTS-v2 con fallback automático CUDA -> CPU."""

    engine_name = "xtts_v2"
    model_id = "tts_models/multilingual/multi-dataset/xtts_v2"
    sample_rate = TARGET_SAMPLE_RATE

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tts: Any | None = None
        self._active_device: str = "cpu"
        self._fallback_reason: str | None = None
        self._latent_cache: dict[tuple[str, float, str], tuple[Any, Any]] = {}

    @property
    def is_loaded(self) -> bool:
        return self._tts is not None

    @property
    def active_device(self) -> str:
        if self._tts is not None:
            return self._active_device
        return detect_hardware().selected_device

    @property
    def fallback_reason(self) -> str | None:
        if self._tts is not None:
            return self._fallback_reason
        return detect_hardware().fallback_reason

    def ensure_loaded(
        self, progress_cb: Callable[[str], None] | None = None
    ) -> None:
        if self._tts is not None:
            return

        with self._lock:
            if self._tts is not None:
                return

            # Aceptar licencia CPML de forma no interactiva y evitar bloqueos de torch.load >= 2.6
            os.environ.setdefault("COQUI_TOS_AGREED", "1")
            os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

            hw = detect_hardware()
            target_device = hw.selected_device
            self._fallback_reason = hw.fallback_reason

            if progress_cb:
                progress_cb(
                    f"Cargando modelo Coqui XTTS-v2 en {target_device.upper()}..."
                )

            try:
                from TTS.api import TTS  # type: ignore[import-not-found]
            except ImportError as exc:
                raise TTSEngineError(
                    "La librería 'coqui-tts' no está instalada en este entorno Python. "
                    "Ejecuta run.bat / run.sh con Python 3.10 o 3.11 para instalar el motor XTTS-v2."
                ) from exc

            try:
                tts = TTS(self.model_id).to(target_device)
                self._tts = tts
                self._active_device = target_device
                logger.info("XTTS-v2 cargado correctamente en %s", target_device)
            except Exception as exc:
                if target_device == "cuda":
                    logger.warning(
                        "Fallo al cargar XTTS-v2 en CUDA (%s); realizando fallback a CPU.",
                        exc,
                    )
                    self._clear_cuda_cache()
                    self._fallback_reason = (
                        f"Error al cargar en GPU CUDA ({exc}); fallback automático a CPU."
                    )
                    if progress_cb:
                        progress_cb(
                            "VRAM insuficiente o error CUDA; cargando XTTS-v2 en CPU..."
                        )
                    tts = TTS(self.model_id).to("cpu")
                    self._tts = tts
                    self._active_device = "cpu"
                else:
                    raise TTSEngineError(
                        f"No se pudo inicializar Coqui XTTS-v2: {exc}"
                    ) from exc

    def _clear_cuda_cache(self) -> None:
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _move_to_cpu(self, reason: str) -> None:
        if self._tts is None:
            return
        self._clear_cuda_cache()
        self._tts = self._tts.to("cpu")
        self._active_device = "cpu"
        self._fallback_reason = reason
        self._latent_cache.clear()

    def _get_or_compute_latents(
        self, xtts_model: Any, speaker_wav: Path
    ) -> tuple[Any, Any]:
        mtime = speaker_wav.stat().st_mtime
        cache_key = (str(speaker_wav), mtime, self._active_device)
        if cache_key in self._latent_cache:
            return self._latent_cache[cache_key]

        gpt_cond_latent, speaker_embedding = xtts_model.get_conditioning_latents(
            audio_path=[str(speaker_wav)]
        )
        # Mantener caché acotada
        if len(self._latent_cache) > 16:
            self._latent_cache.clear()
        self._latent_cache[cache_key] = (gpt_cond_latent, speaker_embedding)
        return gpt_cond_latent, speaker_embedding

    def _run_inference(
        self,
        text: str,
        speaker_wav: Path,
        language: str,
        speed: float,
        temperature: float,
    ) -> np.ndarray:
        assert self._tts is not None

        synthesizer = getattr(self._tts, "synthesizer", None)
        xtts_model = getattr(synthesizer, "tts_model", None) if synthesizer else None

        if (
            xtts_model is not None
            and hasattr(xtts_model, "get_conditioning_latents")
            and hasattr(xtts_model, "inference")
        ):
            gpt_cond_latent, speaker_embedding = self._get_or_compute_latents(
                xtts_model, speaker_wav
            )
            out = xtts_model.inference(
                text=text,
                language=language,
                gpt_cond_latent=gpt_cond_latent,
                speaker_embedding=speaker_embedding,
                temperature=float(temperature),
                speed=float(speed),
                repetition_penalty=5.0,
                top_k=50,
                top_p=0.85,
                enable_text_splitting=False,
            )
            wav = out["wav"] if isinstance(out, dict) else out
            return np.asarray(wav, dtype=np.float32).reshape(-1)

        # Fallback a la API de alto nivel si la versión interna difiere
        wav = self._tts.tts(
            text=text,
            speaker_wav=str(speaker_wav),
            language=language,
            speed=float(speed),
            split_sentences=False,
        )
        return np.asarray(wav, dtype=np.float32).reshape(-1)

    def synthesize_chunk(
        self,
        text: str,
        speaker_wav: Path,
        language: str,
        speed: float,
        temperature: float,
    ) -> np.ndarray:
        self.ensure_loaded()
        try:
            return self._run_inference(text, speaker_wav, language, speed, temperature)
        except RuntimeError as exc:
            err_msg = str(exc).lower()
            is_cuda_oom = "out of memory" in err_msg or "cuda" in err_msg
            if self._active_device == "cuda" and is_cuda_oom:
                logger.warning(
                    "CUDA OOM durante la síntesis (%s); moviendo modelo a CPU.", exc
                )
                self._move_to_cpu(
                    "Memoria VRAM agotada durante la síntesis; continuación automática en CPU."
                )
                return self._run_inference(
                    text, speaker_wav, language, speed, temperature
                )
            raise TTSEngineError(f"Error al sintetizar fragmento: {exc}") from exc

    def unload(self) -> None:
        with self._lock:
            self._tts = None
            self._latent_cache.clear()
            self._clear_cuda_cache()


class F5TTSEngine(BaseTTSEngine):
    """Adaptador modular reservado para integrar F5-TTS sin modificar el resto de la app."""

    engine_name = "f5_tts"
    sample_rate = TARGET_SAMPLE_RATE

    @property
    def is_loaded(self) -> bool:
        return False

    @property
    def active_device(self) -> str:
        return detect_hardware().selected_device

    @property
    def fallback_reason(self) -> str | None:
        return detect_hardware().fallback_reason

    def ensure_loaded(
        self, progress_cb: Callable[[str], None] | None = None
    ) -> None:
        raise NotImplementedError(
            "El adaptador F5TTSEngine es un punto de extensión modular. "
            "Instala 'f5-tts' e implementa ensure_loaded/synthesize_chunk para activarlo."
        )

    def synthesize_chunk(
        self,
        text: str,
        speaker_wav: Path,
        language: str,
        speed: float,
        temperature: float,
    ) -> np.ndarray:
        raise NotImplementedError("F5TTSEngine aún no está implementado.")


class MockTTSEngine(BaseTTSEngine):
    """Motor determinista ligero para pruebas automatizadas sin descargar modelos (TTS_ENGINE=mock)."""

    engine_name = "mock"
    sample_rate = TARGET_SAMPLE_RATE

    def __init__(self) -> None:
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def active_device(self) -> str:
        return "cpu"

    @property
    def fallback_reason(self) -> str | None:
        return "Modo de prueba determinista activo (TTS_ENGINE=mock)."

    def ensure_loaded(
        self, progress_cb: Callable[[str], None] | None = None
    ) -> None:
        if not self._loaded and progress_cb:
            progress_cb("Inicializando motor mock de pruebas...")
        self._loaded = True

    def synthesize_chunk(
        self,
        text: str,
        speaker_wav: Path,
        language: str,
        speed: float,
        temperature: float,
    ) -> np.ndarray:
        self.ensure_loaded()
        # Duración proporcional a la longitud del texto y velocidad
        base_sec = max(0.35, min(6.0, (len(text) * 0.045) / max(speed, 0.5)))
        num_samples = int(self.sample_rate * base_sec)
        t = np.linspace(0.0, base_sec, num=num_samples, endpoint=False, dtype=np.float32)

        # Modulación armónica suave dependiente de la temperatura para simular entonación
        freq = 165.0 + (temperature * 35.0)
        envelope = np.sin(np.pi * np.linspace(0.0, 1.0, num_samples, dtype=np.float32))
        wave = (
            0.35
            * envelope
            * (
                0.7 * np.sin(2.0 * np.pi * freq * t)
                + 0.3 * np.sin(2.0 * np.pi * (freq * 1.5) * t)
            )
        )
        return wave.astype(np.float32)


_ENGINE_LOCK = threading.Lock()
_ENGINE_INSTANCE: BaseTTSEngine | None = None


def get_tts_engine(engine_name: str | None = None) -> BaseTTSEngine:
    """Retorna la instancia singleton del motor TTS configurado."""
    global _ENGINE_INSTANCE
    selected = (engine_name or os.getenv("TTS_ENGINE", DEFAULT_ENGINE)).strip().lower()

    with _ENGINE_LOCK:
        if _ENGINE_INSTANCE is not None and _ENGINE_INSTANCE.engine_name == selected:
            return _ENGINE_INSTANCE

        if selected == "xtts_v2":
            _ENGINE_INSTANCE = XTTSv2Engine()
        elif selected == "f5_tts":
            _ENGINE_INSTANCE = F5TTSEngine()
        elif selected == "mock":
            _ENGINE_INSTANCE = MockTTSEngine()
        else:
            raise TTSEngineError(
                f"Motor TTS desconocido: '{selected}'. Opciones válidas: xtts_v2, f5_tts, mock."
            )
        return _ENGINE_INSTANCE


def reset_tts_engine() -> None:
    """Reinicia el singleton del motor TTS (útil en suites de pruebas)."""
    global _ENGINE_INSTANCE
    with _ENGINE_LOCK:
        if _ENGINE_INSTANCE is not None:
            _ENGINE_INSTANCE.unload()
        _ENGINE_INSTANCE = None
