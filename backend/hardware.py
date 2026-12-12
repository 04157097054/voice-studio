"""Detección automática de GPU NVIDIA/CUDA, VRAM y fallback seguro a CPU."""

from __future__ import annotations

import importlib.util
import shutil

from backend.config import FORCE_DEVICE, MIN_CUDA_VRAM_GB, MIN_FREE_VRAM_GB
from backend.schemas import HardwareInfo


def get_ffmpeg_path() -> str | None:
    """Retorna la ruta de ffmpeg si está disponible en PATH."""
    return shutil.which("ffmpeg")


def check_coqui_tts_installed() -> bool:
    """Verifica sin importar todo el paquete si coqui-tts está instalado."""
    return importlib.util.find_spec("TTS") is not None


def detect_hardware() -> HardwareInfo:
    """Detecta GPU CUDA compatible y VRAM disponible, con fallback seguro a CPU."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return HardwareInfo(
            selected_device="cpu",
            torch_installed=False,
            cuda_available=False,
            fallback_reason=(
                "PyTorch no está instalado en este entorno; usando modo CPU por defecto."
            ),
        )
    except Exception as exc:
        return HardwareInfo(
            selected_device="cpu",
            torch_installed=False,
            cuda_available=False,
            fallback_reason=f"No se pudo inicializar PyTorch ({exc}); usando CPU.",
        )

    if FORCE_DEVICE == "cpu":
        return HardwareInfo(
            selected_device="cpu",
            torch_installed=True,
            cuda_available=bool(torch.cuda.is_available()),
            fallback_reason="Ejecución forzada en CPU mediante variable FORCE_DEVICE=cpu.",
        )

    try:
        cuda_ok = bool(torch.cuda.is_available())
    except Exception as exc:
        return HardwareInfo(
            selected_device="cpu",
            torch_installed=True,
            cuda_available=False,
            fallback_reason=f"Error al consultar CUDA ({exc}); usando CPU.",
        )

    if not cuda_ok:
        return HardwareInfo(
            selected_device="cpu",
            torch_installed=True,
            cuda_available=False,
            fallback_reason="No se detectó GPU NVIDIA compatible con CUDA; usando CPU.",
        )

    try:
        device_idx = 0
        props = torch.cuda.get_device_properties(device_idx)
        gpu_name = str(props.name)
        total_vram_gb = round(props.total_memory / (1024**3), 2)
        compute_cap = f"{props.major}.{props.minor}"

        free_vram_gb: float | None = None
        try:
            free_bytes, _total_bytes = torch.cuda.mem_get_info(device_idx)
            free_vram_gb = round(free_bytes / (1024**3), 2)
        except Exception:
            free_vram_gb = None

        if FORCE_DEVICE == "cuda":
            return HardwareInfo(
                selected_device="cuda",
                torch_installed=True,
                cuda_available=True,
                gpu_name=gpu_name,
                total_vram_gb=total_vram_gb,
                free_vram_gb=free_vram_gb,
                compute_capability=compute_cap,
                fallback_reason=None,
            )

        if total_vram_gb < MIN_CUDA_VRAM_GB:
            return HardwareInfo(
                selected_device="cpu",
                torch_installed=True,
                cuda_available=True,
                gpu_name=gpu_name,
                total_vram_gb=total_vram_gb,
                free_vram_gb=free_vram_gb,
                compute_capability=compute_cap,
                fallback_reason=(
                    f"La GPU {gpu_name} tiene {total_vram_gb:.2f} GB de VRAM "
                    f"(mínimo recomendado {MIN_CUDA_VRAM_GB:.1f} GB para XTTS-v2); "
                    "usando CPU para evitar errores de memoria."
                ),
            )

        if free_vram_gb is not None and free_vram_gb < MIN_FREE_VRAM_GB:
            return HardwareInfo(
                selected_device="cpu",
                torch_installed=True,
                cuda_available=True,
                gpu_name=gpu_name,
                total_vram_gb=total_vram_gb,
                free_vram_gb=free_vram_gb,
                compute_capability=compute_cap,
                fallback_reason=(
                    f"VRAM libre insuficiente en {gpu_name} ({free_vram_gb:.2f} GB "
                    f"disponibles, se requieren {MIN_FREE_VRAM_GB:.1f} GB); usando CPU."
                ),
            )

        return HardwareInfo(
            selected_device="cuda",
            torch_installed=True,
            cuda_available=True,
            gpu_name=gpu_name,
            total_vram_gb=total_vram_gb,
            free_vram_gb=free_vram_gb,
            compute_capability=compute_cap,
            fallback_reason=None,
        )
    except Exception as exc:
        return HardwareInfo(
            selected_device="cpu",
            torch_installed=True,
            cuda_available=True,
            fallback_reason=f"No se pudo inspeccionar la GPU CUDA ({exc}); usando CPU.",
        )
