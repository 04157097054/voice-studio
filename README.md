# VozLocal Studio

Aplicación local **clean-room** y 100% **open-source** para clonación de voz y síntesis de texto a voz (TTS) natural en español, inspirada en el flujo de trabajo de un estudio de voz moderno.

## Características principales

- **Clonación de voz desde muestra corta (6–15 s)**: sube un archivo WAV/MP3 o graba directamente desde tu micrófono en la interfaz web.
- **Limpieza y normalización automática**: convierte las muestras a **mono 24 kHz**, recorta silencios excesivos al inicio y al final con margen respiratorio y valida duración mínima/máxima.
- **Segmentación inteligente en español**: respeta párrafos, signos de puntuación españoles (`¿?`, `¡!`), abreviaturas (`Sr.`, `Dr.`, `etc.`) y decimales, uniendo cada fragmento con **crossfade suave** y pausas naturales.
- **Detección automática de hardware + fallback seguro**: usa GPU NVIDIA CUDA si cumple el umbral mínimo de VRAM (`MIN_CUDA_VRAM_GB=3.5` por defecto); de lo contrario —o si ocurre un `OutOfMemoryError` durante la inferencia— cambia automáticamente a **CPU** sin errores fatales.
- **Arquitectura modular (`backend/tts_engine.py`)**: implementa `BaseTTSEngine` con `XTTSv2Engine` (Coqui XTTS-v2) por defecto y adaptador preparado `F5TTSEngine` para intercambiar el motor sin reescribir la aplicación.
- **Gestión local**: perfiles guardados en `voices/` y caché de audios generados en `outputs/` con reproducción integrada y descarga en **WAV** o **MP3**.

---

## Estructura del proyecto

```text
voice-studio/
├── backend/
│   ├── main.py              # App FastAPI, static files y lifespan
│   ├── config.py            # Rutas, límites y configuración
│   ├── schemas.py           # Modelos Pydantic v2
│   ├── hardware.py          # Detección CUDA/VRAM + fallback CPU
│   ├── audio_utils.py       # Normalización, trim de silencios, crossfade y MP3
│   ├── text_chunker.py      # Segmentación prosódica en español
│   ├── tts_engine.py        # BaseTTSEngine, XTTSv2Engine, F5TTSEngine, MockTTSEngine
│   ├── voice_store.py       # Gestor persistente de perfiles (/voices)
│   ├── output_store.py      # Caché de resultados (/outputs)
│   ├── job_manager.py       # Cola secuencial con progreso en tiempo real
│   └── routers/             # Endpoints REST (/api/system, /api/voices, /api/tts, /api/outputs)
├── frontend/
│   ├── index.html           # Interfaz web en modo oscuro
│   ├── styles.css
│   └── app.js               # Grabador WAV en navegador + polling de progreso
├── voices/                  # Perfiles de voz normalizados
├── outputs/                 # Audios generados en WAV/MP3
├── tests/                   # Suite pytest (chunker, audio y API end-to-end)
├── requirements.txt         # Dependencias completas (Python 3.10 / 3.11)
├── requirements-core.txt    # Dependencias ligeras para API y pruebas
├── run.bat                  # Arranque automático en Windows
└── run.sh                   # Arranque automático en Linux / macOS
```

---

## Requisitos e instalación

1. **Python 3.10 o 3.11** (requerido por `coqui-tts`):
   - En Windows: `winget install Python.Python.3.11` (o `pymanager install 3.11`).
2. **FFmpeg** (requerido para decodificar MP3/WebM y exportar MP3):
   - En Windows: `winget install Gyan.FFmpeg`
   - En Ubuntu/Debian: `sudo apt install ffmpeg`
   - En macOS: `brew install ffmpeg`

### Arranque rápido

- **Windows**: haz doble clic o ejecuta en terminal:
  ```bat
  run.bat
  ```
- **Linux / macOS**:
  ```bash
  chmod +x run.sh
  ./run.sh
  ```

Luego abre **http://127.0.0.1:8000** en tu navegador.

> **Nota sobre GPU de 4 GB VRAM (ej. GTX 1050 Ti):** XTTS-v2 requiere ~3.5–4.0 GB de VRAM para ejecutarse cómodamente en GPU. Si tu sistema tiene memoria ocupada por el escritorio o lanza `OutOfMemoryError`, el motor cambiará automáticamente a CPU. Puedes forzar cualquiera de los modos con `FORCE_DEVICE=cpu` o `FORCE_DEVICE=cuda`.

---

## Cómo cambiar de motor TTS (ej. F5-TTS)

`backend/tts_engine.py` define la interfaz `BaseTTSEngine`:
1. Implementa `ensure_loaded()` y `synthesize_chunk()` dentro de `F5TTSEngine` (u otra subclase nueva).
2. Registra el nombre del motor en `get_tts_engine()`.
3. Arranca con `TTS_ENGINE=f5_tts`.

---

## Licencia del modelo

El código de esta aplicación se entrega bajo diseño limpio (*clean-room*). Al usar **Coqui XTTS-v2** por primera vez, el modelo se descarga localmente bajo los términos de la **Coqui Public Model License (CPML)** (uso no comercial salvo licencia comercial con Coqui).
