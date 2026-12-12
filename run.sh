#!/usr/bin/env bash
set -euo pipefail

echo "========================================================"
echo "  VozLocal Studio - Arranque e Instalacion (Linux/Mac)"
echo "========================================================"

cd "$(dirname "$0")"

PY_CMD=""
for candidate in python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,11) else 1)" >/dev/null 2>&1; then
      PY_CMD="$candidate"
      break
    fi
  fi
done

if [ -z "$PY_CMD" ]; then
  echo "[ERROR] Se requiere Python 3.10 o 3.11 para Coqui XTTS-v2."
  echo "        Instala python3.11 (ej. pyenv install 3.11 o apt/brew) y vuelve a intentarlo."
  exit 1
fi

echo "[OK] Python detectado: $($PY_CMD --version) ($PY_CMD)"

if command -v ffmpeg >/dev/null 2>&1; then
  echo "[OK] ffmpeg disponible en PATH."
else
  echo "[AVISO] No se encontro ffmpeg en PATH."
  echo "        Instala ffmpeg (brew install ffmpeg / sudo apt install ffmpeg) para soportar MP3/WebM."
fi

if [ ! -x "venv/bin/python" ]; then
  echo "[INFO] Creando entorno virtual en ./venv ..."
  "$PY_CMD" -m venv venv
fi

VENV_PY="./venv/bin/python"
"$VENV_PY" -m pip install --upgrade pip >/dev/null

if ! "$VENV_PY" -c "import torch" >/dev/null 2>&1; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[OK] GPU NVIDIA detectada. Instalando PyTorch con CUDA 12.1..."
    "$VENV_PY" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
  else
    echo "[INFO] Instalando PyTorch para CPU..."
    "$VENV_PY" -m pip install torch torchaudio
  fi
fi

if ! "$VENV_PY" -c "import fastapi, TTS" >/dev/null 2>&1; then
  echo "[INFO] Instalando dependencias desde requirements.txt..."
  "$VENV_PY" -m pip install -r requirements.txt
fi

echo ""
echo "========================================================"
echo "  Servidor listo en: http://127.0.0.1:8000"
echo "  Presiona Ctrl+C para detenerlo."
echo "========================================================"
echo ""

exec "$VENV_PY" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
