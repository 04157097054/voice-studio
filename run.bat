@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

echo ========================================================
echo   VozLocal Studio - Arranque e Instalacion (Windows)
echo ========================================================
echo.

cd /d "%~dp0"

set "PY_EXE="
set "PY_ARG="
py -3.11 -c "import sys" >nul 2>&1
if %errorlevel%==0 (
    set "PY_EXE=py"
    set "PY_ARG=-3.11"
) else (
    py -3.10 -c "import sys" >nul 2>&1
    if %errorlevel%==0 (
        set "PY_EXE=py"
        set "PY_ARG=-3.10"
    ) else (
        python -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,11) else 1)" >nul 2>&1
        if %errorlevel%==0 (
            set "PY_EXE=python"
        ) else (
            for %%P in (
                "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
                "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
                "C:\Python311\python.exe"
                "C:\Program Files\Python311\python.exe"
            ) do (
                if not defined PY_EXE if exist %%P (
                    set "PY_EXE=%%~P"
                )
            )
        )
    )
)

if not defined PY_EXE (
    echo [ERROR] Se requiere Python 3.10 o 3.11 para ejecutar Coqui XTTS-v2.
    echo         Tu sistema no tiene Python 3.10/3.11 disponible en PATH o via 'py'.
    echo.
    echo Instala Python 3.11 ejecutando uno de estos comandos:
    echo   winget install Python.Python.3.11
    echo   o: pymanager install 3.11
    echo.
    pause
    exit /b 1
)

for /f "delims=" %%v in ('"%PY_EXE%" %PY_ARG% -c "import sys; print(sys.version.split()[0])"') do set "PY_VER=%%v"
echo [OK] Python detectado: %PY_VER% ("%PY_EXE%" %PY_ARG%)

where ffmpeg >nul 2>&1
if %errorlevel% neq 0 (
    echo [AVISO] No se encontro ffmpeg en PATH.
    echo         Podras usar archivos WAV, pero necesitaras ffmpeg para MP3/WebM.
    echo         Instalacion rapida: winget install Gyan.FFmpeg
    echo.
) else (
    echo [OK] ffmpeg disponible en PATH.
)

if not exist "venv\Scripts\python.exe" (
    echo [INFO] Creando entorno virtual en .\venv ...
    "%PY_EXE%" %PY_ARG% -m venv venv
    if errorlevel 1 (
        echo [ERROR] No se pudo crear el entorno virtual.
        pause
        exit /b 1
    )
)

set "VENV_PY=venv\Scripts\python.exe"

echo [INFO] Actualizando pip...
"%VENV_PY%" -m pip install --upgrade pip >nul 2>&1

"%VENV_PY%" -c "import torch" >nul 2>&1
if %errorlevel% neq 0 (
    echo [INFO] Comprobando GPU NVIDIA para instalar PyTorch adecuado...
    nvidia-smi >nul 2>&1
    if %errorlevel%==0 (
        echo [OK] GPU NVIDIA detectada. Instalando PyTorch con soporte CUDA 12.1...
        "%VENV_PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
    ) else (
        echo [INFO] Sin GPU NVIDIA detectada. Instalando PyTorch para CPU...
        "%VENV_PY%" -m pip install torch torchaudio
    )
)

"%VENV_PY%" -c "import fastapi, TTS" >nul 2>&1
if %errorlevel% neq 0 (
    echo [INFO] Instalando dependencias de requirements.txt...
    "%VENV_PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Fallo la instalacion de dependencias. Revisa tu conexion o Python 3.10/3.11.
        pause
        exit /b 1
    )
) else (
    echo [OK] Dependencias principales ya instaladas.
)

echo.
echo ========================================================
echo   Servidor listo en: http://127.0.0.1:8000
echo   Presiona Ctrl+C para detenerlo.
echo ========================================================
echo.

"%VENV_PY%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
