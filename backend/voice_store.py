"""Almacenamiento persistente de perfiles de voz clonada en /voices."""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from backend.audio_utils import normalize_reference_audio
from backend.config import VOICES_DIR
from backend.schemas import VoiceProfile


class VoiceStore:
    """Gestiona perfiles de voz e índice JSON de forma atómica y thread-safe."""

    def __init__(self, voices_dir: Path | None = None) -> None:
        self.voices_dir = Path(voices_dir or VOICES_DIR)
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.voices_dir / "index.json"
        self._lock = threading.Lock()

    def _read_index(self) -> list[dict]:
        if not self.index_path.exists():
            return []
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, list) else []
        except Exception:
            return []

    def _write_index(self, items: list[dict]) -> None:
        tmp_path = self.index_path.with_suffix(".tmp.json")
        tmp_path.write_text(
            json.dumps(items, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, self.index_path)

    def list_voices(self) -> list[VoiceProfile]:
        with self._lock:
            items = self._read_index()
        profiles: list[VoiceProfile] = []
        for entry in items:
            wav_path = self.voices_dir / entry.get("filename", "")
            if wav_path.exists():
                profiles.append(VoiceProfile(**entry))
        return profiles

    def get_voice(self, voice_id: str) -> VoiceProfile | None:
        for profile in self.list_voices():
            if profile.id == voice_id:
                return profile
        return None

    def get_voice_wav_path(self, voice_id: str) -> Path | None:
        profile = self.get_voice(voice_id)
        if profile is None:
            return None
        path = self.voices_dir / profile.filename
        return path if path.exists() else None

    def create_voice(
        self,
        name: str,
        description: str,
        file_bytes: bytes,
        original_filename: str,
    ) -> VoiceProfile:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("El nombre del perfil de voz no puede estar vacío.")

        voice_id = uuid.uuid4().hex[:12]
        filename = f"voice_{voice_id}.wav"
        output_wav = self.voices_dir / filename

        meta = normalize_reference_audio(
            input_bytes=file_bytes,
            filename=original_filename,
            output_wav_path=output_wav,
        )

        profile = VoiceProfile(
            id=voice_id,
            name=clean_name[:80],
            description=description.strip()[:240],
            filename=filename,
            duration_sec=meta["duration_sec"],
            sample_rate=meta["sample_rate"],
            created_at=datetime.now(timezone.utc).isoformat(),
            warning=meta.get("warning"),
        )

        with self._lock:
            items = self._read_index()
            items.insert(0, profile.model_dump())
            self._write_index(items)

        return profile

    def delete_voice(self, voice_id: str) -> bool:
        removed_filename: str | None = None
        with self._lock:
            items = self._read_index()
            remaining: list[dict] = []
            for entry in items:
                if entry.get("id") == voice_id:
                    removed_filename = entry.get("filename")
                else:
                    remaining.append(entry)
            if removed_filename is None:
                return False
            self._write_index(remaining)

        if removed_filename:
            target = self.voices_dir / removed_filename
            if target.exists():
                target.unlink(missing_ok=True)
        return True
