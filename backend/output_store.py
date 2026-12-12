"""Caché e historial local de audios sintetizados en /outputs."""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from backend.audio_utils import convert_wav_to_mp3, save_wav
from backend.config import OUTPUTS_DIR, TARGET_SAMPLE_RATE
from backend.schemas import OutputRecord


class OutputStore:
    """Gestiona audios generados en /outputs (WAV, MP3 bajo demanda e índice JSON)."""

    def __init__(self, outputs_dir: Path | None = None) -> None:
        self.outputs_dir = Path(outputs_dir or OUTPUTS_DIR)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.outputs_dir / "index.json"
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

    def list_outputs(self) -> list[OutputRecord]:
        with self._lock:
            items = self._read_index()
        records: list[OutputRecord] = []
        for entry in items:
            wav_path = self.outputs_dir / entry.get("wav_filename", "")
            if wav_path.exists():
                records.append(OutputRecord(**entry))
        return records

    def get_output(self, output_id: str) -> OutputRecord | None:
        for rec in self.list_outputs():
            if rec.id == output_id:
                return rec
        return None

    def get_wav_path(self, output_id: str) -> Path | None:
        rec = self.get_output(output_id)
        if rec is None:
            return None
        path = self.outputs_dir / rec.wav_filename
        return path if path.exists() else None

    def save_output(
        self,
        audio: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
        *,
        voice_id: str,
        voice_name: str,
        text: str,
        language: str,
        speed: float,
        temperature: float,
        chunks_count: int,
        device_used: str,
        generate_mp3: bool = False,
    ) -> OutputRecord:
        output_id = uuid.uuid4().hex[:12]
        wav_filename = f"tts_{output_id}.wav"
        wav_path = self.outputs_dir / wav_filename
        duration_sec = save_wav(audio, wav_path, sr=sample_rate)

        mp3_filename: str | None = None
        if generate_mp3:
            mp3_candidate = f"tts_{output_id}.mp3"
            convert_wav_to_mp3(wav_path, self.outputs_dir / mp3_candidate)
            mp3_filename = mp3_candidate

        clean_text = " ".join(text.strip().split())
        preview = (
            clean_text[:117] + "..." if len(clean_text) > 120 else clean_text
        )

        record = OutputRecord(
            id=output_id,
            voice_id=voice_id,
            voice_name=voice_name,
            text_preview=preview,
            language=language,
            speed=speed,
            temperature=temperature,
            duration_sec=duration_sec,
            sample_rate=sample_rate,
            wav_filename=wav_filename,
            mp3_filename=mp3_filename,
            chunks_count=chunks_count,
            device_used=device_used,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        with self._lock:
            items = self._read_index()
            items.insert(0, record.model_dump())
            self._write_index(items)

        return record

    def ensure_mp3(self, output_id: str) -> Path | None:
        rec = self.get_output(output_id)
        if rec is None:
            return None
        wav_path = self.outputs_dir / rec.wav_filename
        if not wav_path.exists():
            return None

        mp3_filename = rec.mp3_filename or f"tts_{output_id}.mp3"
        mp3_path = self.outputs_dir / mp3_filename
        if not mp3_path.exists():
            convert_wav_to_mp3(wav_path, mp3_path)
            with self._lock:
                items = self._read_index()
                for entry in items:
                    if entry.get("id") == output_id:
                        entry["mp3_filename"] = mp3_filename
                        break
                self._write_index(items)
        return mp3_path

    def delete_output(self, output_id: str) -> bool:
        removed_wav: str | None = None
        removed_mp3: str | None = None
        with self._lock:
            items = self._read_index()
            remaining: list[dict] = []
            for entry in items:
                if entry.get("id") == output_id:
                    removed_wav = entry.get("wav_filename")
                    removed_mp3 = entry.get("mp3_filename")
                else:
                    remaining.append(entry)
            if removed_wav is None:
                return False
            self._write_index(remaining)

        for fname in (removed_wav, removed_mp3, f"tts_{output_id}.mp3"):
            if fname:
                target = self.outputs_dir / fname
                if target.exists():
                    target.unlink(missing_ok=True)
        return True
