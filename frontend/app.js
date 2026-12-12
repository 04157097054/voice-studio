(() => {
  "use strict";

  const state = {
    system: null,
    voices: [],
    outputs: [],
    selectedVoiceId: null,
    uploadedFile: null,
    recordedBlob: null,
    activeJobId: null,
    pollTimer: null,
    recorder: {
      active: false,
      stream: null,
      audioCtx: null,
      processor: null,
      analyser: null,
      chunks: [],
      sampleRate: 24000,
      startedAt: 0,
      timerId: null,
      rafId: null,
    },
  };

  const els = {
    badgeHardware: document.getElementById("badgeHardware"),
    badgeEngine: document.getElementById("badgeEngine"),
    badgeFfmpeg: document.getElementById("badgeFfmpeg"),
    systemAlert: document.getElementById("systemAlert"),

    voicesCount: document.getElementById("voicesCount"),
    voicesList: document.getElementById("voicesList"),
    voiceName: document.getElementById("voiceName"),
    voiceDesc: document.getElementById("voiceDesc"),
    voiceFormError: document.getElementById("voiceFormError"),

    tabBtns: document.querySelectorAll(".tab-btn"),
    tabUpload: document.getElementById("tabUpload"),
    tabRecord: document.getElementById("tabRecord"),

    dropZone: document.getElementById("dropZone"),
    voiceFileInput: document.getElementById("voiceFileInput"),
    dropFileLabel: document.getElementById("dropFileLabel"),
    btnSaveUploadedVoice: document.getElementById("btnSaveUploadedVoice"),

    recDot: document.getElementById("recDot"),
    recStateLabel: document.getElementById("recStateLabel"),
    recTimer: document.getElementById("recTimer"),
    micMeterFill: document.getElementById("micMeterFill"),
    btnStartRecord: document.getElementById("btnStartRecord"),
    btnStopRecord: document.getElementById("btnStopRecord"),
    recordedPreviewBox: document.getElementById("recordedPreviewBox"),
    recordedPreviewAudio: document.getElementById("recordedPreviewAudio"),
    btnSaveRecordedVoice: document.getElementById("btnSaveRecordedVoice"),

    selectedVoiceBanner: document.getElementById("selectedVoiceBanner"),
    btnSampleText: document.getElementById("btnSampleText"),
    ttsText: document.getElementById("ttsText"),
    charCount: document.getElementById("charCount"),
    chunkEstimate: document.getElementById("chunkEstimate"),
    languageSelect: document.getElementById("languageSelect"),
    speedSlider: document.getElementById("speedSlider"),
    speedValue: document.getElementById("speedValue"),
    tempSlider: document.getElementById("tempSlider"),
    tempValue: document.getElementById("tempValue"),
    btnGenerate: document.getElementById("btnGenerate"),
    ttsErrorBox: document.getElementById("ttsErrorBox"),

    progressCard: document.getElementById("progressCard"),
    progressStatusText: document.getElementById("progressStatusText"),
    progressPercent: document.getElementById("progressPercent"),
    progressBarFill: document.getElementById("progressBarFill"),

    resultPlayerCard: document.getElementById("resultPlayerCard"),
    resultMeta: document.getElementById("resultMeta"),
    mainAudioPlayer: document.getElementById("mainAudioPlayer"),
    btnDownloadWav: document.getElementById("btnDownloadWav"),
    btnDownloadMp3: document.getElementById("btnDownloadMp3"),

    outputsCount: document.getElementById("outputsCount"),
    outputsList: document.getElementById("outputsList"),
    toastContainer: document.getElementById("toastContainer"),
  };

  function showToast(message, type = "info") {
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    els.toastContainer.appendChild(toast);
    setTimeout(() => {
      toast.remove();
    }, 4200);
  }

  function extractErrorMessage(payload, fallback) {
    if (!payload) return fallback;
    if (typeof payload.detail === "string") return payload.detail;
    if (payload.detail && typeof payload.detail.message === "string") {
      return payload.detail.message;
    }
    if (Array.isArray(payload.detail) && payload.detail[0]?.msg) {
      return payload.detail[0].msg;
    }
    if (typeof payload.message === "string") return payload.message;
    return fallback;
  }

  function showInlineError(el, msg) {
    if (!msg) {
      el.textContent = "";
      el.classList.add("hidden");
      return;
    }
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function apiFetch(url, options = {}) {
    const res = await fetch(url, options);
    const contentType = res.headers.get("content-type") || "";
    const data = contentType.includes("application/json") ? await res.json() : null;
    if (!res.ok) {
      throw new Error(extractErrorMessage(data, `Error HTTP ${res.status}`));
    }
    return data;
  }

  // --- Sistema y Diagnóstico ---
  async function loadSystemStatus() {
    try {
      const sys = await apiFetch("/api/system");
      state.system = sys;

      const hw = sys.hardware;
      if (hw.selected_device === "cuda") {
        els.badgeHardware.textContent = `GPU CUDA: ${hw.gpu_name || "NVIDIA"} (${hw.total_vram_gb ?? "?"} GB)`;
        els.badgeHardware.className = "badge badge-success";
      } else {
        els.badgeHardware.textContent = "Modo CPU (Fallback seguro)";
        els.badgeHardware.className = "badge badge-warning";
      }

      els.badgeEngine.textContent = `Motor: ${sys.engine.engine_name.toUpperCase()}`;
      els.badgeEngine.className = sys.coqui_tts_installed || sys.engine.engine_name === "mock"
        ? "badge badge-success"
        : "badge badge-warning";

      els.badgeFfmpeg.textContent = sys.ffmpeg_available ? "FFmpeg: Listo" : "FFmpeg: No detectado";
      els.badgeFfmpeg.className = sys.ffmpeg_available ? "badge badge-success" : "badge badge-danger";

      const warnings = [];
      if (!sys.ffmpeg_available) {
        warnings.push("FFmpeg no está instalado en PATH: solo podrás subir WAV y descargar WAV (no MP3).");
      }
      if (!sys.coqui_tts_installed && sys.engine.engine_name === "xtts_v2") {
        warnings.push("La librería 'coqui-tts' no está instalada en este entorno Python. Ejecuta run.bat / run.sh con Python 3.10 o 3.11 para habilitar la síntesis real.");
      }
      if (hw.fallback_reason && hw.selected_device === "cpu") {
        warnings.push(hw.fallback_reason);
      }

      if (warnings.length > 0) {
        els.systemAlert.textContent = warnings.join(" ");
        els.systemAlert.classList.remove("hidden");
      } else {
        els.systemAlert.classList.add("hidden");
      }
    } catch (err) {
      els.badgeHardware.textContent = "Sin conexión con backend";
      els.badgeHardware.className = "badge badge-danger";
      showToast(`No se pudo consultar el estado del sistema: ${err.message}`, "error");
    }
  }

  // --- Perfiles de Voz ---
  async function loadVoices() {
    try {
      const data = await apiFetch("/api/voices");
      state.voices = data.voices || [];
      if (state.voices.length > 0 && !state.voices.some((v) => v.id === state.selectedVoiceId)) {
        state.selectedVoiceId = state.voices[0].id;
      }
      if (state.voices.length === 0) {
        state.selectedVoiceId = null;
      }
      renderVoices();
    } catch (err) {
      showToast(`Error cargando perfiles: ${err.message}`, "error");
    }
  }

  function renderVoices() {
    els.voicesCount.textContent = String(state.voices.length);

    const selected = state.voices.find((v) => v.id === state.selectedVoiceId);
    els.selectedVoiceBanner.textContent = selected
      ? `Voz activa: ${selected.name} (${selected.duration_sec}s)`
      : "Selecciona o crea un perfil de voz para comenzar";

    if (state.voices.length === 0) {
      els.voicesList.innerHTML = '<div class="empty-state">Aún no hay perfiles de voz guardados.</div>';
      return;
    }

    els.voicesList.innerHTML = "";
    for (const voice of state.voices) {
      const card = document.createElement("div");
      card.className = `voice-card${voice.id === state.selectedVoiceId ? " selected" : ""}`;
      card.innerHTML = `
        <div class="voice-card-top">
          <div>
            <div class="voice-name">${escapeHtml(voice.name)}</div>
            <div class="voice-meta">${voice.duration_sec}s · ${voice.sample_rate} Hz${voice.description ? " · " + escapeHtml(voice.description) : ""}</div>
          </div>
          <div class="voice-actions">
            <button type="button" class="icon-btn" data-action="preview" data-id="${voice.id}">Escuchar</button>
            <button type="button" class="icon-btn danger" data-action="delete" data-id="${voice.id}">Eliminar</button>
          </div>
        </div>
        <div class="voice-audio-inline hidden" id="voice-preview-${voice.id}"></div>
      `;

      card.addEventListener("click", (e) => {
        const btn = e.target.closest("button[data-action]");
        if (btn) return;
        state.selectedVoiceId = voice.id;
        renderVoices();
      });

      const previewBtn = card.querySelector('button[data-action="preview"]');
      previewBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const box = card.querySelector(`#voice-preview-${voice.id}`);
        if (!box.classList.contains("hidden")) {
          box.classList.add("hidden");
          box.innerHTML = "";
          return;
        }
        box.innerHTML = `<audio controls autoplay src="/api/voices/${voice.id}/audio"></audio>`;
        box.classList.remove("hidden");
      });

      const delBtn = card.querySelector('button[data-action="delete"]');
      delBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        if (!confirm(`¿Eliminar el perfil "${voice.name}"?`)) return;
        try {
          await apiFetch(`/api/voices/${voice.id}`, { method: "DELETE" });
          showToast(`Perfil "${voice.name}" eliminado.`, "success");
          await loadVoices();
        } catch (err) {
          showToast(err.message, "error");
        }
      });

      els.voicesList.appendChild(card);
    }
  }

  async function submitVoiceProfile(fileOrBlob, filename) {
    showInlineError(els.voiceFormError, null);
    const name = els.voiceName.value.trim();
    if (!name) {
      showInlineError(els.voiceFormError, "Escribe un nombre para identificar el perfil de voz.");
      els.voiceName.focus();
      return false;
    }

    const formData = new FormData();
    formData.append("name", name);
    formData.append("description", els.voiceDesc.value.trim());
    formData.append("file", fileOrBlob, filename);

    try {
      const created = await apiFetch("/api/voices", {
        method: "POST",
        body: formData,
      });
      state.selectedVoiceId = created.id;
      els.voiceName.value = "";
      els.voiceDesc.value = "";
      if (created.warning) {
        showToast(created.warning, "warning");
      } else {
        showToast(`Perfil "${created.name}" guardado (${created.duration_sec}s).`, "success");
      }
      await loadVoices();
      return true;
    } catch (err) {
      showInlineError(els.voiceFormError, err.message);
      return false;
    }
  }

  // --- Tabs ---
  els.tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      els.tabBtns.forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", b === btn ? "true" : "false");
      });
      els.tabUpload.classList.toggle("active", target === "upload");
      els.tabRecord.classList.toggle("active", target === "record");
    });
  });

  // --- Drag & Drop archivo ---
  function handleSelectedFile(file) {
    showInlineError(els.voiceFormError, null);
    if (!file) return;
    state.uploadedFile = file;
    els.dropFileLabel.textContent = `Seleccionado: ${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
    els.btnSaveUploadedVoice.disabled = false;
  }

  els.dropZone.addEventListener("click", () => els.voiceFileInput.click());
  els.dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.voiceFileInput.click();
    }
  });
  els.voiceFileInput.addEventListener("change", () => {
    if (els.voiceFileInput.files?.[0]) {
      handleSelectedFile(els.voiceFileInput.files[0]);
    }
  });
  els.dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropZone.classList.add("dragover");
  });
  els.dropZone.addEventListener("dragleave", () => {
    els.dropZone.classList.remove("dragover");
  });
  els.dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropZone.classList.remove("dragover");
    if (e.dataTransfer?.files?.[0]) {
      handleSelectedFile(e.dataTransfer.files[0]);
    }
  });

  els.btnSaveUploadedVoice.addEventListener("click", async () => {
    if (!state.uploadedFile) return;
    els.btnSaveUploadedVoice.disabled = true;
    els.btnSaveUploadedVoice.textContent = "Procesando y normalizando audio...";
    const ok = await submitVoiceProfile(state.uploadedFile, state.uploadedFile.name);
    els.btnSaveUploadedVoice.textContent = "Guardar Perfil de Voz";
    if (ok) {
      state.uploadedFile = null;
      els.voiceFileInput.value = "";
      els.dropFileLabel.textContent = "Arrastra tu muestra WAV o MP3 aquí";
      els.btnSaveUploadedVoice.disabled = true;
    } else {
      els.btnSaveUploadedVoice.disabled = false;
    }
  });

  // --- Grabación directa en WAV mono desde micrófono ---
  function encodeWavMono16(floatSamples, sampleRate) {
    const buffer = new ArrayBuffer(44 + floatSamples.length * 2);
    const view = new DataView(buffer);

    const writeString = (offset, text) => {
      for (let i = 0; i < text.length; i += 1) {
        view.setUint8(offset + i, text.charCodeAt(i));
      }
    };

    writeString(0, "RIFF");
    view.setUint32(4, 36 + floatSamples.length * 2, true);
    writeString(8, "WAVE");
    writeString(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeString(36, "data");
    view.setUint32(40, floatSamples.length * 2, true);

    let offset = 44;
    for (let i = 0; i < floatSamples.length; i += 1) {
      const clamped = Math.max(-1, Math.min(1, floatSamples[i]));
      view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
      offset += 2;
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  function formatTimer(seconds) {
    const m = String(Math.floor(seconds / 60)).padStart(2, "0");
    const s = String(Math.floor(seconds % 60)).padStart(2, "0");
    return `${m}:${s}`;
  }

  async function startRecording() {
    showInlineError(els.voiceFormError, null);
    if (!navigator.mediaDevices?.getUserMedia) {
      showInlineError(els.voiceFormError, "Tu navegador no soporta captura de micrófono.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
      });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const audioCtx = new AudioCtx();
      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;

      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      const silentGain = audioCtx.createGain();
      silentGain.gain.value = 0;

      state.recorder = {
        active: true,
        stream,
        audioCtx,
        processor,
        analyser,
        chunks: [],
        sampleRate: audioCtx.sampleRate,
        startedAt: Date.now(),
        timerId: null,
        rafId: null,
      };

      processor.onaudioprocess = (ev) => {
        if (!state.recorder.active) return;
        const input = ev.inputBuffer.getChannelData(0);
        state.recorder.chunks.push(new Float32Array(input));
      };

      source.connect(analyser);
      analyser.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(audioCtx.destination);

      els.recDot.classList.add("recording");
      els.recStateLabel.textContent = "Grabando...";
      els.btnStartRecord.classList.add("hidden");
      els.btnStopRecord.classList.remove("hidden");
      els.recordedPreviewBox.classList.add("hidden");

      state.recorder.timerId = setInterval(() => {
        const elapsed = (Date.now() - state.recorder.startedAt) / 1000;
        els.recTimer.textContent = formatTimer(elapsed);
        if (elapsed >= 25) {
          stopRecording();
        }
      }, 200);

      const dataArr = new Uint8Array(analyser.frequencyBinCount);
      const drawMeter = () => {
        if (!state.recorder.active) return;
        analyser.getByteTimeDomainData(dataArr);
        let maxDev = 0;
        for (let i = 0; i < dataArr.length; i += 1) {
          const dev = Math.abs(dataArr[i] - 128) / 128;
          if (dev > maxDev) maxDev = dev;
        }
        els.micMeterFill.style.width = `${Math.min(100, Math.round(maxDev * 220))}%`;
        state.recorder.rafId = requestAnimationFrame(drawMeter);
      };
      drawMeter();
    } catch (err) {
      showInlineError(els.voiceFormError, `No se pudo acceder al micrófono: ${err.message}`);
    }
  }

  function stopRecording() {
    if (!state.recorder.active) return;
    state.recorder.active = false;
    clearInterval(state.recorder.timerId);
    cancelAnimationFrame(state.recorder.rafId);

    const { stream, audioCtx, processor, chunks, sampleRate } = state.recorder;
    processor?.disconnect();
    stream?.getTracks().forEach((t) => t.stop());
    audioCtx?.close();

    els.recDot.classList.remove("recording");
    els.recStateLabel.textContent = "Grabación lista";
    els.micMeterFill.style.width = "0%";
    els.btnStopRecord.classList.add("hidden");
    els.btnStartRecord.classList.remove("hidden");
    els.btnStartRecord.textContent = "Volver a grabar";

    const totalLen = chunks.reduce((acc, arr) => acc + arr.length, 0);
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const arr of chunks) {
      merged.set(arr, offset);
      offset += arr.length;
    }

    const wavBlob = encodeWavMono16(merged, sampleRate);
    state.recordedBlob = wavBlob;
    els.recordedPreviewAudio.src = URL.createObjectURL(wavBlob);
    els.recordedPreviewBox.classList.remove("hidden");
  }

  els.btnStartRecord.addEventListener("click", startRecording);
  els.btnStopRecord.addEventListener("click", stopRecording);

  els.btnSaveRecordedVoice.addEventListener("click", async () => {
    if (!state.recordedBlob) return;
    els.btnSaveRecordedVoice.disabled = true;
    els.btnSaveRecordedVoice.textContent = "Guardando...";
    const ok = await submitVoiceProfile(state.recordedBlob, "grabacion_mic.wav");
    els.btnSaveRecordedVoice.disabled = false;
    els.btnSaveRecordedVoice.textContent = "Guardar grabación como Perfil";
    if (ok) {
      state.recordedBlob = null;
      els.recordedPreviewBox.classList.add("hidden");
      els.recTimer.textContent = "00:00";
      els.recStateLabel.textContent = "Listo para grabar";
      els.btnStartRecord.textContent = "Iniciar grabación";
    }
  });

  // --- Estudio de Síntesis ---
  function updateTextMetrics() {
    const text = els.ttsText.value;
    els.charCount.textContent = `${text.length.toLocaleString("es-ES")} / 20 000 caracteres`;
    const est = text.trim() ? Math.max(1, Math.ceil(text.trim().length / 190)) : 0;
    els.chunkEstimate.textContent = `${est} fragmento${est === 1 ? "" : "s"} estimados`;
  }

  els.ttsText.addEventListener("input", updateTextMetrics);
  els.speedSlider.addEventListener("input", () => {
    els.speedValue.textContent = `${Number(els.speedSlider.value).toFixed(2)}x`;
  });
  els.tempSlider.addEventListener("input", () => {
    els.tempValue.textContent = Number(els.tempSlider.value).toFixed(2);
  });

  els.btnSampleText.addEventListener("click", () => {
    els.ttsText.value =
      "¡Hola! Bienvenido a VozLocal Studio, tu estudio personal de síntesis neuronal en español.\n\n" +
      "¿Sabías que este sistema divide automáticamente textos largos respetando cada coma, cada pregunta y cada pausa entre párrafos? " +
      "De esta manera, la entonación suena fluida, cálida y completamente natural, sin depender de servidores externos.";
    updateTextMetrics();
  });

  async function generateAudio() {
    showInlineError(els.ttsErrorBox, null);
    if (!state.selectedVoiceId) {
      showInlineError(els.ttsErrorBox, "Primero crea o selecciona un perfil de voz en la columna izquierda.");
      return;
    }
    const text = els.ttsText.value.trim();
    if (!text) {
      showInlineError(els.ttsErrorBox, "Escribe un texto antes de generar el audio.");
      els.ttsText.focus();
      return;
    }

    els.btnGenerate.disabled = true;
    els.progressCard.classList.remove("hidden");
    els.progressStatusText.textContent = "Enviando solicitud...";
    els.progressPercent.textContent = "2%";
    els.progressBarFill.style.width = "2%";

    try {
      const job = await apiFetch("/api/tts/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          voice_id: state.selectedVoiceId,
          text,
          language: els.languageSelect.value,
          speed: Number(els.speedSlider.value),
          temperature: Number(els.tempSlider.value),
          output_format: "wav",
        }),
      });
      state.activeJobId = job.job_id;
      pollJob(job.job_id);
    } catch (err) {
      els.btnGenerate.disabled = false;
      els.progressCard.classList.add("hidden");
      showInlineError(els.ttsErrorBox, err.message);
    }
  }

  function pollJob(jobId) {
    clearTimeout(state.pollTimer);
    const tick = async () => {
      try {
        const job = await apiFetch(`/api/tts/jobs/${jobId}`);
        els.progressStatusText.textContent = job.message || "Procesando...";
        els.progressPercent.textContent = `${job.progress}%`;
        els.progressBarFill.style.width = `${job.progress}%`;

        if (job.status === "completed") {
          els.btnGenerate.disabled = false;
          await loadOutputs();
          const created = state.outputs.find((o) => o.id === job.output_id);
          showResultPlayer(job.output_id, created);
          showToast("¡Audio generado con éxito!", "success");
          return;
        }
        if (job.status === "failed") {
          els.btnGenerate.disabled = false;
          showInlineError(els.ttsErrorBox, job.error || job.message);
          return;
        }
        state.pollTimer = setTimeout(tick, 450);
      } catch (err) {
        els.btnGenerate.disabled = false;
        showInlineError(els.ttsErrorBox, err.message);
      }
    };
    state.pollTimer = setTimeout(tick, 350);
  }

  function showResultPlayer(outputId, record) {
    if (!outputId) return;
    els.resultPlayerCard.classList.remove("hidden");
    els.mainAudioPlayer.src = `/api/outputs/${outputId}/audio?t=${Date.now()}`;
    els.mainAudioPlayer.play().catch(() => {});
    els.btnDownloadWav.href = `/api/outputs/${outputId}/download?format=wav`;
    els.btnDownloadMp3.href = `/api/outputs/${outputId}/download?format=mp3`;
    if (record) {
      els.resultMeta.textContent = `${record.voice_name} · ${record.duration_sec}s · ${record.chunks_count} fragmentos · ${record.device_used.toUpperCase()}`;
    } else {
      els.resultMeta.textContent = "Listo para reproducir o descargar";
    }
  }

  els.btnGenerate.addEventListener("click", generateAudio);

  // --- Historial de salidas ---
  async function loadOutputs() {
    try {
      const data = await apiFetch("/api/outputs");
      state.outputs = data.outputs || [];
      renderOutputs();
    } catch (err) {
      showToast(`Error cargando historial: ${err.message}`, "error");
    }
  }

  function renderOutputs() {
    els.outputsCount.textContent = `${state.outputs.length} audio${state.outputs.length === 1 ? "" : "s"}`;
    if (state.outputs.length === 0) {
      els.outputsList.innerHTML = '<div class="empty-state">Los audios generados aparecerán aquí.</div>';
      return;
    }

    els.outputsList.innerHTML = "";
    for (const item of state.outputs) {
      const div = document.createElement("div");
      div.className = "output-item";
      div.innerHTML = `
        <div class="output-item-top">
          <div>
            <div class="output-preview">${escapeHtml(item.text_preview)}</div>
            <div class="output-sub">${escapeHtml(item.voice_name)} · ${item.duration_sec}s · ${item.language.toUpperCase()} · ${item.speed}x</div>
          </div>
          <div class="output-actions">
            <button type="button" class="icon-btn" data-action="play">Reproducir</button>
            <a class="icon-btn" href="/api/outputs/${item.id}/download?format=wav" download>WAV</a>
            <a class="icon-btn" href="/api/outputs/${item.id}/download?format=mp3" download>MP3</a>
            <button type="button" class="icon-btn danger" data-action="delete">Eliminar</button>
          </div>
        </div>
      `;

      div.querySelector('button[data-action="play"]').addEventListener("click", () => {
        showResultPlayer(item.id, item);
      });

      div.querySelector('button[data-action="delete"]').addEventListener("click", async () => {
        try {
          await apiFetch(`/api/outputs/${item.id}`, { method: "DELETE" });
          await loadOutputs();
          showToast("Audio eliminado del caché.", "success");
        } catch (err) {
          showToast(err.message, "error");
        }
      });

      els.outputsList.appendChild(div);
    }
  }

  // Inicialización
  updateTextMetrics();
  loadSystemStatus();
  loadVoices();
  loadOutputs();
})();
