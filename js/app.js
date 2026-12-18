(function (global) {
  "use strict";

  const VisionMate = (global.VisionMate = global.VisionMate || {});

  const STORAGE_KEY = "visionmate_prefs_v1";

  /**
   * Coordinates UI controls, keyboard shortcuts, live YOLO26n detection loop,
   * automatic object announcements, targeted OCR reading, offline SW, and voice commands.
   */
  class VisionMateApp {
    constructor() {
      this.els = {
        video: document.getElementById("camera-video"),
        canvas: document.getElementById("overlay-canvas"),
        placeholder: document.getElementById("camera-placeholder"),
        hazardBanner: document.getElementById("hazard-banner"),
        hazardBannerText: document.getElementById("hazard-banner-text"),

        badgeModel: document.getElementById("badge-model"),
        badgeCamera: document.getElementById("badge-camera"),
        badgeVoice: document.getElementById("badge-voice"),
        badgeSpeech: document.getElementById("badge-speech"),
        badgeOffline: document.getElementById("badge-offline"),
        cameraLabel: document.getElementById("camera-label"),
        detectionStatus: document.getElementById("detection-status"),
        fpsLabel: document.getElementById("fps-label"),
        speechStatusChip: document.getElementById("speech-status-chip"),
        ocrStatus: document.getElementById("ocr-status"),

        btnStartHero: document.getElementById("btn-start-camera-hero"),
        btnStartCamera: document.getElementById("btn-start-camera"),
        btnStopCamera: document.getElementById("btn-stop-camera"),
        btnDescribe: document.getElementById("btn-describe"),
        btnIdentify: document.getElementById("btn-identify"),
        btnReadText: document.getElementById("btn-read-text"),
        btnToggleMonitoring: document.getElementById("btn-toggle-monitoring"),
        btnToggleVoice: document.getElementById("btn-toggle-voice"),
        btnSwitchCamera: document.getElementById("btn-switch-camera"),
        btnCheckHazards: document.getElementById("btn-check-hazards"),
        btnRepeat: document.getElementById("btn-repeat"),
        btnStopSpeech: document.getElementById("btn-stop-speech"),
        btnContrast: document.getElementById("btn-contrast"),
        btnHelp: document.getElementById("btn-help"),
        btnCloseHelp: document.getElementById("btn-close-help"),
        btnClearHistory: document.getElementById("btn-clear-history"),

        latestAnnouncement: document.getElementById("latest-announcement"),
        voiceTranscriptBox: document.getElementById("voice-transcript-box"),
        voiceTranscriptText: document.getElementById("voice-transcript-text"),
        detectionsList: document.getElementById("detections-list"),
        detectionCount: document.getElementById("detection-count"),
        historyList: document.getElementById("history-list"),

        speechRate: document.getElementById("speech-rate"),
        speechRateVal: document.getElementById("speech-rate-val"),
        confidenceThreshold: document.getElementById("confidence-threshold"),
        confidenceVal: document.getElementById("confidence-val"),
        voiceSelect: document.getElementById("voice-select"),
        toggleEarcons: document.getElementById("toggle-earcons"),
        toggleHazardsOnly: document.getElementById("toggle-hazards-only"),

        helpPanel: document.getElementById("help-panel"),
      };

      this.audio = new VisionMate.AudioManager();
      this.camera = new VisionMate.CameraManager(this.els.video);
      this.vision = new VisionMate.VisionEngine(this.els.video, this.els.canvas);
      this.ocr = new VisionMate.OcrEngine();
      this.voice = new VisionMate.VoiceAssistant(this.audio);

      this.monitoringEnabled = false;
      this.detectionTimer = null;
      this.isDetectingFrame = false;
      this.hazardBannerTimer = null;
      this.historyItems = [];
      this.swReady = false;
    }

    async init() {
      this._loadPreferences();
      this._bindEvents();
      this._wireCallbacks();
      this._updateControlStates();
      this._registerServiceWorker();

      try {
        await this.vision.loadModel();
        const accel = this.vision.device === "webgpu" ? "WebGPU" : "WASM";
        this._setPill(this.els.badgeModel, `YOLO26n: Ready (${accel})`, "ready");
        this._updateOfflineBadge();
      } catch (err) {
        this._setPill(this.els.badgeModel, "YOLO26n: Unavailable", "error");
        this.announce(err.message, { priority: "command" });
      }
    }

    async _registerServiceWorker() {
      if (!("serviceWorker" in navigator) || !/^https?:$/.test(global.location.protocol)) {
        this._setPill(this.els.badgeOffline, "Offline: Browser Cache", "idle");
        return;
      }

      try {
        const reg = await navigator.serviceWorker.register("./sw.js", { scope: "./" });
        if (reg.active || navigator.serviceWorker.controller) {
          this.swReady = true;
        }
        reg.addEventListener("updatefound", () => {
          const worker = reg.installing;
          if (!worker) return;
          worker.addEventListener("statechange", () => {
            if (worker.state === "activated") {
              this.swReady = true;
              this._updateOfflineBadge();
            }
          });
        });
        this._updateOfflineBadge();
      } catch (_err) {
        this._updateOfflineBadge();
      }
    }

    _updateOfflineBadge() {
      const online = typeof navigator !== "undefined" ? navigator.onLine : true;
      if (!online) {
        this._setPill(
          this.els.badgeOffline,
          this.vision.modelCached ? "Offline Mode (Cached)" : "Offline",
          this.vision.modelCached ? "ready" : "error"
        );
        return;
      }

      if (this.vision.modelCached && this.swReady) {
        this._setPill(this.els.badgeOffline, "Offline: Ready", "ready");
      } else if (this.vision.modelCached) {
        this._setPill(this.els.badgeOffline, "Offline: Model Cached", "ready");
      } else {
        this._setPill(this.els.badgeOffline, "Offline: Caching…", "loading");
      }
    }

    _wireCallbacks() {
      this.vision.onStatus = (status) => {
        if (!status) return;
        if (status.state === "loading") {
          this._setPill(this.els.badgeModel, status.label || "YOLO26n: Loading…", "loading");
        } else if (status.state === "ready") {
          this._setPill(this.els.badgeModel, status.label, "ready");
          this._updateOfflineBadge();
        } else if (status.state === "error") {
          this._setPill(this.els.badgeModel, status.label || "YOLO26n: Error", "error");
        }
      };

      this.audio.onVoicesLoaded = (voices) => this._populateVoices(voices);
      this.audio.onSpeakingChange = (speaking) => {
        if (speaking) {
          this._setPill(this.els.badgeSpeech, "Voice Output: Speaking", "speaking");
          this.els.speechStatusChip.textContent = "Speech: Speaking";
        } else {
          this._setPill(this.els.badgeSpeech, "Voice Output: Idle", "idle");
          this.els.speechStatusChip.textContent = "Speech: Idle";
        }
      };
      this.audio.onAnnounce = (text, meta) => {
        this.els.latestAnnouncement.textContent = text;
        if (meta.recordHistory) {
          this._pushHistory(text, meta.priority);
        }
      };

      this.ocr.onStatus = (status) => {
        this.els.ocrStatus.textContent = status;
      };

      this.voice.onStatusChange = (status) => {
        if (status === "listening") {
          this._setPill(this.els.badgeVoice, "Voice Input: Listening", "ready");
          this.els.btnToggleVoice.setAttribute("aria-pressed", "true");
          this.els.btnToggleVoice.setAttribute("aria-label", "Stop listening for voice commands");
          this.els.btnToggleVoice.querySelector(".btn-title").textContent = "Stop Listening";
        } else if (status === "error") {
          this._setPill(this.els.badgeVoice, "Voice Input: Blocked", "error");
          this.els.btnToggleVoice.setAttribute("aria-pressed", "false");
          this.els.btnToggleVoice.setAttribute("aria-label", "Start listening for voice commands");
          this.els.btnToggleVoice.querySelector(".btn-title").textContent = "Start Listening";
        } else {
          this._setPill(this.els.badgeVoice, "Voice Input: Off", "idle");
          this.els.btnToggleVoice.setAttribute("aria-pressed", "false");
          this.els.btnToggleVoice.setAttribute("aria-label", "Start listening for voice commands");
          this.els.btnToggleVoice.querySelector(".btn-title").textContent = "Start Listening";
        }
      };

      this.voice.onTranscript = (transcript) => {
        this.els.voiceTranscriptBox.classList.remove("hidden");
        this.els.voiceTranscriptText.textContent = `"${transcript}"`;
      };

      this.voice.onError = (msg) => {
        this.announce(msg, { priority: "command" });
      };

      this.voice.onCommand = (intent, transcript) => {
        this._handleVoiceIntent(intent, transcript);
      };

      global.addEventListener("online", () => this._updateOfflineBadge());
      global.addEventListener("offline", () => this._updateOfflineBadge());
    }

    _bindEvents() {
      this.els.btnStartHero.addEventListener("click", () => this.startCameraAndAssistant());
      this.els.btnStartCamera.addEventListener("click", () => this.startCameraAndAssistant());
      this.els.btnStopCamera.addEventListener("click", () => this.stopCamera());
      this.els.btnSwitchCamera.addEventListener("click", () => this.switchCamera());

      this.els.btnDescribe.addEventListener("click", () => this.runSceneCommand("describe"));
      this.els.btnIdentify.addEventListener("click", () => this.runSceneCommand("identify"));
      this.els.btnCheckHazards.addEventListener("click", () => this.runSceneCommand("hazards"));
      this.els.btnReadText.addEventListener("click", () => this.readTextFromCamera());

      this.els.btnToggleMonitoring.addEventListener("click", () => this.toggleMonitoring());
      this.els.btnToggleVoice.addEventListener("click", () => this.toggleVoice());

      this.els.btnRepeat.addEventListener("click", () => this.audio.repeatLast());
      this.els.btnStopSpeech.addEventListener("click", () => this.audio.stop());

      this.els.btnContrast.addEventListener("click", () => this.toggleHighContrast());
      this.els.btnHelp.addEventListener("click", () => this.toggleHelp(true));
      this.els.btnCloseHelp.addEventListener("click", () => this.toggleHelp(false));
      this.els.btnClearHistory.addEventListener("click", () => this._clearHistory());

      this.els.speechRate.addEventListener("input", (e) => {
        this.audio.setRate(e.target.value);
        this.els.speechRateVal.textContent = `${Number(e.target.value).toFixed(1)}x`;
        this._savePreferences();
      });

      this.els.confidenceThreshold.addEventListener("input", (e) => {
        const val = Number(e.target.value);
        this.vision.setMinConfidence(val);
        this.els.confidenceVal.textContent = `${Math.round(val * 100)}%`;
        this._savePreferences();
      });

      this.els.voiceSelect.addEventListener("change", (e) => {
        this.audio.setVoice(e.target.value);
        this._savePreferences();
      });

      this.els.toggleEarcons.addEventListener("change", (e) => {
        this.audio.setEarconsEnabled(e.target.checked);
        this._savePreferences();
      });

      this.els.toggleHazardsOnly.addEventListener("change", () => {
        this._savePreferences();
      });

      document.addEventListener("keydown", (e) => this._handleKeydown(e));
    }

    _handleKeydown(e) {
      const tag = e.target && e.target.tagName ? e.target.tagName.toLowerCase() : "";
      if (tag === "input" || tag === "select" || tag === "textarea") {
        if (e.key === "Escape") {
          this.audio.stop();
        }
        return;
      }

      if (e.key === "Escape") {
        if (!this.els.helpPanel.classList.contains("hidden")) {
          this.toggleHelp(false);
        } else {
          this.audio.stop();
        }
        return;
      }

      if (e.ctrlKey || e.metaKey || e.altKey) return;

      const key = e.key.toLowerCase();
      if (key === "d") {
        e.preventDefault();
        this.runSceneCommand("describe");
      } else if (key === "i") {
        e.preventDefault();
        this.runSceneCommand("identify");
      } else if (key === "r") {
        e.preventDefault();
        this.readTextFromCamera();
      } else if (key === "h") {
        e.preventDefault();
        this.runSceneCommand("hazards");
      } else if (key === "m") {
        e.preventDefault();
        this.toggleMonitoring();
      } else if (key === "v") {
        e.preventDefault();
        this.toggleVoice();
      } else if (key === "c") {
        e.preventDefault();
        this.switchCamera();
      } else if (key === "p") {
        e.preventDefault();
        this.audio.repeatLast();
      }
    }

    async startCameraAndAssistant() {
      if (this.camera.isActive) return;
      const started = await this.startCamera();
      if (started && !this.monitoringEnabled) {
        this.setMonitoring(true, { silent: true });
      }
      if (started) {
        this.announce(
          "VisionMate camera is active and automatic object announcements are on. Say What can you see, Is there a chair nearby, or Read text at any time.",
          { priority: "command", earcon: "success" }
        );
      }
    }

    async startCamera() {
      try {
        this._setPill(this.els.badgeCamera, "Camera: Starting…", "loading");
        const label = await this.camera.start();
        this.els.placeholder.classList.add("hidden");
        this.els.cameraLabel.textContent = label;
        this.els.detectionStatus.textContent = this.vision.modelReady
          ? "Detection: Running"
          : "Detection: Waiting for model…";
        this._setPill(this.els.badgeCamera, "Camera: Active", "ready");
        this._updateControlStates();
        this._startDetectionLoop();
        return true;
      } catch (err) {
        this._setPill(this.els.badgeCamera, "Camera: Error", "error");
        this.els.detectionStatus.textContent = "Detection: Camera error";
        this.announce(
          `Unable to access camera. ${err && err.message ? err.message : "Please check camera permissions."}`,
          { priority: "command" }
        );
        return false;
      }
    }

    stopCamera() {
      if (!this.camera.isActive) return;
      this._stopDetectionLoop();
      this.setMonitoring(false, { silent: true });
      this.camera.stop();
      this.vision.resetTracking();
      this.els.placeholder.classList.remove("hidden");
      this.els.cameraLabel.textContent = "No camera active";
      this.els.detectionStatus.textContent = "Detection: Idle";
      this.els.fpsLabel.textContent = "0 detections";
      this._setPill(this.els.badgeCamera, "Camera: Off", "idle");
      this._renderDetections([]);
      this._updateControlStates();
      this.announce("Camera stopped.", { priority: "command" });
    }

    async switchCamera() {
      if (!this.camera.isActive) {
        this.announce("Start the camera before switching cameras.", { priority: "command" });
        return;
      }
      try {
        this.vision.resetTracking();
        const label = await this.camera.switchCamera();
        this.els.cameraLabel.textContent = label;
        this.announce(`Switched to ${label}.`, { priority: "command", earcon: "click" });
      } catch (err) {
        this.announce(`Could not switch camera. ${err.message || ""}`, { priority: "command" });
      }
    }

    _startDetectionLoop() {
      this._stopDetectionLoop();
      const tick = async () => {
        if (!this.camera.isActive) return;

        if (!document.hidden && !this.isDetectingFrame && this.vision.modelReady) {
          this.isDetectingFrame = true;
          try {
            const detections = await this.vision.detectFrame();
            this._renderDetections(detections);
            const backendLabel = this.vision.device === "webgpu" ? "WebGPU" : "WASM";
            this.els.detectionStatus.textContent = `Running · ${backendLabel} (${this.vision.lastInferenceMs} ms)`;

            if (this.monitoringEnabled) {
              const alert = this.vision.evaluateMonitoringAnnouncement({
                hazardsOnly: this.els.toggleHazardsOnly.checked,
              });
              if (alert) {
                if (alert.isHazard) {
                  this._showHazardBanner(alert.text);
                }
                this.announce(alert.text, {
                  priority: alert.isHazard ? "hazard" : "ambient",
                });
              }
            }
          } catch (_err) {
            this.els.detectionStatus.textContent = "Detection: Retrying…";
          } finally {
            this.isDetectingFrame = false;
          }
        }

        if (this.camera.isActive) {
          const intervalMs = this.vision.device === "webgpu" ? 280 : 600;
          this.detectionTimer = global.setTimeout(tick, intervalMs);
        }
      };

      tick();
    }

    _stopDetectionLoop() {
      if (this.detectionTimer) {
        global.clearTimeout(this.detectionTimer);
        this.detectionTimer = null;
      }
      this.isDetectingFrame = false;
    }

    toggleMonitoring() {
      if (!this.camera.isActive) {
        this.announce("Please start the camera before enabling automatic object announcements.", {
          priority: "command",
        });
        return;
      }
      this.setMonitoring(!this.monitoringEnabled);
    }

    setMonitoring(enabled, options = {}) {
      this.monitoringEnabled = Boolean(enabled);
      this.els.btnToggleMonitoring.setAttribute("aria-pressed", String(this.monitoringEnabled));
      this.els.btnToggleMonitoring.querySelector(".btn-title").textContent = this.monitoringEnabled
        ? "Auto-Announce: On"
        : "Auto-Announce: Off";

      if (!options.silent) {
        this.announce(
          this.monitoringEnabled
            ? "Automatic object announcements enabled. I will announce new objects and hazards."
            : "Automatic object announcements paused.",
          { priority: "command", earcon: "click" }
        );
      }
    }

    toggleVoice() {
      if (this.voice.enabled) {
        this.voice.stop();
        this.announce("Voice commands turned off.", { priority: "command" });
      } else {
        try {
          this.voice.start();
          this.announce(
            "Listening for voice commands. Ask What can you see, Is there a chair nearby, or Read text.",
            { priority: "command", earcon: "listen" }
          );
        } catch (err) {
          this.announce(err.message, { priority: "command" });
        }
      }
    }

    async _ensureFreshDetections() {
      if (!this.isDetectingFrame && this.vision.modelReady) {
        this.isDetectingFrame = true;
        try {
          const detections = await this.vision.detectFrame();
          this._renderDetections(detections);
        } finally {
          this.isDetectingFrame = false;
        }
      }
    }

    async runSceneCommand(mode) {
      if (!this.camera.isActive) {
        this.announce("The camera is off. Please start the camera first.", { priority: "command" });
        return;
      }
      if (!this.vision.modelReady) {
        this.announce("The YOLO26n vision model is still loading. Please wait a moment.", {
          priority: "command",
        });
        return;
      }

      await this._ensureFreshDetections();
      const description = this.vision.buildSceneDescription(mode);
      this.announce(description, { priority: "command", earcon: "click" });
    }

    async runObjectQuery(query) {
      if (!this.camera.isActive) {
        this.announce("The camera is off. Please start the camera first.", { priority: "command" });
        return;
      }
      if (!this.vision.modelReady) {
        this.announce("The YOLO26n vision model is still loading. Please wait a moment.", {
          priority: "command",
        });
        return;
      }

      await this._ensureFreshDetections();
      const answer = this.vision.findObject(query);
      this.announce(answer, { priority: "command", earcon: "click" });
    }

    async readTextFromCamera(targetHint = "") {
      if (!this.camera.isActive) {
        this.announce("The camera is off. Please start the camera to read text.", {
          priority: "command",
        });
        return;
      }

      const targetDesc = targetHint ? ` on ${targetHint}` : "";
      this.announce(`Scanning for text${targetDesc}. Hold steady.`, {
        priority: "command",
        recordHistory: false,
        earcon: "click",
      });

      try {
        let text = "";
        // If user asked to read a specific detected object (e.g., "read this bottle"),
        // try reading a cropped region around that object first, then fall back to full frame.
        const cropBox =
          targetHint && targetHint !== "price"
            ? this.vision.getBestBoxForTarget(targetHint)
            : null;

        if (cropBox) {
          const croppedSnapshot = this.camera.captureFrame({
            enhanceForOcr: true,
            cropRect: cropBox,
          });
          const cropText = await this.ocr.readCanvas(croppedSnapshot);
          if (cropText === null) return;
          text = cropText;
        }

        if (!text) {
          const snapshot = this.camera.captureFrame({ enhanceForOcr: true });
          const fullText = await this.ocr.readCanvas(snapshot);
          if (fullText === null) return;
          text = fullText;
        }

        if (!text) {
          this.announce(
            "I couldn't find any readable text in view. Try moving closer or improving the lighting.",
            { priority: "command" }
          );
          return;
        }

        const spoken =
          targetHint === "price" ? this.ocr.extractPriceText(text) : `Text reads: ${text}`;
        this.announce(spoken, { priority: "command", earcon: "success" });
      } catch (err) {
        this.announce(`Text reading failed. ${err.message || ""}`, { priority: "command" });
      }
    }

    _handleVoiceIntent(parsed) {
      const intent = typeof parsed === "string" ? { type: parsed } : parsed || { type: "unknown" };

      switch (intent.type) {
        case "what_do_you_see":
          this.runSceneCommand("what_see");
          break;
        case "describe_surroundings":
          this.runSceneCommand("describe");
          break;
        case "identify_object":
          this.runSceneCommand("identify");
          break;
        case "find_object":
          this.runObjectQuery(intent.query);
          break;
        case "check_hazards":
          this.runSceneCommand("hazards");
          break;
        case "read_text":
          this.readTextFromCamera(intent.target || "");
          break;
        case "start_monitoring":
          if (!this.camera.isActive) {
            this.startCameraAndAssistant();
          } else {
            this.setMonitoring(true);
          }
          break;
        case "stop_monitoring":
          this.setMonitoring(false);
          break;
        case "switch_camera":
          this.switchCamera();
          break;
        case "start_camera":
          if (!this.camera.isActive) {
            this.startCameraAndAssistant();
          } else {
            this.announce("The camera is already running.", { priority: "command" });
          }
          break;
        case "stop_camera":
          if (this.camera.isActive) {
            this.stopCamera();
          }
          break;
        case "repeat":
          this.audio.repeatLast();
          break;
        case "stop_speech":
          this.audio.stop();
          break;
        case "help":
          this.announce(
            "You can say: What can you see, What is in front of me, Is there a chair nearby, Read text, Read this bottle, Read the price, Check for hazards, Stop monitoring, Switch camera, Repeat, or Stop talking.",
            { priority: "command" }
          );
          break;
        default:
          this.announce(
            "Sorry, I didn't catch a VisionMate command. Say Help to hear supported commands.",
            { priority: "command", recordHistory: false }
          );
      }
    }

    announce(text, options = {}) {
      this.audio.speak(text, options);
    }

    _renderDetections(detections) {
      const count = detections ? detections.length : 0;
      this.els.detectionCount.textContent = `${count} ${count === 1 ? "object" : "objects"}`;
      this.els.fpsLabel.textContent = `${count} detections`;

      if (!detections || detections.length === 0) {
        this.els.detectionsList.innerHTML =
          '<li class="empty-state">No recognized objects in view right now.</li>';
        return;
      }

      this.els.detectionsList.innerHTML = "";
      detections.slice(0, 8).forEach((det) => {
        const li = document.createElement("li");
        li.className = `detection-item${det.isHazard || det.isApproaching ? " is-hazard" : ""}`;

        const left = document.createElement("span");
        left.innerHTML = `<strong>${this._escapeHtml(det.label)}</strong> (${Math.round(
          det.score * 100
        )}%)`;

        const right = document.createElement("span");
        right.className = "detection-zone";
        right.textContent = `${det.zone} · ${det.proximity}${
          det.isApproaching ? " · approaching" : ""
        }`;

        li.appendChild(left);
        li.appendChild(right);
        this.els.detectionsList.appendChild(li);
      });
    }

    _showHazardBanner(text) {
      this.els.hazardBannerText.textContent = text;
      this.els.hazardBanner.classList.remove("hidden");
      if (this.hazardBannerTimer) {
        global.clearTimeout(this.hazardBannerTimer);
      }
      this.hazardBannerTimer = global.setTimeout(() => {
        this.els.hazardBanner.classList.add("hidden");
      }, 3500);
    }

    _pushHistory(text, priority) {
      const time = new Date().toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
      this.historyItems.unshift({ text, priority, time });
      if (this.historyItems.length > 20) {
        this.historyItems.length = 20;
      }

      this.els.historyList.innerHTML = "";
      this.historyItems.forEach((item) => {
        const li = document.createElement("li");
        li.innerHTML = `<strong>[${item.time}]</strong> ${this._escapeHtml(item.text)}`;
        this.els.historyList.appendChild(li);
      });
    }

    _clearHistory() {
      this.historyItems = [];
      this.els.historyList.innerHTML = "";
    }

    _updateControlStates() {
      const active = this.camera.isActive;
      this.els.btnStartCamera.disabled = active;
      this.els.btnStopCamera.disabled = !active;
      this.els.btnDescribe.disabled = !active;
      this.els.btnIdentify.disabled = !active;
      this.els.btnReadText.disabled = !active;
      this.els.btnToggleMonitoring.disabled = !active;
      this.els.btnSwitchCamera.disabled = !active;
      this.els.btnCheckHazards.disabled = !active;
    }

    _populateVoices(voices) {
      const select = this.els.voiceSelect;
      const saved = this.audio.selectedVoiceURI;
      select.innerHTML = '<option value="">System Default</option>';
      voices.forEach((voice) => {
        const opt = document.createElement("option");
        opt.value = voice.voiceURI;
        opt.textContent = `${voice.name} (${voice.lang})`;
        if (voice.voiceURI === saved) {
          opt.selected = true;
        }
        select.appendChild(opt);
      });
    }

    toggleHighContrast() {
      const enabled = !document.body.classList.contains("high-contrast");
      document.body.classList.toggle("high-contrast", enabled);
      this.els.btnContrast.setAttribute("aria-pressed", String(enabled));
      this._savePreferences();
    }

    toggleHelp(open) {
      const show = typeof open === "boolean" ? open : this.els.helpPanel.classList.contains("hidden");
      this.els.helpPanel.classList.toggle("hidden", !show);
      this.els.btnHelp.setAttribute("aria-expanded", String(show));
      if (show) {
        this.els.btnCloseHelp.focus();
      } else {
        this.els.btnHelp.focus();
      }
    }

    _setPill(el, text, state) {
      if (!el) return;
      el.textContent = text;
      el.classList.remove(
        "status-idle",
        "status-loading",
        "status-ready",
        "status-error",
        "status-speaking"
      );
      el.classList.add(`status-${state}`);
    }

    _loadPreferences() {
      try {
        const raw = global.localStorage.getItem(STORAGE_KEY);
        if (!raw) return;
        const prefs = JSON.parse(raw);

        if (typeof prefs.rate === "number") {
          this.audio.setRate(prefs.rate);
          this.els.speechRate.value = String(prefs.rate);
          this.els.speechRateVal.textContent = `${prefs.rate.toFixed(1)}x`;
        }
        if (typeof prefs.confidence === "number") {
          this.vision.setMinConfidence(prefs.confidence);
          this.els.confidenceThreshold.value = String(prefs.confidence);
          this.els.confidenceVal.textContent = `${Math.round(prefs.confidence * 100)}%`;
        }
        if (typeof prefs.voiceURI === "string") {
          this.audio.setVoice(prefs.voiceURI);
        }
        if (typeof prefs.earcons === "boolean") {
          this.audio.setEarconsEnabled(prefs.earcons);
          this.els.toggleEarcons.checked = prefs.earcons;
        }
        if (typeof prefs.hazardsOnly === "boolean") {
          this.els.toggleHazardsOnly.checked = prefs.hazardsOnly;
        }
        if (prefs.highContrast) {
          document.body.classList.add("high-contrast");
          this.els.btnContrast.setAttribute("aria-pressed", "true");
        }
      } catch (_err) {
        // Ignore storage errors
      }
    }

    _savePreferences() {
      try {
        const prefs = {
          rate: Number(this.els.speechRate.value),
          confidence: Number(this.els.confidenceThreshold.value),
          voiceURI: this.els.voiceSelect.value,
          earcons: this.els.toggleEarcons.checked,
          hazardsOnly: this.els.toggleHazardsOnly.checked,
          highContrast: document.body.classList.contains("high-contrast"),
        };
        global.localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
      } catch (_err) {
        // Ignore storage errors
      }
    }

    _escapeHtml(str) {
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    const app = new VisionMateApp();
    VisionMate.app = app;
    app.init();
  });
})(window);
