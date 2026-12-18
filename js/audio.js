(function (global) {
  "use strict";

  const VisionMate = (global.VisionMate = global.VisionMate || {});

  /**
   * Manages Web Speech API text-to-speech output, priority queueing,
   * screen-reader live-region updates, and subtle Web Audio earcons.
   */
  class AudioManager {
    constructor() {
      this.synth = global.speechSynthesis || null;
      this.voices = [];
      this.selectedVoiceURI = "";
      this.rate = 1.0;
      this.earconsEnabled = true;
      this.lastSpoken = "";
      this.audioCtx = null;
      this.isSpeaking = false;
      this.onSpeakingChange = null;
      this.onVoicesLoaded = null;
      this.onAnnounce = null;

      if (this.synth) {
        this._loadVoices();
        if (typeof this.synth.onvoiceschanged !== "undefined") {
          this.synth.onvoiceschanged = () => this._loadVoices();
        }
      }
    }

    _loadVoices() {
      if (!this.synth) return;
      const all = this.synth.getVoices() || [];
      // Prefer English voices first while keeping all available voices
      this.voices = all.slice().sort((a, b) => {
        const aEn = a.lang.toLowerCase().startsWith("en") ? 0 : 1;
        const bEn = b.lang.toLowerCase().startsWith("en") ? 0 : 1;
        return aEn - bEn || a.name.localeCompare(b.name);
      });
      if (typeof this.onVoicesLoaded === "function") {
        this.onVoicesLoaded(this.voices);
      }
    }

    setVoice(voiceURI) {
      this.selectedVoiceURI = voiceURI || "";
    }

    setRate(rate) {
      const parsed = Number(rate);
      if (!Number.isNaN(parsed)) {
        this.rate = Math.min(2.0, Math.max(0.5, parsed));
      }
    }

    setEarconsEnabled(enabled) {
      this.earconsEnabled = Boolean(enabled);
    }

    /**
     * Speaks a message using the browser's SpeechSynthesis API.
     * Priority levels:
     * - "hazard": interrupts current non-hazard speech and plays an alert chime.
     * - "command": interrupts ambient speech so user commands feel responsive.
     * - "ambient": skips if speech is currently active to avoid overlap.
     */
    speak(text, options = {}) {
      const clean = String(text || "").trim();
      if (!clean) return;

      const priority = options.priority || "command";
      const recordHistory = options.recordHistory !== false;

      if (priority === "ambient" && this.isBusy()) {
        return;
      }

      if (priority === "hazard") {
        this.playEarcon("hazard");
      } else if (options.earcon) {
        this.playEarcon(options.earcon);
      }

      this.lastSpoken = clean;
      this._updateLiveRegion(clean, priority === "hazard");

      if (typeof this.onAnnounce === "function") {
        this.onAnnounce(clean, { priority, recordHistory });
      }

      if (!this.synth) {
        return;
      }

      if (priority === "hazard" || priority === "command") {
        this.synth.cancel();
      }

      const utterance = new SpeechSynthesisUtterance(clean);
      utterance.rate = this.rate;
      utterance.pitch = priority === "hazard" ? 1.08 : 1.0;
      utterance.volume = 1.0;

      if (this.selectedVoiceURI) {
        const match = this.voices.find((v) => v.voiceURI === this.selectedVoiceURI);
        if (match) utterance.voice = match;
      } else if (this.voices.length > 0) {
        const defaultEn = this.voices.find((v) => v.lang.toLowerCase().startsWith("en"));
        if (defaultEn) utterance.voice = defaultEn;
      }

      utterance.onstart = () => {
        this.isSpeaking = true;
        if (typeof this.onSpeakingChange === "function") {
          this.onSpeakingChange(true);
        }
      };

      const finish = () => {
        this.isSpeaking = false;
        if (typeof this.onSpeakingChange === "function") {
          this.onSpeakingChange(false);
        }
      };

      utterance.onend = finish;
      utterance.onerror = finish;

      this.synth.speak(utterance);
    }

    stop() {
      if (this.synth) {
        this.synth.cancel();
      }
      this.isSpeaking = false;
      if (typeof this.onSpeakingChange === "function") {
        this.onSpeakingChange(false);
      }
    }

    repeatLast() {
      if (!this.lastSpoken) {
        this.speak("Nothing has been announced yet.", {
          priority: "command",
          recordHistory: false,
        });
        return;
      }
      this.speak(this.lastSpoken, {
        priority: "command",
        recordHistory: false,
      });
    }

    isBusy() {
      return Boolean(this.isSpeaking || (this.synth && this.synth.speaking));
    }

    _updateLiveRegion(text, assertive) {
      const id = assertive ? "sr-assertive" : "sr-polite";
      const el = document.getElementById(id);
      if (!el) return;
      el.textContent = "";
      global.setTimeout(() => {
        el.textContent = text;
      }, 30);
    }

    playEarcon(type) {
      if (!this.earconsEnabled) return;
      const AudioCtx = global.AudioContext || global.webkitAudioContext;
      if (!AudioCtx) return;

      try {
        if (!this.audioCtx) {
          this.audioCtx = new AudioCtx();
        }
        if (this.audioCtx.state === "suspended") {
          this.audioCtx.resume().catch(() => {});
        }

        const now = this.audioCtx.currentTime;
        if (type === "hazard") {
          this._tone(880, now, 0.09, 0.12);
          this._tone(660, now + 0.11, 0.11, 0.12);
        } else if (type === "listen") {
          this._tone(520, now, 0.07, 0.08);
          this._tone(740, now + 0.08, 0.09, 0.08);
        } else if (type === "success") {
          this._tone(600, now, 0.07, 0.07);
          this._tone(840, now + 0.08, 0.1, 0.07);
        } else if (type === "click") {
          this._tone(440, now, 0.05, 0.06);
        }
      } catch (_err) {
        // Ignore Web Audio restrictions when audio context is blocked
      }
    }

    _tone(freq, startTime, duration, gainValue) {
      const osc = this.audioCtx.createOscillator();
      const gain = this.audioCtx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, startTime);
      gain.gain.setValueAtTime(gainValue, startTime);
      gain.gain.exponentialRampToValueAtTime(0.001, startTime + duration);
      osc.connect(gain);
      gain.connect(this.audioCtx.destination);
      osc.start(startTime);
      osc.stop(startTime + duration);
    }
  }

  VisionMate.AudioManager = AudioManager;
})(window);
