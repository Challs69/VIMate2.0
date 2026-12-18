(function (global) {
  "use strict";

  const VisionMate = (global.VisionMate = global.VisionMate || {});

  /**
   * Voice command listener and natural-language intent matcher
   * built on the browser's Web Speech API (SpeechRecognition).
   */
  class VoiceAssistant {
    constructor(audioManager) {
      this.audio = audioManager;
      this.RecognitionCtor =
        global.SpeechRecognition || global.webkitSpeechRecognition || null;
      this.recognition = null;
      this.enabled = false;
      this.onCommand = null;
      this.onTranscript = null;
      this.onStatusChange = null;
      this.onError = null;
      this._restartTimer = null;
    }

    isSupported() {
      return Boolean(this.RecognitionCtor);
    }

    start() {
      if (!this.isSupported()) {
        throw new Error(
          "Voice recognition is not supported in this browser. Try Chrome, Edge, or Safari, or use the keyboard shortcuts."
        );
      }
      if (this.enabled) return;

      this.enabled = true;
      this._startSession();
    }

    stop() {
      this.enabled = false;
      if (this._restartTimer) {
        global.clearTimeout(this._restartTimer);
        this._restartTimer = null;
      }
      if (this.recognition) {
        try {
          this.recognition.onend = null;
          this.recognition.stop();
        } catch (_err) {
          // Ignore stop errors if already stopped
        }
        this.recognition = null;
      }
      this._emitStatus("off");
    }

    _startSession() {
      if (!this.enabled || !this.RecognitionCtor) return;

      const recognition = new this.RecognitionCtor();
      recognition.lang = "en-US";
      recognition.continuous = true;
      recognition.interimResults = false;
      recognition.maxAlternatives = 1;

      recognition.onstart = () => {
        this._emitStatus("listening");
      };

      recognition.onresult = (event) => {
        // Avoid triggering commands from VisionMate's own TTS audio
        if (this.audio && this.audio.isBusy()) {
          return;
        }
        const last = event.results[event.results.length - 1];
        if (!last || !last.isFinal) return;

        const transcript = (last[0] && last[0].transcript ? last[0].transcript : "").trim();
        if (!transcript) return;

        if (typeof this.onTranscript === "function") {
          this.onTranscript(transcript);
        }

        const parsed = VoiceAssistant.parseIntent(transcript);
        if (typeof this.onCommand === "function") {
          this.onCommand(parsed, transcript);
        }
      };

      recognition.onerror = (event) => {
        const code = event && event.error ? event.error : "unknown";
        if (code === "not-allowed" || code === "service-not-allowed") {
          this.enabled = false;
          this._emitStatus("error");
          if (typeof this.onError === "function") {
            this.onError("Microphone permission was denied for voice commands.");
          }
          return;
        }
        if (code !== "no-speech" && code !== "aborted" && typeof this.onError === "function") {
          this.onError(`Voice recognition issue: ${code}`);
        }
      };

      recognition.onend = () => {
        this.recognition = null;
        if (!this.enabled) {
          this._emitStatus("off");
          return;
        }
        // Keep hands-free listening active across browser recognition timeouts
        this._restartTimer = global.setTimeout(() => {
          this._startSession();
        }, 350);
      };

      this.recognition = recognition;
      try {
        recognition.start();
      } catch (_err) {
        this._restartTimer = global.setTimeout(() => {
          this._startSession();
        }, 600);
      }
    }

    _emitStatus(status) {
      if (typeof this.onStatusChange === "function") {
        this.onStatusChange(status);
      }
    }

    /**
     * Maps natural spoken phrases to structured VisionMate intents.
     * Returns `{ type, query?, target? }`.
     */
    static parseIntent(rawTranscript) {
      const text = String(rawTranscript || "")
        .toLowerCase()
        .replace(/[^\w\s]/g, " ")
        .replace(/\s+/g, " ")
        .trim();

      if (
        /^(stop|quiet|silence|mute|shut up|be quiet|cancel speech)\b/.test(text) ||
        /\bstop talking\b/.test(text) ||
        /\bstop speaking\b/.test(text)
      ) {
        return { type: "stop_speech" };
      }
      if (/\b(start|enable|turn on|resume)\b.*\bmonitor/.test(text) || text === "monitor on") {
        return { type: "start_monitoring" };
      }
      if (/\b(stop|disable|turn off|pause)\b.*\bmonitor/.test(text) || text === "monitor off") {
        return { type: "stop_monitoring" };
      }
      if (/\b(switch|flip|change|toggle)\b.*\bcamera\b/.test(text)) {
        return { type: "switch_camera" };
      }
      if (/\b(start|open|turn on)\b.*\bcamera\b/.test(text)) {
        return { type: "start_camera" };
      }
      if (/\b(stop|close|turn off)\b.*\bcamera\b/.test(text)) {
        return { type: "stop_camera" };
      }

      // Targeted or general OCR requests:
      // "Read the text in front of me", "Read this bottle", "Read the price",
      // "Read the bus stop name", "Read the signboard", "What does this say?"
      if (/\b(read|scan|ocr)\b/.test(text) || /\bwhat does (this|it|that) say\b/.test(text)) {
        let target = "";
        const priceMatch = /\b(price|cost|amount|tag)\b/.test(text);
        if (priceMatch) {
          target = "price";
        } else {
          const objMatch = text.match(
            /\b(?:read|scan)\s+(?:the|this|that|my)?\s*(bottle|book|signboard|sign|bus stop name|bus stop|label|menu|screen|phone|laptop|box|package)\b/
          );
          if (objMatch && objMatch[1]) {
            target = objMatch[1];
          }
        }
        return { type: "read_text", target };
      }

      if (/\b(hazard|hazards|danger|safe|obstacle|obstacles|clear)\b/.test(text)) {
        return { type: "check_hazards" };
      }

      // Object-specific queries:
      // "Is there a chair nearby?", "Do you see a bottle?", "Where is my phone?"
      const objectQueryMatch = text.match(
        /^(?:is there|are there|can you see|do you see|where is|find|locate)\s+(?:a|an|the|my|any)?\s*(.+?)(?:\s+(?:nearby|near me|around|here|there|ahead|in front of me|visible))?$/
      );
      if (objectQueryMatch && objectQueryMatch[1]) {
        const cleanedQuery = objectQueryMatch[1]
          .replace(/\b(nearby|near me|around|here|there|in front of me|visible)\b/g, "")
          .trim();
        if (cleanedQuery && !/^(anything|something|objects|everything)$/.test(cleanedQuery)) {
          return { type: "find_object", query: cleanedQuery };
        }
      }

      if (/\b(identify|what is this|what is that|whats this|focus)\b/.test(text)) {
        return { type: "identify_object" };
      }
      if (/\b(describe|surroundings|around me|environment|scene)\b/.test(text)) {
        return { type: "describe_surroundings" };
      }
      if (
        /\b(what do you see|what can you see|what is in front|whats in front|what objects|objects are visible|visible objects|look)\b/.test(
          text
        )
      ) {
        return { type: "what_do_you_see" };
      }
      if (/\b(repeat|say that again|pardon)\b/.test(text)) {
        return { type: "repeat" };
      }
      if (/\b(help|commands|what can i say)\b/.test(text)) {
        return { type: "help" };
      }
      return { type: "unknown" };
    }
  }

  VisionMate.VoiceAssistant = VoiceAssistant;
})(window);
