(function (global) {
  "use strict";

  const VisionMate = (global.VisionMate = global.VisionMate || {});

  /**
   * Client-side OCR engine powered by Tesseract.js (free, open-source WASM).
   */
  class OcrEngine {
    constructor() {
      this.worker = null;
      this.isBusy = false;
      this.onStatus = null;
    }

    _emitStatus(msg) {
      if (typeof this.onStatus === "function") {
        this.onStatus(msg);
      }
    }

    async _ensureWorker() {
      if (this.worker) return this.worker;
      if (!global.Tesseract || typeof global.Tesseract.createWorker !== "function") {
        throw new Error(
          "Tesseract.js library is unavailable. Check internet connection to load the OCR engine."
        );
      }

      this._emitStatus("Loading OCR…");
      this.worker = await global.Tesseract.createWorker("eng", 1, {
        logger: (m) => {
          if (m && m.status === "recognizing text" && typeof m.progress === "number") {
            this._emitStatus(`Reading ${Math.round(m.progress * 100)}%`);
          }
        },
      });
      return this.worker;
    }

    /**
     * Recognizes printed text from a canvas element and cleans noisy artifacts.
     */
    async readCanvas(canvas) {
      if (!canvas) {
        throw new Error("No camera frame available to read.");
      }
      if (this.isBusy) {
        return null;
      }

      this.isBusy = true;
      try {
        const worker = await this._ensureWorker();
        this._emitStatus("Reading text…");
        const result = await worker.recognize(canvas);
        const rawText = (result && result.data && result.data.text) || "";
        const cleaned = this._cleanText(rawText);
        this._emitStatus("OCR: Ready");
        return cleaned;
      } catch (err) {
        this._emitStatus("OCR: Error");
        throw err;
      } finally {
        this.isBusy = false;
      }
    }

    _cleanText(text) {
      const lines = String(text || "")
        .split(/\r?\n/)
        .map((line) => line.replace(/[^\w\s.,:;!?'"()/%$₹€£¥#&+@-]/g, " ").replace(/\s+/g, " ").trim())
        .filter((line) => {
          // Drop single-character or non-alphanumeric OCR noise
          const alnum = line.replace(/[^a-zA-Z0-9]/g, "");
          return alnum.length >= 2;
        });

      return lines.join(". ").replace(/\.{2,}/g, ".").trim();
    }

    /**
     * Extracts price-like tokens when the user specifically asks to read a price.
     */
    extractPriceText(cleanedText) {
      const text = String(cleanedText || "").trim();
      if (!text) return "";
      const matches = text.match(/(?:[$₹€£¥]\s*\d+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?\s*(?:usd|inr|rs|eur|gbp|dollars|rupees))/gi);
      if (matches && matches.length > 0) {
        return `Price appears to be ${matches.join(", ")}. Full text: ${text}`;
      }
      return text;
    }

    async terminate() {
      if (this.worker) {
        await this.worker.terminate();
        this.worker = null;
      }
    }
  }

  VisionMate.OcrEngine = OcrEngine;
})(window);
