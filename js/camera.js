(function (global) {
  "use strict";

  const VisionMate = (global.VisionMate = global.VisionMate || {});

  /**
   * Handles laptop webcam and mobile front/rear camera streaming,
   * camera switching, and frame capture for OCR.
   */
  class CameraManager {
    constructor(videoEl) {
      this.videoEl = videoEl;
      this.stream = null;
      this.facingMode = "environment"; // Defaults to rear camera on mobile
      this.devices = [];
      this.activeDeviceIndex = -1;
      this.isActive = false;
    }

    static isSupported() {
      return Boolean(
        navigator.mediaDevices && typeof navigator.mediaDevices.getUserMedia === "function"
      );
    }

    async refreshDevices() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
        return [];
      }
      try {
        const all = await navigator.mediaDevices.enumerateDevices();
        this.devices = all.filter((d) => d.kind === "videoinput");
      } catch (_err) {
        this.devices = [];
      }
      return this.devices;
    }

    async start(preferredDeviceId = null) {
      if (!CameraManager.isSupported()) {
        throw new Error(
          "Camera access is unavailable in this browser or requires HTTPS / localhost."
        );
      }

      this.stop();

      const videoConstraints = preferredDeviceId
        ? { deviceId: { exact: preferredDeviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : {
            facingMode: { ideal: this.facingMode },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          };

      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraints,
          audio: false,
        });
      } catch (_primaryErr) {
        // Fallback if ideal facingMode constraint fails on older desktop webcams
        stream = await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: false,
        });
      }

      this.stream = stream;
      this.videoEl.srcObject = stream;

      await new Promise((resolve) => {
        if (this.videoEl.readyState >= 1) {
          resolve();
          return;
        }
        this.videoEl.onloadedmetadata = () => resolve();
      });

      await this.videoEl.play();
      this.isActive = true;

      await this.refreshDevices();
      const track = this.stream.getVideoTracks()[0];
      const settings = track && track.getSettings ? track.getSettings() : {};
      if (settings.deviceId) {
        this.activeDeviceIndex = this.devices.findIndex(
          (d) => d.deviceId === settings.deviceId
        );
      }
      if (settings.facingMode) {
        this.facingMode = settings.facingMode;
      }

      return this.getLabel();
    }

    stop() {
      if (this.stream) {
        this.stream.getTracks().forEach((track) => track.stop());
        this.stream = null;
      }
      if (this.videoEl) {
        this.videoEl.srcObject = null;
      }
      this.isActive = false;
    }

    async switchCamera() {
      await this.refreshDevices();
      if (this.devices.length > 1) {
        const nextIndex =
          this.activeDeviceIndex >= 0
            ? (this.activeDeviceIndex + 1) % this.devices.length
            : 0;
        this.activeDeviceIndex = nextIndex;
        return this.start(this.devices[nextIndex].deviceId);
      }

      this.facingMode = this.facingMode === "environment" ? "user" : "environment";
      return this.start();
    }

    getLabel() {
      if (!this.isActive || !this.stream) return "Camera off";
      const track = this.stream.getVideoTracks()[0];
      if (track && track.label) {
        return track.label;
      }
      return this.facingMode === "environment" ? "Rear Camera" : "Front Camera";
    }

    /**
     * Captures the current video frame onto an offscreen canvas.
     * Supports optional bounding-box cropping (`cropRect: [x, y, w, h]`)
     * and grayscale contrast enhancement for clearer OCR recognition.
     */
    captureFrame(options = {}) {
      if (!this.isActive || !this.videoEl || this.videoEl.videoWidth === 0) {
        return null;
      }

      const vw = this.videoEl.videoWidth;
      const vh = this.videoEl.videoHeight;

      let sx = 0;
      let sy = 0;
      let sw = vw;
      let sh = vh;

      if (Array.isArray(options.cropRect) && options.cropRect.length === 4) {
        const [rx, ry, rw, rh] = options.cropRect;
        const padX = rw * 0.12;
        const padY = rh * 0.12;
        sx = Math.max(0, Math.floor(rx - padX));
        sy = Math.max(0, Math.floor(ry - padY));
        const ex = Math.min(vw, Math.ceil(rx + rw + padX));
        const ey = Math.min(vh, Math.ceil(ry + rh + padY));
        sw = Math.max(24, ex - sx);
        sh = Math.max(24, ey - sy);
      }

      // Upscale small crops slightly so Tesseract reads small bottle/sign text cleanly
      const scale = sw < 420 ? Math.min(2, Math.ceil(480 / sw)) : 1;
      const width = Math.round(sw * scale);
      const height = Math.round(sh * scale);

      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;

      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(this.videoEl, sx, sy, sw, sh, 0, 0, width, height);

      if (options.enhanceForOcr) {
        const imageData = ctx.getImageData(0, 0, width, height);
        const data = imageData.data;
        const contrast = 1.35;
        const intercept = 128 * (1 - contrast);

        for (let i = 0; i < data.length; i += 4) {
          const gray = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
          const adjusted = Math.max(0, Math.min(255, gray * contrast + intercept));
          data[i] = adjusted;
          data[i + 1] = adjusted;
          data[i + 2] = adjusted;
        }
        ctx.putImageData(imageData, 0, 0);
      }

      return canvas;
    }
  }

  VisionMate.CameraManager = CameraManager;
})(window);
