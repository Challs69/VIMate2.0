(function (global) {
  "use strict";

  const VisionMate = (global.VisionMate = global.VisionMate || {});

  // Official Ultralytics browser inference package (Rust + WASM + ONNX Runtime Web)
  const ULTRALYTICS_YOLO_ESM =
    "https://cdn.jsdelivr.net/npm/@ultralytics/yolo@0.0.70/dist/index.js";
  const ULTRALYTICS_WASM_URL =
    "https://cdn.jsdelivr.net/npm/@ultralytics/yolo@0.0.70/pkg/ultralytics_inference_web_bg.wasm";

  // Direct ONNX Runtime Web fallback if @ultralytics/yolo CDN cannot initialize
  const ORT_WEBGPU_ESM =
    "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.webgpu.min.mjs";
  const ORT_WASM_BASE =
    "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";

  // CORS-enabled YOLO26n ONNX model sources (with embedded Ultralytics metadata)
  const LOCAL_MODEL_URL = "./models/yolo26n.onnx";
  const CUSTOM_STAIRS_MODEL_URL = "./models/best.onnx";
  const REMOTE_MODEL_URLS = [
    "https://huggingface.co/zwh20081/yolo26-onnx/resolve/main/yolo26n.onnx",
    "https://huggingface.co/onnx-community/yolo26n-ONNX/resolve/main/onnx/model.onnx",
  ];

  const IDB_NAME = "visionmate-ai-cache";
  const IDB_STORE = "models";
  const MODEL_CACHE_KEY = "yolo26n-v1";
  const CUSTOM_MODEL_CACHE_KEY = "visionmate-stairs-best-v1";

  const COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
  ];

  const QUERY_SYNONYMS = {
    phone: ["cell phone"],
    mobile: ["cell phone"],
    smartphone: ["cell phone"],
    sofa: ["couch"],
    settee: ["couch"],
    table: ["dining table"],
    desk: ["dining table"],
    monitor: ["tv"],
    screen: ["tv"],
    television: ["tv"],
    bag: ["backpack", "handbag", "suitcase"],
    purse: ["handbag"],
    luggage: ["suitcase"],
    mug: ["cup"],
    glass: ["wine glass", "cup"],
    fridge: ["refrigerator"],
    bike: ["bicycle"],
    motorbike: ["motorcycle"],
    cycle: ["bicycle", "motorcycle"],
    plant: ["potted plant"],
    people: ["person"],
    human: ["person"],
    man: ["person"],
    woman: ["person"],
    sign: ["stop sign", "traffic light"],
    computer: ["laptop", "tv"],
    drink: ["bottle", "cup", "wine glass"],
    water: ["bottle", "cup"],
    stair: ["stairs", "upstair", "downstair"],
    staircase: ["stairs", "upstair", "downstair"],
    steps: ["stairs", "upstair", "downstair"],
  };

  const HAZARD_CLASSES = new Set([
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
    "stop sign",
    "fire hydrant",
    "dog",
    "stairs",
    "downstair",
    "upstair",
  ]);

  const OBSTACLE_CLASSES = new Set([
    "chair",
    "couch",
    "dining table",
    "bench",
    "bed",
    "potted plant",
    "suitcase",
    "backpack",
    "refrigerator",
    "tv",
    "toilet",
    "sink",
  ]);

  /**
   * Minimal IndexedDB wrapper for caching the YOLO26n ONNX model locally
   * so VisionMate continues to work offline after initial download.
   */
  const ModelStorage = {
    _open() {
      return new Promise((resolve, reject) => {
        if (!global.indexedDB) {
          reject(new Error("IndexedDB unavailable"));
          return;
        }
        const req = global.indexedDB.open(IDB_NAME, 1);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(IDB_STORE)) {
            db.createObjectStore(IDB_STORE);
          }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error || new Error("IndexedDB open failed"));
      });
    },

    async get(key) {
      try {
        const db = await this._open();
        return await new Promise((resolve, reject) => {
          const tx = db.transaction(IDB_STORE, "readonly");
          const store = tx.objectStore(IDB_STORE);
          const req = store.get(key);
          req.onsuccess = () => resolve(req.result || null);
          req.onerror = () => reject(req.error);
        });
      } catch (_err) {
        return null;
      }
    },

    async set(key, value) {
      try {
        const db = await this._open();
        await new Promise((resolve, reject) => {
          const tx = db.transaction(IDB_STORE, "readwrite");
          const store = tx.objectStore(IDB_STORE);
          const req = store.put(value, key);
          req.onsuccess = () => resolve();
          req.onerror = () => reject(req.error);
        });
        return true;
      } catch (_err) {
        return false;
      }
    },
  };

  /**
   * Runs real-time Ultralytics YOLO26n ONNX object detection in the browser
   * using WebGPU acceleration with automatic WebAssembly/CPU fallback.
   */
  class VisionEngine {
    constructor(videoEl, canvasEl) {
      this.videoEl = videoEl;
      this.canvasEl = canvasEl;
      this.ctx = canvasEl ? canvasEl.getContext("2d") : null;

      this.backend = null; // "ultralytics-yolo" | "ort-direct"
      this.yoloModel = null;
      this.customModel = null;
      this.customModelReady = false;
      this.ortSession = null;
      this.ortModule = null;
      this.ortCanvas = null;
      this.ortCtx = null;

      this.device = "cpu";
      this.modelCached = false;
      this.modelReady = false;
      this.minConfidence = 0.5;
      this.lastInferenceMs = 0;
      this._modelBytes = null;
      this._switchingToWasm = false;

      this.latestDetections = [];
      this.previousAreaByKey = new Map();
      this.announcedCooldowns = new Map();
      this.lastSeenAtByKey = new Map();
      this.lastFrameKeys = new Set();

      this.onStatus = null;
    }

    _emitStatus(status) {
      if (typeof this.onStatus === "function") {
        this.onStatus(status);
      }
    }

    async loadModel() {
      if (this.modelReady) return;

      this._emitStatus({
        state: "loading",
        label: "AI Model: Checking cache…",
        detail: "Checking local cache for YOLO26n ONNX",
      });

      const modelBytes = await this._loadOrFetchModelBytes();
      this._modelBytes = modelBytes;

      // Primary path: Official Ultralytics browser inference (@ultralytics/yolo)
      try {
        this._emitStatus({
          state: "loading",
          label: "AI Model: Initializing YOLO26n…",
          detail: "Starting WebGPU / WASM runtime",
        });

        const mod = await import(ULTRALYTICS_YOLO_ESM);
        const YOLO = mod.YOLO || mod.default;
        let model = await YOLO.load(modelBytes, {
          device: "auto",
          wasmUrl: ULTRALYTICS_WASM_URL,
        });

        // Verify WebGPU compute pipeline actually executes; fall back to WASM if GPU pipeline fails
        if (model.device === "webgpu") {
          try {
            await this._warmupUltralytics(model);
          } catch (gpuRunErr) {
            console.warn("[@ultralytics/yolo] WebGPU execution check failed, falling back to WASM:", gpuRunErr);
            if (typeof model.free === "function") model.free();
            model = await YOLO.load(modelBytes, {
              device: "cpu",
              wasmUrl: ULTRALYTICS_WASM_URL,
            });
          }
        }

        this.yoloModel = model;
        this.backend = "ultralytics-yolo";
        this.device = model.device === "webgpu" ? "webgpu" : "cpu";
        this.modelReady = true;

        // Also load custom-trained stairs model (./models/best.onnx) if present
        await this._loadCustomStairsModel(YOLO);

        this._emitStatus({
          state: "ready",
          label: `YOLO26n${this.customModelReady ? " + Stairs" : ""}: Ready (${this.device === "webgpu" ? "WebGPU" : "WASM"})`,
          device: this.device,
          cached: this.modelCached,
        });
        return;
      } catch (primaryErr) {
        console.warn("[@ultralytics/yolo] Primary loader failed, attempting direct ONNX Runtime Web fallback:", primaryErr);
      }

      // Secondary path: Direct ONNX Runtime Web (WebGPU -> WASM fallback)
      try {
        await this._loadDirectOrt(modelBytes);
        this.backend = "ort-direct";
        this.modelReady = true;

        this._emitStatus({
          state: "ready",
          label: `YOLO26n: Ready (${this.device === "webgpu" ? "WebGPU" : "WASM"})`,
          device: this.device,
          cached: this.modelCached,
        });
      } catch (fallbackErr) {
        this._emitStatus({
          state: "error",
          label: "YOLO26n: Load Failed",
          detail: fallbackErr.message,
        });
        throw new Error(
          `Unable to load YOLO26n ONNX model. ${fallbackErr && fallbackErr.message ? fallbackErr.message : "Check internet connection for initial download."}`
        );
      }
    }

    async _loadCustomStairsModel(YOLO) {
      try {
        let bytes = await ModelStorage.get(CUSTOM_MODEL_CACHE_KEY);
        if (!bytes || bytes.byteLength < 100000) {
          bytes = await this._fetchBytesWithProgress(CUSTOM_STAIRS_MODEL_URL, false);
          if (bytes && bytes.byteLength > 100000) {
            await ModelStorage.set(CUSTOM_MODEL_CACHE_KEY, bytes);
          }
        }
        if (!bytes || bytes.byteLength < 100000) return;

        const customBytes = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
        this.customModel = await YOLO.load(customBytes, {
          device: this.device === "webgpu" ? "webgpu" : "cpu",
          wasmUrl: ULTRALYTICS_WASM_URL,
        });
        this.customModelReady = true;
      } catch (err) {
        console.warn("[VisionMate] Custom stairs model (./models/best.onnx) not loaded:", err);
        this.customModel = null;
        this.customModelReady = false;
      }
    }

    async _loadOrFetchModelBytes() {
      // 1. Check IndexedDB offline cache first
      const cached = await ModelStorage.get(MODEL_CACHE_KEY);
      if (cached && cached.byteLength > 100000) {
        this.modelCached = true;
        this._emitStatus({
          state: "loading",
          label: "AI Model: Loading cached YOLO26n…",
          cached: true,
        });
        return cached instanceof Uint8Array ? cached : new Uint8Array(cached);
      }

      // 2. Try optional same-origin ./models/yolo26n.onnx, then CORS-enabled remote mirrors
      const candidates = [LOCAL_MODEL_URL, ...REMOTE_MODEL_URLS];
      let lastError = null;

      for (const url of candidates) {
        try {
          const isLocal = url.startsWith("./");
          const bytes = await this._fetchBytesWithProgress(url, !isLocal);
          if (bytes && bytes.byteLength > 100000) {
            // Store in IndexedDB for instant offline startup on future visits
            const stored = await ModelStorage.set(MODEL_CACHE_KEY, bytes);
            this.modelCached = stored;
            return bytes;
          }
        } catch (err) {
          lastError = err;
        }
      }

      throw lastError || new Error("Failed to download YOLO26n ONNX model.");
    }

    async _fetchBytesWithProgress(url, reportProgress) {
      const resp = await fetch(url, { mode: "cors" });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} fetching ${url}`);
      }

      const contentType = resp.headers.get("content-type") || "";
      if (contentType.includes("text/html")) {
        throw new Error(`Unexpected HTML response from ${url}`);
      }

      const total = Number(resp.headers.get("content-length") || 0);
      if (!resp.body || typeof resp.body.getReader !== "function") {
        const buf = await resp.arrayBuffer();
        return new Uint8Array(buf);
      }

      const reader = resp.body.getReader();
      const chunks = [];
      let received = 0;
      let lastPct = -1;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.byteLength;

        if (reportProgress && total > 0) {
          const pct = Math.min(100, Math.round((received / total) * 100));
          if (pct !== lastPct && (pct % 5 === 0 || pct === 100)) {
            lastPct = pct;
            this._emitStatus({
              state: "loading",
              label: `YOLO26n: Downloading ${pct}%`,
            });
          }
        }
      }

      const combined = new Uint8Array(received);
      let offset = 0;
      for (const chunk of chunks) {
        combined.set(chunk, offset);
        offset += chunk.byteLength;
      }
      return combined;
    }

    async _loadDirectOrt(modelBytes) {
      const ort = await import(ORT_WEBGPU_ESM);
      if (ort.env && ort.env.wasm) {
        ort.env.wasm.wasmPaths = ORT_WASM_BASE;
      }
      this.ortModule = ort;

      let hasWebGpu = false;
      if (typeof navigator !== "undefined" && navigator.gpu) {
        try {
          const adapter = await navigator.gpu.requestAdapter();
          hasWebGpu = Boolean(adapter);
        } catch (_err) {
          hasWebGpu = false;
        }
      }

      const providers = hasWebGpu ? ["webgpu", "wasm"] : ["wasm"];
      try {
        this.ortSession = await ort.InferenceSession.create(modelBytes, {
          executionProviders: providers,
          graphOptimizationLevel: "all",
        });
        this.device = hasWebGpu ? "webgpu" : "cpu";
      } catch (_gpuErr) {
        this.ortSession = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        });
        this.device = "cpu";
      }
    }

    setMinConfidence(value) {
      const num = Number(value);
      if (!Number.isNaN(num)) {
        this.minConfidence = Math.min(0.9, Math.max(0.2, num));
      }
    }

    resetTracking() {
      this.latestDetections = [];
      this.previousAreaByKey.clear();
      this.announcedCooldowns.clear();
      this.lastSeenAtByKey.clear();
      this.lastFrameKeys.clear();
      this.clearOverlay();
    }

    clearOverlay() {
      if (!this.canvasEl || !this.ctx) return;
      this.ctx.clearRect(0, 0, this.canvasEl.width, this.canvasEl.height);
    }

    /**
     * Runs one YOLO26n detection pass on the live video element and enriches
     * each detection with spatial zone, proximity, hazard priority,
     * and whether it appears to be approaching the camera.
     */
    async _warmupUltralytics(model) {
      const canvas = document.createElement("canvas");
      canvas.width = 64;
      canvas.height = 64;
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.fillStyle = "#000000";
        ctx.fillRect(0, 0, 64, 64);
      }
      await model.predict(canvas, { conf: 0.9, iou: 0.45 });
    }

    async _fallbackToWasm() {
      if (this._switchingToWasm || !this._modelBytes) return false;
      this._switchingToWasm = true;
      try {
        if (this.backend === "ultralytics-yolo") {
          const mod = await import(ULTRALYTICS_YOLO_ESM);
          const YOLO = mod.YOLO || mod.default;
          if (this.yoloModel && typeof this.yoloModel.free === "function") {
            this.yoloModel.free();
          }
          this.yoloModel = await YOLO.load(this._modelBytes, {
            device: "cpu",
            wasmUrl: ULTRALYTICS_WASM_URL,
          });
          this.device = "cpu";
          this._emitStatus({
            state: "ready",
            label: "YOLO26n: Ready (WASM)",
            device: "cpu",
            cached: this.modelCached,
          });
          return true;
        }
      } catch (_err) {
        return false;
      } finally {
        this._switchingToWasm = false;
      }
      return false;
    }

    async detectFrame() {
      if (!this.modelReady || !this.videoEl || this.videoEl.videoWidth === 0) {
        return [];
      }

      const vw = this.videoEl.videoWidth;
      const vh = this.videoEl.videoHeight;
      const t0 = performance.now();

      let rawItems = [];
      if (this.backend === "ultralytics-yolo" && this.yoloModel) {
        let results;
        try {
          results = await this.yoloModel.predict(this.videoEl, {
            conf: this.minConfidence,
            iou: 0.45,
          });
        } catch (err) {
          if (this.device === "webgpu" && (await this._fallbackToWasm())) {
            results = await this.yoloModel.predict(this.videoEl, {
              conf: this.minConfidence,
              iou: 0.45,
            });
          } else {
            throw err;
          }
        }
        if (results && results.speed && typeof results.speed.inference === "number") {
          this.lastInferenceMs = Math.round(
            results.speed.preprocess + results.speed.inference + results.speed.postprocess
          );
        } else {
          this.lastInferenceMs = Math.round(performance.now() - t0);
        }
        rawItems = (results && results.boxes ? results.boxes : []).map((b) => ({
          label: b.name || COCO_CLASSES[b.cls] || `object ${b.cls}`,
          score: b.conf,
          bbox: [b.x1, b.y1, Math.max(1, b.x2 - b.x1), Math.max(1, b.y2 - b.y1)],
        }));

        if (this.customModelReady && this.customModel) {
          try {
            const customRes = await this.customModel.predict(this.videoEl, {
              conf: this.minConfidence,
              iou: 0.45,
            });
            const customBoxes = (customRes && customRes.boxes ? customRes.boxes : [])
              .filter((b) => b.name && !/^\d+$/.test(b.name))
              .map((b) => ({
                label: b.name,
                score: b.conf,
                bbox: [b.x1, b.y1, Math.max(1, b.x2 - b.x1), Math.max(1, b.y2 - b.y1)],
              }));
            rawItems = rawItems.concat(customBoxes);
          } catch (_customErr) {
            // Keep primary object detection running if custom model hiccups
          }
        }
      } else if (this.backend === "ort-direct" && this.ortSession) {
        rawItems = await this._detectDirectOrt(vw, vh);
        this.lastInferenceMs = Math.round(performance.now() - t0);
      }

      const frameArea = vw * vh || 1;
      const nextAreas = new Map();
      const now = Date.now();

      const enriched = rawItems
        .filter((item) => item.score >= this.minConfidence)
        .slice(0, 15)
        .map((item) => {
          const [x, y, w, h] = item.bbox;
          const centerX = (x + w / 2) / vw;
          const areaRatio = (w * h) / frameArea;
          const heightRatio = h / vh;

          let zone = "directly in front of you";
          let shortZone = "center";
          if (centerX < 0.34) {
            zone = "on your left";
            shortZone = "left";
          } else if (centerX > 0.66) {
            zone = "on your right";
            shortZone = "right";
          }

          let proximity = "further away";
          if (areaRatio >= 0.22 || heightRatio >= 0.65) {
            proximity = "very close";
          } else if (areaRatio >= 0.07 || heightRatio >= 0.35) {
            proximity = "nearby";
          }

          const trackKey = `${item.label}:${shortZone}`;
          const prevSeenAt = this.lastSeenAtByKey.get(trackKey);
          const wasRecentlySeen = typeof prevSeenAt === "number" && now - prevSeenAt < 3000;
          const prevArea = this.previousAreaByKey.get(trackKey);
          const isApproaching =
            typeof prevArea === "number" &&
            areaRatio > 0.05 &&
            areaRatio - prevArea > 0.025 &&
            areaRatio / Math.max(prevArea, 0.01) >= 1.25;

          const existingMax = nextAreas.get(trackKey) || 0;
          if (areaRatio > existingMax) {
            nextAreas.set(trackKey, areaRatio);
          }

          const isHazard = HAZARD_CLASSES.has(item.class || item.label);
          const isObstacle = OBSTACLE_CLASSES.has(item.class || item.label);
          const priorityScore =
            (isApproaching ? 4 : 0) +
            (isHazard ? 3 : isObstacle ? 2 : 1) +
            (proximity === "very close" ? 3 : proximity === "nearby" ? 1.5 : 0) +
            (shortZone === "center" ? 1.5 : 0);

          return {
            label: item.label,
            score: item.score,
            bbox: [x, y, w, h],
            zone,
            shortZone,
            proximity,
            areaRatio,
            isHazard,
            isObstacle,
            isApproaching,
            wasRecentlySeen,
            trackKey,
            centerDistance: Math.abs(centerX - 0.5),
            priorityScore,
          };
        })
        .sort((a, b) => b.priorityScore - a.priorityScore);

      enriched.forEach((d) => this.lastSeenAtByKey.set(d.trackKey, now));
      this.previousAreaByKey = nextAreas;
      this.latestDetections = enriched;
      this._drawOverlay(enriched, vw, vh);
      return enriched;
    }

    async _detectDirectOrt(vw, vh) {
      const size = 640;
      if (!this.ortCanvas) {
        this.ortCanvas = document.createElement("canvas");
        this.ortCanvas.width = size;
        this.ortCanvas.height = size;
        this.ortCtx = this.ortCanvas.getContext("2d", { willReadFrequently: true });
      }

      // Letterbox-free direct resize matching YolosImageProcessor (do_pad=false)
      this.ortCtx.drawImage(this.videoEl, 0, 0, size, size);
      const imgData = this.ortCtx.getImageData(0, 0, size, size).data;
      const planeSize = size * size;
      const floatData = new Float32Array(3 * planeSize);

      for (let i = 0; i < planeSize; i++) {
        const px = i * 4;
        floatData[i] = imgData[px] / 255.0;
        floatData[planeSize + i] = imgData[px + 1] / 255.0;
        floatData[2 * planeSize + i] = imgData[px + 2] / 255.0;
      }

      const inputName = this.ortSession.inputNames[0];
      const inputTensor = new this.ortModule.Tensor("float32", floatData, [1, 3, size, size]);
      const outputMap = await this.ortSession.run({ [inputName]: inputTensor });
      const outputTensor = outputMap[this.ortSession.outputNames[0]];
      const data = outputTensor.data;
      const dims = outputTensor.dims;

      const scaleX = vw / size;
      const scaleY = vh / size;
      const items = [];

      // End-to-end YOLO26n output: [1, 300, 6] => [x1, y1, x2, y2, conf, cls]
      if (dims.length === 3 && dims[2] === 6) {
        const rows = dims[1];
        for (let i = 0; i < rows; i++) {
          const base = i * 6;
          const conf = data[base + 4];
          if (conf < this.minConfidence) continue;
          const x1 = Math.max(0, data[base] * scaleX);
          const y1 = Math.max(0, data[base + 1] * scaleY);
          const x2 = Math.min(vw, data[base + 2] * scaleX);
          const y2 = Math.min(vh, data[base + 3] * scaleY);
          const clsId = Math.round(data[base + 5]);
          items.push({
            label: COCO_CLASSES[clsId] || `object ${clsId}`,
            score: conf,
            bbox: [x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1)],
          });
        }
      }

      if (typeof inputTensor.dispose === "function") inputTensor.dispose();
      if (typeof outputTensor.dispose === "function") outputTensor.dispose();
      return items;
    }

    _drawOverlay(detections, vw, vh) {
      if (!this.canvasEl || !this.ctx) return;
      if (this.canvasEl.width !== vw || this.canvasEl.height !== vh) {
        this.canvasEl.width = vw;
        this.canvasEl.height = vh;
      }

      const ctx = this.ctx;
      ctx.clearRect(0, 0, vw, vh);

      detections.forEach((det) => {
        const [x, y, w, h] = det.bbox;
        const color =
          det.isApproaching || (det.isHazard && det.proximity !== "further away")
            ? "#ef4444"
            : det.isHazard || det.isObstacle
            ? "#facc15"
            : "#38bdf8";

        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(3, Math.round(vw / 320));
        ctx.strokeRect(x, y, w, h);

        const badgeText = `${det.label} ${Math.round(det.score * 100)}% (${det.shortZone})`;
        ctx.font = `bold ${Math.max(14, Math.round(vw / 55))}px system-ui, sans-serif`;
        const textWidth = ctx.measureText(badgeText).width;
        const boxHeight = Math.max(24, Math.round(vw / 36));
        const labelY = y > boxHeight + 4 ? y - boxHeight : y;

        ctx.fillStyle = "rgba(9, 13, 22, 0.86)";
        ctx.fillRect(x, labelY, textWidth + 14, boxHeight);

        ctx.fillStyle = color;
        ctx.fillText(badgeText, x + 7, labelY + boxHeight - 7);
      });
    }

    /**
     * Evaluates the latest detections for automatic object announcements.
     * Uses presence hysteresis and per-object cooldowns so static objects
     * are not repeated unnecessarily.
     */
    evaluateMonitoringAnnouncement(options = {}) {
      const hazardsOnly = Boolean(options.hazardsOnly);
      const now = Date.now();
      const detections = this.latestDetections;
      const currentKeys = new Set(detections.map((d) => d.trackKey));

      if (detections.length === 0) {
        this.lastFrameKeys = currentKeys;
        return null;
      }

      const candidates = detections.filter((det) => {
        if (hazardsOnly) {
          return det.isHazard || det.isApproaching || det.proximity === "very close";
        }
        return true;
      });

      for (const det of candidates) {
        const cooldownMs = det.isApproaching ? 4500 : det.isHazard ? 10000 : 16000;
        const lastAnnouncedAt = this.announcedCooldowns.get(det.trackKey) || 0;
        const isNew = !det.wasRecentlySeen && !this.lastFrameKeys.has(det.trackKey);

        if (now - lastAnnouncedAt < cooldownMs) {
          continue;
        }

        // Skip stationary objects that are already present unless approaching/urgent
        if (!isNew && !det.isApproaching && !(det.isHazard && det.proximity === "very close")) {
          continue;
        }

        this.announcedCooldowns.set(det.trackKey, now);
        this.lastFrameKeys = currentKeys;

        return {
          text: this._formatMonitoringPhrase(det),
          isHazard: det.isHazard || det.isApproaching || det.proximity === "very close",
        };
      }

      this.lastFrameKeys = currentKeys;
      return null;
    }

    _formatMonitoringPhrase(det) {
      const article = /^[aeiou]/i.test(det.label) ? "An" : "A";
      if (det.isApproaching) {
        return `Caution. There is ${article.toLowerCase()} ${det.label} approaching ${det.zone}.`;
      }
      if (det.shortZone === "center" && (det.isObstacle || det.proximity === "very close")) {
        return `There is ${article.toLowerCase()} ${det.label} directly in front of you.`;
      }
      if (det.isObstacle && det.proximity !== "further away") {
        return `There is ${article.toLowerCase()} ${det.label} ${det.zone}.`;
      }
      if (det.isHazard) {
        return `I can see ${article.toLowerCase()} ${det.label} ${det.proximity} ${det.zone}.`;
      }
      return `${article} ${det.label} is visible ${det.zone}.`;
    }

    /**
     * Checks whether a specific queried object (e.g. "chair", "bottle", "phone")
     * is currently visible in the camera view.
     */
    findObject(rawQuery) {
      const query = String(rawQuery || "").toLowerCase().trim();
      if (!query) {
        return this.buildSceneDescription("what_see");
      }

      const candidateLabels = new Set([query]);
      if (QUERY_SYNONYMS[query]) {
        QUERY_SYNONYMS[query].forEach((lbl) => candidateLabels.add(lbl));
      }
      // Also support partial matches (e.g. "water bottle" -> "bottle")
      for (const word of query.split(/\s+/)) {
        if (QUERY_SYNONYMS[word]) {
          QUERY_SYNONYMS[word].forEach((lbl) => candidateLabels.add(lbl));
        }
        candidateLabels.add(word);
      }

      const matches = this.latestDetections.filter((det) => {
        const lbl = det.label.toLowerCase();
        if (candidateLabels.has(lbl)) return true;
        for (const term of candidateLabels) {
          if (term.length >= 3 && (lbl.includes(term) || term.includes(lbl))) {
            return true;
          }
        }
        return false;
      });

      if (matches.length > 0) {
        const best = matches[0];
        const conf = Math.round(best.score * 100);
        const countNote = matches.length > 1 ? ` I see ${matches.length} in total.` : "";
        return `Yes, there is a ${best.label} ${best.zone}, ${best.proximity}, with ${conf} percent confidence.${countNote}`;
      }

      if (this.latestDetections.length === 0) {
        return `No ${query} is visible right now, and no other objects are currently detected.`;
      }

      const visible = this.latestDetections
        .slice(0, 3)
        .map((d) => d.label)
        .filter((v, idx, arr) => arr.indexOf(v) === idx)
        .join(", ");
      return `I don't see a ${query} right now. Currently visible: ${visible}.`;
    }

    /**
     * Returns the bounding box of the best matching detected object for targeted OCR.
     */
    getBestBoxForTarget(targetHint) {
      if (!targetHint || this.latestDetections.length === 0) return null;
      const hint = String(targetHint).toLowerCase().trim();
      const terms = new Set([hint, ...(QUERY_SYNONYMS[hint] || [])]);

      const match = this.latestDetections.find((det) => {
        const lbl = det.label.toLowerCase();
        if (terms.has(lbl)) return true;
        for (const t of terms) {
          if (t.length >= 3 && (lbl.includes(t) || t.includes(lbl))) return true;
        }
        return false;
      });

      return match ? match.bbox : null;
    }

    /**
     * Produces natural spoken responses for voice commands.
     */
    buildSceneDescription(mode = "describe") {
      const detections = this.latestDetections;
      if (!detections || detections.length === 0) {
        return "I don't see any recognized objects in front of the camera right now. Try panning slowly or moving to brighter lighting.";
      }

      if (mode === "identify") {
        const central = detections
          .slice()
          .sort((a, b) => a.centerDistance - b.centerDistance)[0];
        const confidence = Math.round(central.score * 100);
        return `This looks like a ${central.label} ${central.zone}, ${central.proximity}, with ${confidence} percent confidence.`;
      }

      if (mode === "hazards") {
        const hazards = detections.filter(
          (d) => d.isHazard || d.isApproaching || d.proximity === "very close" || (d.isObstacle && d.shortZone === "center")
        );
        if (hazards.length === 0) {
          return "No immediate hazards or close obstacles detected in your path.";
        }
        const topHazards = hazards.slice(0, 3).map((d) => this._formatMonitoringPhrase(d));
        return topHazards.join(" ");
      }

      if (mode === "what_see") {
        const summary = this._summarizeCountsAndZones(detections.slice(0, 5));
        return `I can see ${summary}.`;
      }

      // Full "Describe my surroundings"
      const centerClear = !detections.some(
        (d) => d.shortZone === "center" && d.proximity !== "further away"
      );
      const pathSentence = centerClear
        ? "The path directly ahead looks mostly clear."
        : "Watch your step ahead.";

      const byZone = {
        left: detections.filter((d) => d.shortZone === "left").slice(0, 2),
        center: detections.filter((d) => d.shortZone === "center").slice(0, 2),
        right: detections.filter((d) => d.shortZone === "right").slice(0, 2),
      };

      const parts = [pathSentence];
      if (byZone.center.length > 0) {
        parts.push(`Directly in front of you: ${this._joinLabels(byZone.center)}.`);
      }
      if (byZone.left.length > 0) {
        parts.push(`On your left: ${this._joinLabels(byZone.left)}.`);
      }
      if (byZone.right.length > 0) {
        parts.push(`On your right: ${this._joinLabels(byZone.right)}.`);
      }

      return parts.join(" ");
    }

    _joinLabels(items) {
      return items
        .map((d) => `${d.proximity === "very close" ? "a close " : "a "}${d.label}`)
        .join(" and ");
    }

    _summarizeCountsAndZones(items) {
      return items.map((d) => `a ${d.label} ${d.zone}`).join(", ");
    }
  }

  VisionMate.VisionEngine = VisionEngine;
})(window);
