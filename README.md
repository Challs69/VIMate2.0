# VisionMate – AI-Powered Visual Assistant

VisionMate is a free, zero-API-key, offline-capable browser-based visual assistant designed to help blind and visually impaired users understand their surroundings through live object detection, on-demand OCR text reading, automatic object and hazard announcements, and natural voice commands.

## Features

- **Ultralytics YOLO26n ONNX (WebGPU + WASM Fallback)**: Runs [Ultralytics YOLO26n](https://github.com/ultralytics/inference/tree/main/web) via `@ultralytics/yolo` and ONNX Runtime Web directly in the browser, preferring WebGPU acceleration and falling back automatically to WebAssembly/CPU.
- **Offline Caching**: Downloads and caches `yolo26n.onnx` (~9.5 MB) in IndexedDB and caches app shell + WASM/OCR assets via Service Worker (`sw.js`) so VisionMate keeps working offline after the first load.
- **Live Camera Recognition**: Supports laptop webcams and mobile rear/front cameras (`Switch Camera`).
- **Automatic Object Announcements**: Announces newly appearing objects and approaching hazards with presence hysteresis and cooldowns to avoid repetitive chatter.
- **Voice Assistant**: Ask natural questions such as *"What can you see?"*, *"What is in front of me?"*, *"Is there a chair nearby?"*, *"What objects are visible?"*, *"Read this bottle"*, *"Read the price"*, or *"Read the signboard"*.
- **On-Demand OCR Text Reading**: Captures a contrast-enhanced (and optionally object-cropped) frame and reads visible text aloud via Tesseract.js.
- **Accessible UI**: Large controls, High Contrast mode, keyboard shortcuts (`D`, `I`, `R`, `H`, `M`, `V`, `C`, `P`, `Esc`), and ARIA live regions.

## Running Locally

Because browsers require `http://localhost` (or `https://`) for camera, microphone, WebGPU, and Service Worker features, serve the folder with any static HTTP server:

```bash
cd visionmate
python -m http.server 8080
```

Then open `http://localhost:8080` in Chrome or Edge.
