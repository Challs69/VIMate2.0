const CACHE_VERSION = "visionmate-shell-v2";
const CDN_CACHE = "visionmate-cdn-v2";

const APP_SHELL_ASSETS = [
  "./",
  "./index.html",
  "./styles.css",
  "./js/audio.js",
  "./js/camera.js",
  "./js/vision.js",
  "./js/ocr.js",
  "./js/voice.js",
  "./js/app.js",
];

const CACHEABLE_CDN_HOSTS = new Set([
  "cdn.jsdelivr.net",
  "cdn.pyke.io",
  "unpkg.com",
  "tessdata.projectnaptha.com",
]);

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_VERSION)
      .then((cache) => cache.addAll(APP_SHELL_ASSETS))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((k) => k !== CACHE_VERSION && k !== CDN_CACHE)
            .map((k) => caches.delete(k))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;

  const url = new URL(req.url);

  // Skip large ONNX model downloads here; vision.js caches the model in IndexedDB
  if (url.pathname.endsWith(".onnx") || url.hostname.endsWith("hf.co")) {
    return;
  }

  // Same-origin app shell: network-first with cache fallback so updates apply promptly
  if (url.origin === self.location.origin) {
    event.respondWith(
      fetch(req)
        .then((resp) => {
          if (resp && resp.ok) {
            const copy = resp.clone();
            caches.open(CACHE_VERSION).then((cache) => cache.put(req, copy));
          }
          return resp;
        })
        .catch(() => caches.match(req).then((hit) => hit || caches.match("./index.html")))
    );
    return;
  }

  // Versioned CDN libraries, WASM runtimes, and Tesseract traineddata: cache-first for offline reliability
  if (CACHEABLE_CDN_HOSTS.has(url.hostname)) {
    event.respondWith(
      caches.match(req).then((cached) => {
        if (cached) return cached;
        return fetch(req).then((resp) => {
          if (resp && resp.ok) {
            const copy = resp.clone();
            caches.open(CDN_CACHE).then((cache) => cache.put(req, copy));
          }
          return resp;
        });
      })
    );
  }
});
