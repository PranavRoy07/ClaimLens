// ClaimLens Online PWA Service Worker (v5)
// Clears all old offline caches and routes all requests live to the FastAPI backend.
const SW_VERSION = "claimlens-online-pwa-v5";

self.addEventListener("install", () => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) => Promise.all(keys.map((k) => caches.delete(k)))).then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  event.respondWith(fetch(event.request));
});
