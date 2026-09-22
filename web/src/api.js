const BASE = import.meta.env.VITE_API_BASE || "";

async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `Request failed (${res.status})`);
  return body;
}

const json = (method, body) => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  meta: () => request("/api/meta"),
  backends: () => request("/api/backends"),
  clips: () => request("/api/clips"),
  models: () => request("/api/models"),
  audioUrl: (id) => `${BASE}/api/clips/${id}/audio`,
  upload: (items, startSec) => {
    const fd = new FormData();
    items.forEach((it) => {
      fd.append("files", it.file);
      fd.append("labels", it.label || "");
      fd.append("tonics", it.tonic || "");
    });
    fd.append("start_sec", String(startSec || 0));
    return request("/api/clips", { method: "POST", body: fd });
  },
  relabel: (id, raga_label) => request(`/api/clips/${id}`, json("PATCH", { raga_label })),
  remove: (id) => request(`/api/clips/${id}`, { method: "DELETE" }),
  train: (params) => request("/api/models/train", json("POST", params)),
  classify: (params) => request("/api/classify", json("POST", params)),
};
