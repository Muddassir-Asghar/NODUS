// Thin client for the Nodus API. Every error becomes an ApiError with a readable message.

export class ApiError extends Error {
  constructor(message, status, detail) { super(message); this.status = status; this.detail = detail; }
}

async function req(method, url, body) {
  const init = { method, headers: {} };
  if (body instanceof Blob || body instanceof ArrayBuffer) {
    init.body = body;
    init.headers["Content-Type"] = "application/octet-stream";
  } else if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers["Content-Type"] = "application/json";
  }
  let r;
  try {
    r = await fetch(url, init);
  } catch (e) {
    throw new ApiError("Cannot reach the Nodus server. Make sure it is running (./run_nodus).", 0);
  }
  if (!r.ok) {
    let msg = r.statusText || "Request failed", detail = null;
    try {
      const j = await r.json();
      detail = j.detail;
      if (typeof j.detail === "string") msg = j.detail;
      else if (j.detail && j.detail.message) msg = j.detail.message;
      else if (Array.isArray(j.detail)) msg = j.detail.map((d) => d.msg).join("; ");
    } catch (e) { /* not JSON */ }
    throw new ApiError(msg, r.status, detail);
  }
  return r.json();
}

const enc = encodeURIComponent;

export const api = {
  health: () => req("GET", "/health"),
  projects: () => req("GET", "/api/projects"),
  project: (id) => req("GET", `/api/projects/${id}`),
  status: (id) => req("GET", `/api/projects/${id}/status`),
  remove: (id) => req("DELETE", `/api/projects/${id}`),
  upload: (file) => req("POST", `/api/projects/upload?filename=${enc(file.name)}`, file),
  github: (url) => req("POST", "/api/projects/github", { url }),
  sample: () => req("POST", "/api/projects/sample"),
  file: (id, path) => req("GET", `/api/projects/${id}/file?path=${enc(path)}`),
  original: (id, path) => req("GET", `/api/projects/${id}/original?path=${enc(path)}`),
  graph: (id, kind, file) => req("GET", `/api/projects/${id}/graph?kind=${kind}${file ? `&file=${enc(file)}` : ""}`),
  structure: (id, path) => req("GET", `/api/projects/${id}/structure?path=${enc(path)}`),
  writeFile: (id, path, source) => req("POST", `/api/projects/${id}/files`, { path, source }),
  restore: (id, path) => req("POST", `/api/projects/${id}/restore`, { path }),
  downloadUrl: (id) => `/api/projects/${id}/download`,
  compare: (before, after, file_name, project_id) => req("POST", "/api/compare", { before, after, file_name, project_id }),
  refactor: (payload) => req("POST", "/refactor-smell", payload),
};
