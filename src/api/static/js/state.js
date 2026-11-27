// App-wide state with a tiny change feed.

import { storage } from "./ui.js";

const listeners = new Set();

export const state = {
  project: null,          // full payload of GET /api/projects/{id}
  health: null,           // GET /health
  compare: null,          // the comparison shown in the Compare view
  codeFile: null,         // file open in the Code view
  codeFilter: { cats: null, sevs: null },   // null = all
};

export function on(fn) { listeners.add(fn); return () => listeners.delete(fn); }
export function emit(what) { listeners.forEach((fn) => fn(what)); }

export function setProject(p) {
  state.project = p;
  if (p) storage("nodus-project", p.id); else storage("nodus-project", null);
  emit("project");
}

export function aiAvailable() {
  const o = state.health && state.health.ollama;
  return !!(o && o.status === "online" && o.target_model_installed);
}

export function fileInfo(path) {
  return state.project ? state.project.files.find((f) => f.path === path) : null;
}
