// Shared UI helpers: element builder, icons, plain-language metadata, syntax highlighting,
// toasts, modals and tooltips.

const ICONS = {
  layers: '<path d="M12 2 2 7l10 5 10-5-10-5z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/>',
  folder: '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
  file: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>',
  home: '<path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z"/>',
  gauge: '<path d="m12 14 4-4"/><path d="M3.3 19a9 9 0 1 1 17.4 0"/>',
  code: '<path d="m16 18 6-6-6-6"/><path d="m8 6-6 6 6 6"/>',
  graph: '<circle cx="6" cy="6" r="3"/><circle cx="18" cy="6" r="3"/><circle cx="12" cy="18" r="3"/><path d="M8 8.5 10.8 15.4M16 8.5 13.2 15.4M9 6h6"/>',
  columns: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M12 4v16"/>',
  report: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h6M9 9h2"/>',
  help: '<circle cx="12" cy="12" r="9"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3"/><path d="M12 17h.01"/>',
  moon: '<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  x: '<path d="M18 6 6 18M6 6l12 12"/>',
  upload: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m17 8-5-5-5 5"/><path d="M12 3v12"/>',
  download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/><path d="M12 15V3"/>',
  github: '<path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-3.9a3.4 3.4 0 0 0-.9-2.6c3.1-.4 6.4-1.5 6.4-6.9A5.4 5.4 0 0 0 20 4.8 5 5 0 0 0 19.9 1S18.7.7 16 2.5a13.4 13.4 0 0 0-7 0C6.3.7 5.1 1 5.1 1A5 5 0 0 0 5 4.8a5.4 5.4 0 0 0-1.5 3.7c0 5.4 3.3 6.5 6.4 6.9a3.4 3.4 0 0 0-.9 2.6V22"/>',
  sparkles: '<path d="m12 3 1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 3v4M17 5h4M5 17v4M3 19h4"/>',
  high: '<path d="M7.9 2h8.2L22 7.9v8.2L16.1 22H7.9L2 16.1V7.9z"/><path d="M12 8v4M12 16h.01"/>',
  medium: '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
  low: '<circle cx="12" cy="12" r="9"/><path d="M12 16v-4M12 8h.01"/>',
  check: '<path d="M20 6 9 17l-5-5"/>',
  checkCircle: '<circle cx="12" cy="12" r="9"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
  xCircle: '<circle cx="12" cy="12" r="9"/><path d="m15 9-6 6M9 9l6 6"/>',
  wand: '<path d="M15 4V2M15 16v-2M8 9h2M20 9h2M17.8 11.8 19 13M15 9h.01M17.8 6.2 19 5M3 21l9-9M12.2 6.2 11 5"/>',
  trash: '<path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
  refresh: '<path d="M21 12a9 9 0 1 1-2.6-6.4L21 8"/><path d="M21 3v5h-5"/>',
  fit: '<path d="M8 3H5a2 2 0 0 0-2 2v3M21 8V5a2 2 0 0 0-2-2h-3M3 16v3a2 2 0 0 0 2 2h3M16 21h3a2 2 0 0 0 2-2v-3"/>',
  image: '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.1-3.1a2 2 0 0 0-2.8 0L6 21"/>',
  chev: '<path d="m6 9 6 6 6-6"/>',
  arrowRight: '<path d="M5 12h14M13 6l6 6-6 6"/>',
  copy: '<rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
  undo: '<path d="M3 7v6h6"/><path d="M21 17a9 9 0 0 0-15-6.7L3 13"/>',
  complexity: '<path d="M16 3h5v5M4 20 21 3M21 16v5h-5M15 15l6 6M4 4l5 5"/>',
  design: '<path d="M4 7h3a2 2 0 1 1 4 0h3v3a2 2 0 1 1 0 4v3h-3a2 2 0 1 0-4 0H4v-3a2 2 0 1 0 0-4z"/>',
  duplication: '<path d="m17 2 4 4-4 4"/><path d="M3 11v-1a4 4 0 0 1 4-4h14"/><path d="m7 22-4-4 4-4"/><path d="M21 13v1a4 4 0 0 1-4 4H3"/>',
  unused: '<path d="m7 21-4.3-4.3a1 1 0 0 1 0-1.4l9.6-9.6a1 1 0 0 1 1.4 0l5.6 5.6a1 1 0 0 1 0 1.4L13 21"/><path d="M22 21H7M5 11l9 9"/>',
  ai: '<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 9h6v6H9zM9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
  external: '<path d="M15 3h6v6M10 14 21 3M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>',
  eye: '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
  list: '<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  printer: '<path d="M6 9V2h12v7M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="8"/>',
  archive: '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M10 3v2h2v2h-2v2h2v2h-2"/>',
  shield: '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  target: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
  panel: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M15 4v16"/>',
};

export function icon(name, cls = "") {
  const span = document.createElement("span");
  span.className = "ic-wrap" + (cls ? " " + cls : "");
  span.style.display = "inline-flex";
  span.innerHTML = `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${ICONS[name] || ICONS.low}</svg>`;
  return span;
}

export function hydrateIcons(root = document) {
  root.querySelectorAll("[data-icon]").forEach((el) => {
    if (el.dataset.iconDone) return;
    el.dataset.iconDone = "1";
    el.prepend(icon(el.dataset.icon));
  });
}

// h("div", {class: "x", on: {click}}, child, ...)
export function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "text") el.textContent = v;
      else if (k === "html") el.innerHTML = v;            // only for markup we generated and escaped
      else if (k === "on") for (const [ev, fn] of Object.entries(v)) el.addEventListener(ev, fn);
      else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
      else if (k === "dataset") Object.assign(el.dataset, v);
      else if (k === "tip") el.dataset.tip = v;
      else el.setAttribute(k, v === true ? "" : v);
    }
  }
  appendAll(el, children);
  return el;
}

function appendAll(el, children) {
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}

export function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); return el; }

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export const fmt = {
  n: (v) => (v === null || v === undefined ? "–" : Number(v).toLocaleString()),
  pct: (v) => (v === null || v === undefined ? "–" : `${Number(v).toFixed(v < 10 ? 1 : 0)}%`),
  plural: (n, one, many) => `${fmt.n(n)} ${n === 1 ? one : (many || one + "s")}`,
};

// ---------------------------------------------------------------------------------------
// plain-language metadata
// ---------------------------------------------------------------------------------------
export const SEVERITY = {
  high: { label: "Needs attention", icon: "high", desc: "Likely to cause bugs or make changes risky. Fix these first." },
  medium: { label: "Worth a look", icon: "medium", desc: "Makes the code harder to work with. Fix when you can." },
  low: { label: "Minor", icon: "low", desc: "Small clean-ups. Nice to fix, not urgent." },
};
export const CATEGORY = {
  complexity: { label: "Hard to follow", icon: "complexity", color: "--cat-complexity" },
  design: { label: "Design problems", icon: "design", color: "--cat-design" },
  duplication: { label: "Repeated code", icon: "duplication", color: "--cat-duplication" },
  unused: { label: "Unused code", icon: "unused", color: "--cat-unused" },
};
export const CATEGORY_ORDER = ["complexity", "design", "duplication", "unused"];

export function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

// health bands: status colours, always shown together with the grade letter / label
export function scoreBand(score) {
  if (score === null || score === undefined) return { color: "--text-light", word: "Not scored" };
  if (score >= 80) return { color: "--good-mark", word: "Good" };
  if (score >= 65) return { color: "--sev-medium-mark", word: "Fair" };
  return { color: "--sev-high-mark", word: "Needs work" };
}

export function sevTag(sev) {
  const s = SEVERITY[sev] || SEVERITY.low;
  return h("span", { class: `tag sev-${sev}`, tip: s.desc }, icon(s.icon), s.label);
}
export function catTag(cat) {
  const c = CATEGORY[cat] || { label: cat, icon: "low" };
  return h("span", { class: `tag cat-${cat}` }, icon(c.icon), c.label);
}
export function aiTag(conf) {
  return h("span", { class: "tag ai", tip: "Found by the AI model. The percentage is how sure the model is." },
    icon("ai"), `AI ${Math.round(conf * 100)}%`);
}
export function gradeBadge(score, grade, size = "") {
  const b = scoreBand(score);
  const el = h("span", { class: size === "big" ? "big-grade" : "grade-dot", text: grade || "–" });
  el.style.background = `var(${b.color})`;
  el.title = `${b.word}${score !== null && score !== undefined ? ` (${score}/100)` : ""}`;
  return el;
}
export function scoreBar(score) {
  const b = scoreBand(score);
  return h("div", { class: "scorebar", tip: `${b.word}: ${score ?? "–"} out of 100` },
    h("div", { class: "track" }, h("div", { class: "fill", style: { width: `${score ?? 0}%`, background: `var(${b.color})` } })),
    h("b", { text: score ?? "–" }));
}

// ---------------------------------------------------------------------------------------
// Python syntax highlighting (line based, keeps triple-quoted strings across lines)
// ---------------------------------------------------------------------------------------
const KW = new Set(("False None True and as assert async await break class continue def del elif else except finally " +
  "for from global if import in is lambda nonlocal not or pass raise return try while with yield match case").split(" "));
const BI = new Set(("print len range int str float list dict set tuple bool open isinstance issubclass super self cls " +
  "enumerate zip map filter sorted reversed min max sum any all type object getattr setattr hasattr iter next " +
  "Exception ValueError TypeError KeyError IndexError RuntimeError NotImplementedError").split(" "));

export function highlightPython(source) {
  const out = [];
  let triple = null;
  for (const line of source.split("\n")) {
    let i = 0, html = "", prevWord = "";
    const span = (cls, text) => { html += `<span class="tok-${cls}">${esc(text)}</span>`; };
    if (triple) {
      const end = line.indexOf(triple);
      if (end < 0) { span("str", line); out.push(html); continue; }
      span("str", line.slice(0, end + 3)); i = end + 3; triple = null;
    }
    const lead = line.match(/^\s*@[\w.]+/);
    if (lead && i === 0) { html += esc(lead[0].replace(/@[\w.]+$/, "")); span("deco", lead[0].trim()); i = lead[0].length; }
    while (i < line.length) {
      const rest = line.slice(i);
      let m;
      if (rest[0] === "#") { span("com", rest); break; }
      if ((m = rest.match(/^([rRbBuUfF]{0,2})("""|'''|"|')/))) {
        const q = m[2], start = m[0].length;
        if (q.length === 3) {
          const end = rest.indexOf(q, start);
          if (end < 0) { span("str", rest); triple = q; break; }
          span("str", rest.slice(0, end + 3)); i += end + 3; continue;
        }
        let j = start;
        while (j < rest.length && rest[j] !== q) j += rest[j] === "\\" ? 2 : 1;
        span("str", rest.slice(0, j + 1)); i += j + 1; continue;
      }
      if ((m = rest.match(/^(0[xXoObB][\da-fA-F_]+|\d[\d_]*(\.\d*)?([eE][+-]?\d+)?j?|\.\d+)/)) && !/\w/.test(line[i - 1] || "")) {
        span("num", m[0]); i += m[0].length; continue;
      }
      if ((m = rest.match(/^[A-Za-z_]\w*/))) {
        const w = m[0];
        if (prevWord === "def" || prevWord === "class") span("def", w);
        else if (KW.has(w)) span("kw", w);
        else if (BI.has(w)) span("bi", w);
        else html += esc(w);
        prevWord = w; i += w.length; continue;
      }
      if (rest[0] !== " ") prevWord = "";
      html += esc(rest[0]); i += 1;
    }
    out.push(html);
  }
  return out;
}

// ---------------------------------------------------------------------------------------
// toasts, modals, tooltips
// ---------------------------------------------------------------------------------------
export function toast(message, kind = "info", ms = 4200) {
  const ic = { good: "checkCircle", bad: "xCircle", info: "low" }[kind] || "low";
  const t = h("div", { class: `toast ${kind}`, role: "status" }, icon(ic), h("div", null, message));
  document.getElementById("toasts").append(t);
  setTimeout(() => t.remove(), ms);
}

export function modal({ title, body, actions = [], dismissable = true }) {
  const root = document.getElementById("modal-root");
  const box = h("div", { class: "modal", role: "dialog", "aria-modal": "true", "aria-label": title });
  const back = h("div", { class: "modal-back" }, box);
  const close = () => { back.remove(); document.removeEventListener("keydown", onKey); };
  const onKey = (e) => { if (e.key === "Escape" && dismissable) close(); };
  if (title) box.append(h("h2", { text: title }));
  if (body) box.append(body);
  if (actions.length) {
    box.append(h("div", { class: "actions" }, actions.map((a) =>
      h("button", { class: `btn ${a.primary ? "primary" : ""} ${a.danger ? "danger" : ""}`, type: "button",
        on: { click: () => { if (a.onClick) a.onClick(close); else close(); } } }, a.icon ? icon(a.icon) : null, a.label))));
  }
  if (dismissable) back.addEventListener("click", (e) => { if (e.target === back) close(); });
  document.addEventListener("keydown", onKey);
  root.append(back);
  const f = box.querySelector("button.primary, input, button");
  if (f) setTimeout(() => f.focus(), 30);
  return { close, box };
}

export function confirmDialog(title, text, okLabel = "Continue", danger = false) {
  return new Promise((resolve) => {
    modal({ title, body: h("p", { class: "muted", text }), actions: [
      { label: "Cancel", onClick: (c) => { c(); resolve(false); } },
      { label: okLabel, primary: !danger, danger, onClick: (c) => { c(); resolve(true); } },
    ] });
  });
}

export function busy(title, lines = [], note = "") {
  const steps = h("div", { class: "steps" }, lines.map((l) =>
    h("div", { class: "step" }, h("span", { class: "bullet" }, icon("clock", "icon-sm")), l)));
  const timer = h("span", { class: "muted small" });
  const body = h("div", null,
    h("div", { class: "row", style: { margin: "10px 0 14px" } }, h("div", { class: "spinner lg" }),
      h("div", null, h("div", { text: note || "Working on it…" }), timer)), steps);
  const m = modal({ title, body, dismissable: false });
  const t0 = Date.now();
  const tick = setInterval(() => { timer.textContent = `${Math.round((Date.now() - t0) / 1000)} s`; }, 500);
  const setStep = (k) => [...steps.children].forEach((s, i) => {
    s.className = "step" + (i < k ? " done" : i === k ? " active" : "");
    s.firstChild.replaceChildren(i < k ? icon("check", "icon-sm") : i === k ? h("div", { class: "spinner" }) : icon("clock", "icon-sm"));
  });
  setStep(0);
  return { setStep, close: () => { clearInterval(tick); m.close(); } };
}

export function initTooltips() {
  const tip = document.getElementById("tooltip");
  let cur = null;
  document.addEventListener("mouseover", (e) => {
    const el = e.target.closest("[data-tip]");
    if (el === cur) return;
    cur = el;
    if (!el) { tip.hidden = true; return; }
    tip.textContent = el.dataset.tip;
    tip.hidden = false;
    const r = el.getBoundingClientRect();
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let x = r.left + r.width / 2 - tw / 2, y = r.top - th - 8;
    if (y < 6) y = r.bottom + 8;
    x = Math.max(6, Math.min(window.innerWidth - tw - 6, x));
    tip.style.left = `${x}px`; tip.style.top = `${y}px`;
  });
  document.addEventListener("scroll", () => { tip.hidden = true; cur = null; }, true);
}

export function downloadBlob(blob, name) {
  const a = h("a", { href: URL.createObjectURL(blob), download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

export function storage(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key);
    if (value === null) localStorage.removeItem(key); else localStorage.setItem(key, value);
  } catch (e) { /* storage unavailable (private mode, blocked) */ }
  return null;
}
