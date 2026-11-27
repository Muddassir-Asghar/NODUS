// Graphs: how files connect, who calls what, class family tree, and inside one file.

import { api } from "../api.js";
import { state } from "../state.js";
import { cssVar, downloadBlob, fmt, h, icon, scoreBand, toast } from "../ui.js";
import { goCode } from "./overview.js";

const KINDS = {
  modules: { label: "How files connect", icon: "folder",
    desc: "Each box is a file. An arrow means one file uses (imports) another. Red arrows form a circle of files that all depend on each other." },
  calls: { label: "Who calls what", icon: "graph",
    desc: "Each dot is a function. An arrow means one function calls another. Colours show the most serious problem in that function." },
  classes: { label: "Class family tree", icon: "layers",
    desc: "Each box is a class. An arrow points from a class to the class it is built on (inherits from). Grey boxes come from outside your project." },
  structure: { label: "Inside a file", icon: "code",
    desc: "The structure of one file as the AI model sees it: definitions, decisions and calls. Darker orange means the model is more suspicious of that part." },
};
const ORANGE_RAMP = ["#ffedd5", "#fdba74", "#f97316", "#c2410c"];   // one hue, light -> dark (sequential)
const view = { kind: "modules", file: null, callsFile: "", layout: "tidy", showIsolated: false };
let cy = null;
let dagreReady = false;

function ensureDagre() {
  if (dagreReady) return true;
  if (typeof window.cytoscape === "function" && window.cytoscapeDagre) {
    try { window.cytoscape.use(window.cytoscapeDagre); } catch (e) { /* already registered */ }
    dagreReady = true;
  }
  return dagreReady;
}

function rampColor(p) {
  const k = Math.max(0, Math.min(ORANGE_RAMP.length - 1, Math.floor(p * ORANGE_RAMP.length)));
  return ORANGE_RAMP[p >= 0.999 ? ORANGE_RAMP.length - 1 : k];
}

function sevColor(sev) {
  return { high: cssVar("--sev-high-mark"), medium: cssVar("--sev-medium-mark"), low: cssVar("--sev-low-mark") }[sev] || cssVar("--bg-surface");
}

function legend(kind) {
  const L = (cls, color, text, style = "") => h("span", null, h("i", { class: cls, style: style || `background:${color}` }), text);
  if (kind === "modules") return [
    L("", `var(--good-mark)`, "Healthy file"), L("", `var(--sev-medium-mark)`, "Fair"), L("", `var(--sev-high-mark)`, "Needs work"),
    L("line", "", "Uses", `border-color:var(--text-light)`), L("dash", "", "Only for type hints", `border-color:var(--text-light)`),
    L("line", "", "Circular dependency", `border-color:var(--sev-high-mark)`), h("span", { class: "light", text: "Bigger box = more lines" })];
  if (kind === "calls") return [
    L("round", "", "Needs attention", `background:var(--sev-high-mark)`), L("round", "", "Worth a look", `background:var(--sev-medium-mark)`),
    L("round", "", "Minor", `background:var(--sev-low-mark)`), L("round", "", "No problems", `background:var(--bg-surface);border:1.5px solid var(--border-strong)`),
    h("span", { class: "light", text: "Bigger dot = more complex" })];
  if (kind === "classes") return [
    L("", "", "Your class", `background:var(--bg-surface);border:1.5px solid var(--text-muted)`),
    L("", "", "From outside the project", `background:var(--bg-subtle);border:1.5px dashed var(--text-light)`),
    L("", "", "Has problems", `background:var(--bg-surface);border:2.5px solid var(--sev-medium-mark)`)];
  return [h("span", null, "AI suspicion: low ", h("span", { class: "ramp", style: { background: `linear-gradient(90deg, ${ORANGE_RAMP.join(",")})` } }), " high"),
    L("", "", "Flagged by the model", `background:var(--bg-surface);border:2.5px solid var(--sev-high-mark)`),
    h("span", { class: "light", text: "Rounded = function · square = class · diamond = decision · oval = call" })];
}

function toElements(kind, g) {
  const nodes = [], edges = [];
  for (const n of g.nodes) {
    const d = { id: n.id, label: n.label, raw: n };
    if (kind === "modules") {
      d.color = cssVar(scoreBand(n.score).color);
      d.size = Math.min(80, 26 + Math.sqrt(n.lines || 1) * 1.6);
      d.border = n.in_cycle ? cssVar("--sev-high-mark") : cssVar("--border-strong");
      d.bw = n.in_cycle ? 3 : 1;
    } else if (kind === "calls") {
      d.color = sevColor(n.severity);
      d.size = Math.min(60, 18 + (n.cc || 1) * 2);
      d.border = n.severity ? d.color : cssVar("--border-strong");
      d.bw = 1.5;
    } else if (kind === "classes") {
      d.color = n.external ? cssVar("--bg-subtle") : cssVar("--bg-surface");
      d.border = n.external ? cssVar("--text-light") : n.issues ? cssVar("--sev-medium-mark") : cssVar("--text-muted");
      d.bw = n.issues ? 2.5 : 1.5;
      d.size = 30;
      d.style = n.external ? "dashed" : "solid";
    } else {
      d.color = rampColor(n.probability || 0);
      d.border = n.flagged ? cssVar("--sev-high-mark") : cssVar("--border-strong");
      d.bw = n.flagged ? 3 : 1;
      d.size = n.type === "METHOD" || n.type === "TYPE_DECL" ? 34 : 22;
      d.shape = { METHOD: "round-rectangle", TYPE_DECL: "rectangle", CONTROL_STRUCTURE: "diamond", CALL: "ellipse", RETURN: "round-tag" }[n.type] || "ellipse";
    }
    nodes.push({ data: d });
  }
  const ids = new Set(nodes.map((n) => n.data.id));
  g.edges.forEach((e, k) => {
    if (!ids.has(e.source) || !ids.has(e.target)) return;
    const d = { id: `e${k}`, source: e.source, target: e.target };
    d.color = e.cycle ? cssVar("--sev-high-mark") : cssVar("--text-light");
    d.style = e.import_kind === "typing" || e.relation === "calls" ? "dashed" : e.import_kind === "lazy" ? "dotted" : "solid";
    d.w = e.cycle ? 2.5 : 1.2;
    edges.push({ data: d });
  });
  return { nodes, edges };
}

function layoutOpts(name, n, nEdges = 1) {
  if (nEdges === 0) return { name: "grid", avoidOverlap: true, avoidOverlapPadding: 40, animate: false };
  if (name === "tidy") {
    return ensureDagre() ? { name: "dagre", rankDir: view.kind === "classes" ? "BT" : "LR", nodeSep: view.kind === "classes" ? 120 : 28,
      rankSep: view.kind === "modules" ? 90 : 130, animate: false }
      : { name: "breadthfirst", directed: true, spacingFactor: 1.1, animate: false };
  }
  if (name === "circle") return { name: "circle", animate: false };
  return { name: "cose", animate: false, nodeRepulsion: () => (n > 200 ? 9000 : 6000), idealEdgeLength: () => 70, numIter: n > 300 ? 600 : 1200 };
}

// Tidy layout that stays readable on big projects: linked nodes get a tree layout (turned top-to-bottom
// when left-to-right comes out as a tall thin column); nodes with no links go into a compact grid
// below it, sorted by path so files from the same folder sit together.
function applyLayout() {
  if (!cy) return;
  const nodes = cy.nodes(), nE = cy.edges().length;
  if (view.layout !== "tidy" || nE === 0 || !ensureDagre()) {
    cy.layout(layoutOpts(view.layout, nodes.length, nE)).run();
    return;
  }
  const linked = nodes.filter((n) => n.degree(false) > 0);
  const lonely = nodes.filter((n) => n.degree(false) === 0);
  const sub = linked.union(linked.edgesWith(linked));
  const opts = layoutOpts("tidy", linked.length, nE);
  sub.layout(opts).run();
  let bb = linked.boundingBox();
  if (opts.rankDir === "LR" && bb.h > 2.2 * bb.w) {
    sub.layout({ ...opts, rankDir: "TB" }).run();
    bb = linked.boundingBox();
  }
  if (!lonely.length) return;
  const cellW = 170, cellH = 90;
  const cols = Math.max(2, Math.min(lonely.length, Math.round(Math.max(bb.w / cellW, Math.sqrt(lonely.length * 2.2)))));
  const sorted = lonely.sort((a, b) => String(a.data("raw").path || a.data("raw").file || a.id())
    .localeCompare(String(b.data("raw").path || b.data("raw").file || b.id())));
  sorted.forEach((n, k) => {
    n.position({ x: bb.x1 + (k % cols) * cellW + cellW / 2, y: bb.y2 + 110 + Math.floor(k / cols) * cellH });
  });
}

function details(panel, kind, n) {
  if (!n) {
    panel.replaceChildren(h("h3", { text: "Details" }), h("p", { class: "muted small mt-s", text: "Click a box or dot to see what it is." }));
    return;
  }
  const kv = (pairs) => h("dl", { class: "kv" }, pairs.filter(Boolean).map(([k, v]) => [h("dt", { text: k }), h("dd", { text: v })]));
  const open = (file, line) => h("button", { class: "btn sm primary mt", type: "button", on: { click: () => goCode(file, line) } }, icon("code"), "Open in code");
  let body;
  if (kind === "modules") {
    body = [h("div", { class: "mono small", text: n.path }), kv([["Health", n.score === null ? "–" : `${n.score} / 100`], ["Problems", fmt.n(n.issues)],
      ["Lines", fmt.n(n.lines)], ["Uses", fmt.plural(n.imports, "file")], ["Used by", fmt.plural(n.imported_by, "file")]]),
    n.in_cycle ? h("div", { class: "notice bad mt" }, icon("high"), "Part of a circular dependency.") : null, open(n.path)];
  } else if (kind === "calls") {
    body = [h("div", { class: "mono small", text: n.file }), kv([["Complexity", n.cc], ["Lines", n.loc], ["Problems", fmt.n(n.issues)]]), open(n.file, n.line)];
  } else if (kind === "classes") {
    body = n.external ? [h("p", { class: "muted small mt-s", text: "This class comes from Python itself or from a library, not from your project." })]
      : [h("div", { class: "mono small", text: n.file }), kv([["Methods", n.methods], ["Lines", n.loc], ["Problems", fmt.n(n.issues)]]), open(n.file, n.line)];
  } else {
    const what = { METHOD: "Function", TYPE_DECL: "Class", CONTROL_STRUCTURE: "Decision (if / loop / try)", CALL: "Call", RETURN: "Return" }[n.type] || n.type;
    body = [kv([["Kind", what], ["Line", n.line], ["AI suspicion", `${Math.round((n.probability || 0) * 100)}%`]]),
      n.flagged ? h("div", { class: "notice warn mt" }, icon("medium"), "The AI model flagged this part as likely problematic.") : null,
      open(view.file, n.line)];
  }
  panel.replaceChildren(h("h3", { text: n.label }), ...body.filter(Boolean));
}

export async function render(root, params) {
  const p = state.project;
  root.classList.add("full");
  if (params.get("kind") && KINDS[params.get("kind")]) view.kind = params.get("kind");
  if (!view.file || !p.files.some((f) => f.path === view.file)) {
    view.file = state.codeFile || [...p.files].filter((f) => !f.parse_error).sort((a, b) => (b.issues || 0) - (a.issues || 0))[0]?.path || null;
  }

  const seg = h("div", { class: "segmented", role: "tablist" });
  const desc = h("p", { class: "muted small" });
  const controls = h("div", { class: "row wrap" });
  const legendBox = h("div", { class: "legend" });
  const canvas = h("div", { class: "graph-canvas" }, h("div", { id: "cy" }));
  const overlay = h("div", { class: "graph-overlay" });
  const side = h("aside", { class: "side-panel", "aria-label": "Details" });
  const tools = h("div", { class: "graph-tools no-print" },
    h("button", { class: "icon-btn", type: "button", title: "Fit to screen", "aria-label": "Fit to screen", on: { click: () => cy && cy.fit(undefined, 30) } }, icon("fit")),
    h("button", { class: "icon-btn", type: "button", title: "Zoom in", "aria-label": "Zoom in", on: { click: () => cy && cy.zoom({ level: cy.zoom() * 1.25, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } }) } }, icon("plus")),
    h("button", { class: "icon-btn", type: "button", title: "Save as picture", "aria-label": "Save as picture", on: { click: savePng } }, icon("image")));
  canvas.append(overlay, tools);
  root.append(h("div", { class: "graph-layout" },
    h("div", { class: "graph-main" }, h("div", { class: "graph-top" }, seg, desc, controls, legendBox), canvas), side));

  const draw = async () => {
    seg.replaceChildren(...Object.entries(KINDS).map(([k, m]) => h("button", { class: view.kind === k ? "on" : "", type: "button", role: "tab",
      "aria-selected": String(view.kind === k), on: { click: () => { view.kind = k; draw(); } } }, icon(m.icon, "icon-sm"), m.label)));
    desc.textContent = `${KINDS[view.kind].desc} Scroll to zoom, drag to move, click for details, double-click to open the code.`;
    // a whole-project call graph of a big project is a hairball: start with the file that has the most problems
    if (view.kind === "calls" && !view.callsChosen && !view.callsFile && p.summary.functions > 120) {
      view.callsFile = [...p.files].filter((f) => !f.parse_error && f.functions).sort((a, b) => (b.issues || 0) - (a.issues || 0))[0]?.path || "";
    }
    legendBox.replaceChildren(...legend(view.kind));
    const calls = view.kind === "calls";
    const chosen = calls ? view.callsFile : view.file;
    const fileSel = h("select", { class: "select", style: { width: "auto", maxWidth: "320px" }, "aria-label": "File",
      on: { change: (e) => { if (calls) { view.callsFile = e.target.value; view.callsChosen = true; } else view.file = e.target.value || null; draw(); } } },
      calls ? h("option", { value: "", text: "All files", selected: !chosen || null }) : null,
      p.files.filter((f) => !f.parse_error).map((f) => h("option", { value: f.path, text: f.path, selected: f.path === chosen || null })));
    const layoutSel = h("select", { class: "select", style: { width: "auto" }, "aria-label": "Layout",
      on: { change: (e) => { view.layout = e.target.value; applyLayout(); if (cy) cy.fit(undefined, 30); } } },
      [["tidy", "Tidy"], ["spread", "Spread out"], ["circle", "Circle"]].map(([v, t]) => h("option", { value: v, text: t, selected: view.layout === v || null })));
    const search = h("div", { class: "search", style: { width: "220px" } }, icon("search"),
      h("input", { class: "input", type: "search", placeholder: "Find…", "aria-label": "Find in graph", on: { input: (e) => findNodes(e.target.value) } }));
    const isolatedToggle = calls ? h("label", { class: "row small muted" }, h("input", { type: "checkbox", checked: view.showIsolated || null,
      on: { change: (e) => { view.showIsolated = e.target.checked; draw(); } } }), "Include functions with no calls") : null;
    controls.replaceChildren(...[
      view.kind === "calls" || view.kind === "structure" ? h("label", { class: "row small muted" }, view.kind === "calls" ? "Show:" : "File:", fileSel) : null,
      h("label", { class: "row small muted" }, "Layout:", layoutSel), search, isolatedToggle].filter(Boolean));
    details(side, view.kind, null);

    if (typeof window.cytoscape !== "function") {
      overlay.replaceChildren(h("div", { class: "card card-pad", style: { maxWidth: "420px" } },
        h("div", { class: "notice warn" }, icon("medium"), "The graph library could not be loaded. Graphs need an internet connection the first time.")));
      return;
    }
    overlay.replaceChildren(h("div", { class: "spinner lg" }));
    let g;
    try {
      g = view.kind === "structure" ? (view.file ? await api.structure(p.id, view.file) : { nodes: [], edges: [] })
        : await api.graph(p.id, view.kind, calls ? view.callsFile || null : null);
    } catch (e) {
      overlay.replaceChildren(h("div", { class: "card card-pad" }, h("div", { class: "notice bad" }, icon("xCircle"), e.message)));
      return;
    }
    overlay.replaceChildren();
    if (calls && !view.showIsolated && g.edges.length) {
      const linked = new Set(g.edges.flatMap((e) => [e.source, e.target]));
      const hidden = g.nodes.filter((n) => !linked.has(n.id)).length;
      g = { ...g, nodes: g.nodes.filter((n) => linked.has(n.id)) };
      if (hidden) overlay.append(h("div", { class: "notice info", style: { position: "absolute", left: "14px", bottom: "14px", maxWidth: "420px" } },
        icon("low"), `${fmt.plural(hidden, "function")} ${hidden === 1 ? "is" : "are"} hidden because ${hidden === 1 ? "it does" : "they do"} not call, and ${hidden === 1 ? "is" : "are"} not called by, any other function. Tick the box above to show ${hidden === 1 ? "it" : "them"}.`));
    }
    const lonely = view.kind === "modules" && g.nodes.length > 1 && !g.edges.length;
    if (!g.nodes.length) {
      overlay.replaceChildren(h("div", { class: "card card-pad empty" }, icon("graph"),
        h("div", { text: view.kind === "classes" ? "This project has no classes." : "Nothing to show here." })));
    } else if (view.kind === "modules" && g.nodes.length === 1) {
      overlay.append(h("div", { class: "notice info", style: { position: "absolute", left: "14px", bottom: "14px" } }, icon("low"), "There is only one file, so there are no connections between files."));
    } else if (lonely) {
      overlay.append(h("div", { class: "notice info", style: { position: "absolute", left: "14px", bottom: "14px", maxWidth: "420px" } }, icon("low"),
        "None of these files use each other, so there are no arrows. Each file stands on its own."));
    }
    if (g.truncated) toast("This graph is large, so only the most connected parts are shown. Pick a single file to see all of it.", "info", 6000);
    if (view.kind === "structure" && g.detector && g.detector !== "gnn") {
      overlay.append(h("div", { class: "notice warn", style: { position: "absolute", left: "14px", bottom: "14px", maxWidth: "380px" } }, icon("medium"),
        "The AI model is not loaded, so suspicion is estimated from code size only."));
    }
    renderCy(toElements(view.kind, g), (n) => details(side, view.kind, n));
  };
  draw();
}

// The browser can throw a canvas's pixels away (tab in the background under memory pressure, a
// graphics-driver reset). The canvas then comes back blank/black and the graph library does not
// repaint it by itself, so rebuild the graph in place, keeping positions, zoom and pan.
let lastRender = null;
let rebuildTimer = 0;

function canvasesLost() {
  return [...document.querySelectorAll("#cy canvas")].some((cv) => {
    try { const ctx = cv.getContext("2d"); return !!(ctx && ctx.isContextLost && ctx.isContextLost()); } catch (e) { return false; }
  });
}

function rebuild() {
  clearTimeout(rebuildTimer);
  rebuildTimer = setTimeout(() => {
    if (!cy || !lastRender || !document.getElementById("cy")) return;
    const positions = {};
    cy.nodes().forEach((n) => { positions[n.id()] = { ...n.position() }; });
    renderCy(lastRender.elements, lastRender.onSelect, { positions, zoom: cy.zoom(), pan: { ...cy.pan() } });
  }, 60);
}

function watchCanvases() {
  document.querySelectorAll("#cy canvas").forEach((cv) => {
    cv.addEventListener("contextlost", (e) => e.preventDefault());    // ask the browser to give it back
    cv.addEventListener("contextrestored", rebuild);
  });
}

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState !== "visible" || !cy) return;
  if (canvasesLost()) return;            // "contextrestored" follows and rebuilds
  rebuild();                             // cheap, and repaints a canvas the browser cleared silently
});

function renderCy(elements, onSelect, keep = null) {
  if (cy) { cy.destroy(); cy = null; }
  ensureDagre();
  lastRender = { elements, onSelect };
  const text = cssVar("--text");
  cy = window.cytoscape({
    container: document.getElementById("cy"),
    elements: keep ? { nodes: elements.nodes.map((n) => ({ ...n, position: keep.positions[n.data.id] })), edges: elements.edges } : elements,
    pixelRatio: Math.min(2, window.devicePixelRatio || 1),
    wheelSensitivity: 0.25,
    minZoom: 0.08,
    maxZoom: 3,
    style: [
      { selector: "node", style: {
        "background-color": "data(color)", "border-color": "data(border)", "border-width": "data(bw)",
        "border-style": (el) => el.data("style") || "solid",
        width: "data(size)", height: "data(size)", shape: (el) => el.data("shape") || (view.kind === "calls" ? "ellipse" : "round-rectangle"),
        label: "data(label)", "font-family": "Inter, sans-serif", "font-size": 13, "min-zoomed-font-size": 8, color: text, "text-valign": "bottom",
        "text-margin-y": 5, "text-wrap": "ellipsis", "text-max-width": "150px", "text-outline-color": cssVar("--bg-app"), "text-outline-width": 2 } },
      { selector: "edge", style: {
        width: "data(w)", "line-color": "data(color)", "target-arrow-color": "data(color)", "target-arrow-shape": "triangle",
        "arrow-scale": 0.8, "curve-style": "bezier", "line-style": "data(style)", opacity: 0.85 } },
      { selector: "node:selected", style: { "border-color": cssVar("--brand"), "border-width": 4 } },
      { selector: ".faded", style: { opacity: 0.15 } },
      { selector: ".match", style: { "border-color": cssVar("--brand"), "border-width": 4, color: cssVar("--brand-ink") } },
    ],
    layout: { name: "preset" },
  });
  watchCanvases();
  if (keep) { cy.zoom(keep.zoom); cy.pan(keep.pan); } else applyLayout();
  cy.on("tap", "node", (e) => {
    const n = e.target;
    cy.elements().removeClass("faded");
    cy.elements().not(n.closedNeighborhood()).addClass("faded");
    onSelect(n.data("raw"));
  });
  cy.on("tap", (e) => { if (e.target === cy) { cy.elements().removeClass("faded"); onSelect(null); } });
  cy.on("dbltap", "node", (e) => {
    const r = e.target.data("raw");
    if (r.external) return;
    goCode(r.path || r.file || view.file, r.line);
  });
  // names stay readable at any zoom: hovering a node shows what it is
  const tip = document.getElementById("tooltip");
  cy.on("mouseover", "node", (e) => {
    document.getElementById("cy").style.cursor = "pointer";
    const r = e.target.data("raw");
    const extra = r.score !== undefined && r.score !== null ? ` · health ${r.score}`
      : r.cc ? ` · complexity ${r.cc}` : r.probability !== undefined ? ` · AI suspicion ${Math.round(r.probability * 100)}%` : "";
    tip.textContent = `${r.label}${r.issues ? ` · ${fmt.plural(r.issues, "problem")}` : ""}${extra}`;
    tip.hidden = false;
    const box = document.getElementById("cy").getBoundingClientRect();
    const p = e.target.renderedPosition();
    tip.style.left = `${Math.min(window.innerWidth - tip.offsetWidth - 8, box.left + p.x + 12)}px`;
    tip.style.top = `${box.top + p.y - tip.offsetHeight - 12}px`;
  });
  cy.on("mouseout", "node", () => { document.getElementById("cy").style.cursor = ""; tip.hidden = true; });
  cy.on("viewport", () => { tip.hidden = true; });
  if (!keep) setTimeout(() => cy && cy.fit(undefined, 30), 30);
}

function findNodes(q) {
  if (!cy) return;
  cy.elements().removeClass("faded match");
  q = q.trim().toLowerCase();
  if (!q) return;
  const hits = cy.nodes().filter((n) => String(n.data("label")).toLowerCase().includes(q));
  if (!hits.length) return;
  cy.elements().not(hits).addClass("faded");
  hits.addClass("match");
  cy.animate({ fit: { eles: hits, padding: 80 }, duration: 250 });
}

function savePng() {
  if (!cy) return;
  const blob = cy.png({ full: true, scale: 2, bg: cssVar("--bg-surface"), output: "blob" });
  downloadBlob(blob, `nodus-${view.kind}.png`);
}

export function cleanup() {
  clearTimeout(rebuildTimer);
  lastRender = null;
  if (cy) { cy.destroy(); cy = null; }
  document.getElementById("tooltip").hidden = true;
}
