// Nodus dashboard: routing, top bar, AI status, background-review polling, theme, glossary.

import { api } from "./api.js";
import { on, setProject, state } from "./state.js";
import { CATEGORY, SEVERITY, clear, gradeBadge, h, hydrateIcons, icon, initTooltips, storage, toast } from "./ui.js";
import * as start from "./views/start.js";
import * as overview from "./views/overview.js";
import * as code from "./views/code.js";
import * as graphs from "./views/graphs.js";
import * as compare from "./views/compare.js";
import * as report from "./views/report.js";

const VIEWS = { start, overview, code, graphs, compare, report };
const TITLES = { start: "Start", overview: "Overview", code: "Code", graphs: "Graphs", compare: "Compare", report: "Report" };
const viewRoot = document.getElementById("view");
let current = null;
let renderToken = 0;

function parseHash() {
  const raw = location.hash.replace(/^#\/?/, "");
  const [name, query] = raw.split("?");
  return { name: VIEWS[name] ? name : "start", params: new URLSearchParams(query || "") };
}

async function ensureProject() {
  if (state.project) return true;
  const id = storage("nodus-project");
  if (!id) return false;
  try { setProject(await api.project(id)); return true; }
  catch (e) { storage("nodus-project", null); return false; }
}

async function route() {
  const token = ++renderToken;
  let { name, params } = parseHash();
  if (name !== "start" && !(await ensureProject())) {
    if (token !== renderToken) return;
    location.hash = "#/start";
    return;
  }
  if (token !== renderToken) return;
  if (current && VIEWS[current].cleanup) VIEWS[current].cleanup();
  current = name;
  viewRoot.className = "view";
  clear(viewRoot);
  document.title = state.project && name !== "start" ? `${TITLES[name]} · ${state.project.name} · Nodus` : "Nodus Code Health";
  document.querySelectorAll(".nav-item").forEach((a) => {
    a.classList.toggle("active", a.dataset.view === name);
    if (a.dataset.view === name) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  try {
    await VIEWS[name].render(viewRoot, params);
  } catch (e) {
    console.error(e);
    viewRoot.append(h("div", { class: "page" }, h("div", { class: "notice bad" }, icon("xCircle"),
      h("div", null, h("b", { text: "This page could not be shown. " }), e.message))));
  }
  viewRoot.scrollTop = 0;
}

function rerender() { route(); }

// ---- top bar --------------------------------------------------------------------------
function updateChrome() {
  const p = state.project;
  const chip = document.getElementById("project-chip");
  chip.hidden = !p;
  if (p) {
    chip.querySelector(".project-chip-name").textContent = p.name;
    const old = chip.querySelector(".grade-dot");
    old.replaceWith(gradeBadge(p.summary.score, p.summary.grade));
    chip.title = `${p.name}: health ${p.summary.score ?? "–"}/100`;
  }
  document.querySelectorAll("[data-needs-project]").forEach((a) => {
    a.classList.toggle("disabled", !p);
    a.setAttribute("aria-disabled", String(!p));
  });
  updateAiMini();
}

function updateAiMini() {
  const box = document.getElementById("ai-mini");
  const ai = state.project && state.project.ai_status;
  if (!ai || ai.state !== "running") { box.hidden = true; return; }
  box.hidden = false;
  box.replaceChildren(h("div", { class: "row", style: { gap: "8px" } }, h("div", { class: "spinner" }), h("b", { text: "AI review" })),
    h("div", { class: "mt-s", text: `${ai.done} of ${ai.total} files` }),
    h("div", { class: "progress mt-s" }, h("span", { style: { width: `${(100 * ai.done) / Math.max(1, ai.total)}%` } })));
}

async function refreshHealth() {
  const pill = document.getElementById("status-pill");
  const txt = pill.querySelector(".txt");
  try {
    state.health = await api.health();
    const gnn = state.health.gnn_model_loaded, llm = state.health.ollama && state.health.ollama.status === "online" && state.health.ollama.target_model_installed;
    pill.className = `status-pill ${gnn && llm ? "ok" : "warn"}`;
    txt.textContent = gnn && llm ? "AI ready" : gnn ? "AI fixes offline" : llm ? "AI review offline" : "Rules only";
    pill.title = `AI review (graph model): ${gnn ? "on" : "off"} · AI fixes (language model): ${llm ? "on" : "off"}`;
  } catch (e) {
    state.health = null;
    pill.className = "status-pill bad";
    txt.textContent = "Server offline";
    pill.title = e.message;
  }
}

// ---- background AI review ---------------------------------------------------------------
let pollTimer = null, lastDone = -1;
function watchReview() {
  clearTimeout(pollTimer);
  const p = state.project;
  if (!p || !p.ai_status || p.ai_status.state !== "running") return;
  pollTimer = setTimeout(async () => {
    if (!state.project || state.project.id !== p.id) return;
    try {
      const { ai_status } = await api.status(p.id);
      const finished = ai_status.state !== "running";
      if (finished || ai_status.done - lastDone >= 10 || lastDone < 0) {
        lastDone = ai_status.done;
        const fresh = await api.project(p.id);
        state.project = fresh;
        updateChrome();
        if (current === "overview" || current === "report" || (finished && current === "code")) rerender();
        if (finished && ai_status.state === "done") toast("The AI model finished reviewing your files.", "good");
      } else {
        state.project.ai_status = ai_status;
        updateAiMini();
      }
    } catch (e) { /* try again on the next tick */ }
    watchReview();
  }, 3000);
}

// ---- theme ----------------------------------------------------------------------------
function currentTheme() {
  const set = document.documentElement.dataset.theme;
  if (set) return set;
  return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}
function paintThemeButton() {
  const btn = document.getElementById("theme-btn");
  btn.replaceChildren(icon(currentTheme() === "dark" ? "sun" : "moon"));
}

// ---- glossary ---------------------------------------------------------------------------
const GLOSSARY = [
  ["gauge", "Health score", "A number from 0 to 100 for how easy the code is to work with. Every problem lowers it, serious ones more. It is adjusted for size, so a big project is not punished for being big. A (90+) excellent, B (80+) good, C (65+) fair, D (50+) needs work, F below 50."],
  [CATEGORY.complexity.icon, CATEGORY.complexity.label, "Functions that are very long, have many branches (if/else, loops), are deeply nested or take many inputs. They are hard to read and easy to break."],
  [CATEGORY.design.icon, CATEGORY.design.label, "The way parts of the code are organised makes them fragile: classes that do too much, code that reaches into other objects, or files that depend on each other in a circle."],
  [CATEGORY.duplication.icon, CATEGORY.duplication.label, "The same code written in more than one place. When you fix a bug in one copy, the others keep the bug."],
  [CATEGORY.unused.icon, CATEGORY.unused.label, "Imports, variables or functions nothing uses, and lines that can never run. Removing them makes the code shorter and clearer. \"Possibly unused\" means nothing inside the project uses it; check whether something outside does."],
  [SEVERITY.high.icon, "Needs attention / Worth a look / Minor", "How serious a problem is. Fix the ones that need attention first; minor ones are small clean-ups."],
  ["complexity", "Complexity", "Counts the decision paths through a function (every if, loop, and/or adds one). Up to 10 is easy to follow, above 15 is hard to test."],
  ["gauge", "Maintainability", "A standard measure (0–100) that combines size, complexity and comments. Higher is better; below 20 is hard to maintain."],
  ["ai", "AI review", "A graph neural network trained on thousands of real projects reads the structure of each file and points out parts that look problematic. The percentage is how sure it is."],
  ["wand", "Fix with AI", "An AI model rewrites the problem area. Nodus then checks the result: it must still be valid Python, keep the same public functions, keep working for the code in your other files that uses it, and not add new problems. To check that it still does the same thing, Nodus runs the project's own tests (in a locked-down sandbox) or, for a single function or class, checks generated from the original code. When neither is possible the result says \"Not tested\". Nothing changes until you choose to use the new version."],
  ["graph", "Graphs", "Pictures of how the code fits together: which files use which, which functions call which, which classes build on which, and the inside of a single file as the AI model sees it."],
];

function openHelp() {
  const body = document.getElementById("help-body");
  if (!body.childElementCount) {
    body.append(h("dl", null, GLOSSARY.map(([ic, term, text]) => [h("dt", null, icon(ic), term), h("dd", { text })])));
  }
  document.getElementById("help-drawer").classList.add("open");
  document.getElementById("help-drawer").setAttribute("aria-hidden", "false");
  document.getElementById("drawer-backdrop").hidden = false;
}
function closeHelp() {
  document.getElementById("help-drawer").classList.remove("open");
  document.getElementById("help-drawer").setAttribute("aria-hidden", "true");
  document.getElementById("drawer-backdrop").hidden = true;
}

// ---- boot -------------------------------------------------------------------------------
function boot() {
  hydrateIcons();
  initTooltips();
  paintThemeButton();
  document.getElementById("theme-btn").addEventListener("click", () => {
    const next = currentTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    storage("nodus-theme", next);
    paintThemeButton();
    rerender();
  });
  document.getElementById("help-btn").addEventListener("click", openHelp);
  document.getElementById("drawer-backdrop").addEventListener("click", closeHelp);
  document.querySelector("[data-close-drawer]").addEventListener("click", closeHelp);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeHelp(); });
  document.getElementById("project-chip").addEventListener("click", () => { location.hash = "#/overview"; });
  on((what) => {
    if (what === "project") { lastDone = -1; updateChrome(); watchReview(); }
  });
  window.addEventListener("hashchange", route);
  updateChrome();
  refreshHealth();
  setInterval(refreshHealth, 30000);
  route();
  ensureProject();             // reopen the last project in the background so the menu is ready
}

boot();
