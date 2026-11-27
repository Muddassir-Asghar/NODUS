// Code: file tree, highlighted source with problems marked, and plain-language explanations.

import { api } from "../api.js";
import { fixWithAI } from "../fix.js";
import { aiAvailable, state } from "../state.js";
import {
  CATEGORY, CATEGORY_ORDER, SEVERITY, aiTag, catTag, fmt, gradeBadge, h, highlightPython, icon, scoreBand, sevTag, toast,
} from "../ui.js";
import { goCode } from "./overview.js";

const SEV_RANK = { high: 0, medium: 1, low: 2 };
const closedDirs = new Set();

function buildTree(files) {
  const root = { dirs: new Map(), files: [] };
  for (const f of files) {
    const parts = f.path.split("/");
    let node = root;
    for (const d of parts.slice(0, -1)) {
      if (!node.dirs.has(d)) node.dirs.set(d, { dirs: new Map(), files: [] });
      node = node.dirs.get(d);
    }
    node.files.push(f);
  }
  return root;
}

function treeView(files, current, query) {
  const wrap = h("div", { class: "tree", role: "tree" });
  const shown = query ? files.filter((f) => f.path.toLowerCase().includes(query)) : files;
  const draw = (node, prefix, depth, into) => {
    for (const [name, child] of [...node.dirs.entries()].sort()) {
      const key = prefix + name + "/";
      const closed = closedDirs.has(key) && !query;
      const count = countIssues(child);
      const dir = h("div", { class: `tree-dir ${closed ? "closed" : ""}`, style: { paddingLeft: `${8 + depth * 14}px` }, role: "treeitem",
        "aria-expanded": String(!closed),
        on: { click: () => { if (closed) closedDirs.delete(key); else closedDirs.add(key); rerenderTree(); } } },
        icon("chev", "chev"), icon("folder", "icon-sm"), h("span", { text: name, style: { flex: "1" } }),
        count ? h("span", { class: "cnt", text: count }) : null);
      into.append(dir);
      if (!closed) draw(child, key, depth + 1, into);
    }
    for (const f of node.files.sort((a, b) => a.path.localeCompare(b.path))) {
      const band = scoreBand(f.score);
      into.append(h("div", { class: `tree-file ${f.path === current ? "active" : ""}`, style: { paddingLeft: `${22 + depth * 14}px` },
        role: "treeitem", tabindex: "0", title: f.path,
        on: { click: () => goCode(f.path), keydown: (e) => { if (e.key === "Enter") goCode(f.path); } } },
        h("span", { class: "dot", style: { background: `var(${band.color})` }, tip: `${band.word}${f.score !== null ? ` (${f.score}/100)` : ""}` }),
        h("span", { class: "fname", text: f.path.split("/").pop() }),
        f.issues ? h("span", { class: "cnt", text: f.issues }) : null));
    }
  };
  draw(buildTree(shown), "", 0, wrap);
  if (!shown.length) wrap.append(h("div", { class: "empty small", text: "No file matches." }));
  return wrap;
}

function countIssues(node) {
  let n = node.files.reduce((a, f) => a + (f.issues || 0), 0);
  for (const c of node.dirs.values()) n += countIssues(c);
  return n;
}

let rerenderTree = () => {};

export async function render(root, params) {
  const p = state.project;
  root.classList.add("full");
  const known = (f) => f && p.files.some((x) => x.path === f);
  const wanted = params.get("file");
  const path = (known(wanted) && wanted) || (known(state.codeFile) && state.codeFile) ||
    [...p.files].sort((a, b) => (b.issues || 0) - (a.issues || 0))[0]?.path;
  if (wanted && !known(wanted)) setTimeout(() => toast(`"${wanted}" is not part of this project, so the file with the most problems is shown instead.`, "info"), 50);
  if (!path) { root.append(h("div", { class: "empty" }, "This project has no files.")); return; }
  state.codeFile = path;

  // ---- files pane -------------------------------------------------------------------
  let query = "";
  const treeBox = h("div", { class: "pane-body" });
  rerenderTree = () => treeBox.replaceChildren(treeView(p.files, path, query));
  rerenderTree();
  const filesPane = h("div", { class: "pane files-pane" },
    h("div", { class: "pane-head" }, h("div", { class: "row space-between" }, h("b", { text: "Files" }), h("span", { class: "small muted", text: fmt.n(p.files.length) })),
      h("div", { class: "search" }, icon("search"), h("input", { class: "input", type: "search", placeholder: "Find a file", "aria-label": "Find a file",
        on: { input: (e) => { query = e.target.value.toLowerCase(); rerenderTree(); } } }))),
    treeBox);

  // ---- code + issues panes (filled after loading) -----------------------------------
  const codeScroll = h("div", { class: "code-scroll" }, h("div", { class: "empty" }, h("div", { class: "spinner lg", style: { margin: "0 auto" } })));
  const toolbar = h("div", { class: "code-toolbar" });
  const codePane = h("div", { class: "pane" }, toolbar, codeScroll);
  const issuesHead = h("div", { class: "pane-head" });
  const issuesBody = h("div", { class: "pane-body" });
  const issuesPane = h("div", { class: "pane issues-pane" }, issuesHead, issuesBody);
  const layout = h("div", { class: "code-layout" }, filesPane, codePane, issuesPane);
  root.append(layout);

  let data;
  try { data = await api.file(p.id, path); }
  catch (e) { codeScroll.replaceChildren(h("div", { class: "notice bad", style: { margin: "20px" } }, icon("xCircle"), e.message)); return; }

  const info = data.info || {};
  const lines = data.source.split("\n");
  const html = highlightPython(data.source);
  const filter = state.codeFilter;
  const visible = () => data.issues.filter((i) => (!filter.cats || filter.cats.has(i.category)) && (!filter.sevs || filter.sevs.has(i.severity)));

  // toolbar
  toolbar.append(...[
    gradeBadge(info.score, info.score !== null && info.score !== undefined ? scoreLetter(info.score) : "–"),
    h("span", { class: "fname", text: path, title: path }),
    data.changed ? h("span", { class: "tag good" }, icon("check"), "changed by you") : null,
    info.parse_error ? h("span", { class: "tag sev-high", tip: info.parse_error }, "cannot be read") : null,
    info.generated ? h("span", { class: "tag", tip: "Written by a tool, not by a person, so it is not graded." }, "made by a tool") : null,
    h("span", { class: "small muted", text: `${fmt.n(info.lines)} lines · ${fmt.plural(data.issues.length, "problem")}` }),
    h("div", { style: { flex: "1" } }),
    data.changed ? h("button", { class: "btn sm", type: "button", on: { click: () => compareWithOriginal(p.id, path) } }, icon("columns"), "Compare with original") : null,
    h("button", { class: "btn sm primary", type: "button", disabled: !aiAvailable() || !!info.parse_error || !!info.generated || null,
      tip: aiAvailable() ? "Let the AI suggest an improved version of this file" : "AI fixes are offline",
      on: { click: () => fixWithAI(path, null) } }, icon("wand"), "Improve file with AI"),
    h("button", { class: "btn sm ghost issues-toggle", type: "button", "aria-label": "Show problems", title: "Show problems",
      on: { click: () => layout.classList.toggle("show-issues") } }, icon("panel"))].filter(Boolean));

  // code
  const rows = lines.map((_, k) => `<div class="cl" data-line="${k + 1}"><span class="n">${k + 1}</span><span class="m"></span><span class="t">${html[k] || " "}</span></div>`);
  const codeEl = h("div", { class: "code", role: "region", "aria-label": `Source of ${path}` });
  codeEl.innerHTML = rows.join("");
  codeScroll.replaceChildren(codeEl);
  const lineEl = (n) => codeEl.children[n - 1];

  const markLines = () => {
    codeEl.querySelectorAll(".cl.sev-high, .cl.sev-medium, .cl.sev-low").forEach((el) => el.classList.remove("sev-high", "sev-medium", "sev-low"));
    codeEl.querySelectorAll(".cl .m").forEach((el) => { el.className = "m"; el.replaceChildren(); });
    const best = new Map(), starts = new Map();
    for (const i of visible()) {
      const span = i.end_line - i.line;
      const a = i.line, b = span <= 12 ? i.end_line : i.line;        // long ranges: mark the first line only
      for (let n = a; n <= b && n <= lines.length; n++) {
        if (!best.has(n) || SEV_RANK[i.severity] < SEV_RANK[best.get(n)]) best.set(n, i.severity);
      }
      if (!starts.has(a) || SEV_RANK[i.severity] < SEV_RANK[starts.get(a).severity]) starts.set(a, i);
    }
    best.forEach((sev, n) => lineEl(n) && lineEl(n).classList.add(`sev-${sev}`));
    starts.forEach((i, n) => {
      const el = lineEl(n);
      if (!el) return;
      const m = el.querySelector(".m");
      m.classList.add(`sev-${i.severity}`);
      m.append(icon(SEVERITY[i.severity].icon));
      m.dataset.tip = `${SEVERITY[i.severity].label}: ${i.title}`;
      m.onclick = () => select(i.id, false);
    });
  };

  // issues pane
  let selected = params.get("issue");
  const select = (id, scrollCode = true) => {
    selected = id;
    const issue = data.issues.find((i) => i.id === id);
    codeEl.querySelectorAll(".cl.sel").forEach((el) => el.classList.remove("sel"));
    issuesBody.querySelectorAll(".issue-card.sel").forEach((el) => el.classList.remove("sel"));
    if (!issue) return;
    for (let n = issue.line; n <= Math.min(issue.end_line, lines.length); n++) lineEl(n) && lineEl(n).classList.add("sel");
    const card = issuesBody.querySelector(`[data-id="${id}"]`);
    if (card) { card.classList.add("sel"); card.scrollIntoView({ block: "nearest", behavior: "smooth" }); }
    if (scrollCode) scrollToLine(issue.line);
  };
  const scrollToLine = (n) => {
    const el = lineEl(n);
    if (el) codeScroll.scrollTo({ top: el.offsetTop - codeScroll.clientHeight / 3, behavior: "smooth" });
  };

  const chips = () => {
    const make = (kind, key, label, swatch) => {
      const set = filter[kind];
      const on = !set || set.has(key);
      return h("button", { class: `chip ${on && set ? "on" : ""}`, type: "button", "aria-pressed": String(!!(on && set)),
        on: { click: () => {
          const all = kind === "cats" ? CATEGORY_ORDER : ["high", "medium", "low"];
          let s = filter[kind] ? new Set(filter[kind]) : new Set();
          if (!filter[kind]) s = new Set([key]);
          else if (s.has(key)) s.delete(key); else s.add(key);
          filter[kind] = s.size === 0 || s.size === all.length ? null : s;
          drawIssues(); markLines();
        } } }, swatch ? h("span", { class: "swatch", style: { background: `var(${swatch})` } }) : null, label);
    };
    return h("div", { class: "stack", style: { gap: "8px" } },
      h("div", { class: "filters", role: "group", "aria-label": "Filter by type" },
        CATEGORY_ORDER.map((c) => make("cats", c, CATEGORY[c].label, CATEGORY[c].color))),
      h("div", { class: "filters", role: "group", "aria-label": "Filter by seriousness" },
        ["high", "medium", "low"].map((s) => make("sevs", s, SEVERITY[s].label))));
  };

  const drawIssues = () => {
    const list = visible().sort((a, b) => a.line - b.line || SEV_RANK[a.severity] - SEV_RANK[b.severity]);
    issuesHead.replaceChildren(
      h("div", { class: "row space-between" }, h("b", { text: "Problems in this file" }),
        h("span", { class: "small muted", text: list.length === data.issues.length ? fmt.n(list.length) : `${list.length} of ${data.issues.length}` })),
      chips());
    if (!data.issues.length) {
      issuesBody.replaceChildren(h("div", { class: "empty" }, icon("checkCircle"), h("div", { text: info.parse_error ? `This file is not valid Python 3 (${info.parse_error}), so it could not be checked.`
        : info.generated ? "This file was made by a tool (it says so at the top), so it is not checked. Change the source it was generated from instead."
          : "No problems found in this file." })));
      return;
    }
    if (!list.length) { issuesBody.replaceChildren(h("div", { class: "empty", text: "No problems match these filters." })); return; }
    issuesBody.replaceChildren(...list.map((i) => issueCard(i, select, path)));
    if (selected) select(selected, false);
  };

  drawIssues();
  markLines();
  const startLine = Number(params.get("line"));
  if (selected) setTimeout(() => select(selected, true), 60);
  else if (startLine) setTimeout(() => scrollToLine(startLine), 60);
}

function scoreLetter(s) { return s >= 90 ? "A" : s >= 80 ? "B" : s >= 65 ? "C" : s >= 50 ? "D" : "F"; }

function issueCard(i, select, path) {
  const lines = i.end_line > i.line ? `Lines ${i.line}–${i.end_line}` : `Line ${i.line}`;
  return h("div", { class: "issue-card", "data-id": i.id, tabindex: "0", role: "button",
    on: { click: () => select(i.id), keydown: (e) => { if (e.key === "Enter") select(i.id); } } },
    h("div", { class: "row wrap", style: { gap: "6px" } }, sevTag(i.severity), catTag(i.category), i.ai_confidence ? aiTag(i.ai_confidence) : null),
    h("div", { class: "t", text: i.title }),
    h("div", { class: "why", text: i.why }),
    i.likely ? h("div", { class: "small muted mt-s", text: `The model thinks it is most likely: ${i.likely}` }) : null,
    i.copies && i.copies.length ? h("div", { class: "loc-list" }, h("span", { class: "small muted", text: "Also in:" }),
      i.copies.map((c) => {
        const target = parseCopy(c);
        return h("button", { class: "loc", type: "button", on: { click: (e) => { e.stopPropagation(); goCode(target.file, target.line); } } }, c);
      })) : null,
    h("div", { class: "how" }, icon("checkCircle"), h("span", null, h("b", { text: "How to fix: " }), i.how)),
    h("div", { class: "foot" }, h("span", { class: "small muted", text: lines }),
      h("button", { class: "btn xs primary", type: "button", disabled: !aiAvailable() || null,
        tip: aiAvailable() ? "Let the AI suggest a fix for this problem" : "AI fixes are offline",
        on: { click: (e) => { e.stopPropagation(); fixWithAI(path, i); } } }, icon("wand"), "Fix with AI")));
}

function parseCopy(c) {
  // "file.py:12"  or  "Class.func (pkg/file.py)"
  let m = c.match(/^(.+):(\d+)$/);
  if (m) return { file: m[1], line: Number(m[2]) };
  m = c.match(/\(([^)]+)\)$/);
  return { file: m ? m[1] : state.codeFile, line: null };
}

async function compareWithOriginal(pid, path) {
  try {
    const [orig, cur] = await Promise.all([api.original(pid, path), api.file(pid, path)]);
    const cmp = await api.compare(orig.source, cur.source, path, pid);
    state.compare = { path, before: orig.source, after: cur.source, cmp, origin: "changes" };
    location.hash = "#/compare";
  } catch (e) { toast(e.message, "bad"); }
}
