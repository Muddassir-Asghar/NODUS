// Overview: the project's health at a glance, in plain language.

import { api } from "../api.js";
import { fixWithAI } from "../fix.js";
import { aiAvailable, state } from "../state.js";
import {
  CATEGORY, CATEGORY_ORDER, SEVERITY, aiTag, catTag, cssVar, fmt, gradeBadge, h, icon, scoreBand, scoreBar, sevTag,
} from "../ui.js";

export function goCode(path, line, issueId) {
  const q = new URLSearchParams({ file: path });
  if (line) q.set("line", line);
  if (issueId) q.set("issue", issueId);
  location.hash = `#/code?${q}`;
}

function ring(score) {
  const r = 56, c = 2 * Math.PI * r, band = scoreBand(score);
  const frac = Math.max(0, Math.min(1, (score ?? 0) / 100));
  const wrap = h("div", { class: "score-ring", role: "img", "aria-label": `Health score ${score ?? "unknown"} out of 100` });
  wrap.innerHTML = `<svg viewBox="0 0 132 132"><circle cx="66" cy="66" r="${r}" fill="none" stroke="var(--bg-subtle)" stroke-width="12"/>` +
    `<circle cx="66" cy="66" r="${r}" fill="none" stroke="var(${band.color})" stroke-width="12" stroke-linecap="round" ` +
    `stroke-dasharray="${(c * frac).toFixed(1)} ${c.toFixed(1)}"/></svg>`;
  wrap.append(h("div", { class: "num" }, h("b", { text: score ?? "–" }), h("span", { text: "out of 100" })));
  return wrap;
}

function headline(p) {
  const s = p.summary;
  const high = s.by_severity.high, med = s.by_severity.medium;
  const what = high ? `${fmt.plural(high, "problem")} need${high === 1 ? "s" : ""} attention`
    : med ? `${fmt.plural(med, "problem")} ${med === 1 ? "is" : "are"} worth a look` : "nothing urgent was found";
  return `${s.sentence || ""} ${s.issues ? `In total ${fmt.plural(s.issues, "problem")} ${s.issues === 1 ? "was" : "were"} found; ${what}.` : "No problems were found."}`;
}

function healthCard(p) {
  const s = p.summary;
  const filesWith = p.files.filter((f) => f.issues).length;
  return h("section", { class: "card health" }, ring(s.score),
    h("div", { class: "health-text" },
      h("h2", null, gradeBadge(s.score, s.grade), `Health: ${s.label || "–"}`,
        h("span", { class: "link small", tip: "The health score goes from 0 to 100. It drops with every problem, more for serious ones, and is adjusted for the size of the code so big projects are not punished for being big.", style: { cursor: "help" } }, icon("help", "icon-sm"))),
      h("p", { text: headline(p) }),
      h("div", { class: "facts" },
        h("span", null, h("b", { text: fmt.n(s.files) }), " files"),
        h("span", null, h("b", { text: fmt.n(s.code_lines) }), " lines of code"),
        h("span", null, h("b", { text: fmt.n(filesWith) }), " files with problems"),
        h("span", null, h("b", { text: fmt.pct(s.duplication_percent) }), " repeated code"),
        p.ai_status && p.ai_status.state === "done" ? h("span", null, icon("ai", "icon-sm"), " AI review complete") : null)));
}

function categoryTiles(p) {
  const desc = {
    complexity: "Long or tangled functions that are hard to read and change.",
    design: "Parts organised in a fragile way, like files that depend on each other in a circle.",
    duplication: "The same code written more than once, so fixes must be repeated.",
    unused: "Imports, variables and functions nothing uses, plus code that can never run.",
  };
  return h("section", { class: "grid g-4" }, CATEGORY_ORDER.map((c) => {
    const meta = CATEGORY[c];
    const open = () => {
      state.codeFilter = { cats: new Set([c]), sevs: null };
      const worst = [...p.files].filter((f) => (f.by_category || {})[c]).sort((a, b) => (b.by_category[c] || 0) - (a.by_category[c] || 0))[0];
      if (worst) goCode(worst.path); else location.hash = "#/code";
    };
    return h("div", { class: `card cat-tile c-${c}`, tabindex: "0", role: "button", "aria-label": `${meta.label}: ${p.summary.by_category[c]} problems`,
      on: { click: open, keydown: (e) => { if (e.key === "Enter") open(); } } },
      h("div", { class: "top" }, h("span", { class: "label" }, icon(meta.icon), meta.label), icon("arrowRight", "light")),
      h("div", { class: "count", text: fmt.n(p.summary.by_category[c]) }),
      h("p", { text: desc[c] }));
  }));
}

function categoryBars(p) {
  const counts = CATEGORY_ORDER.map((c) => p.summary.by_category[c]);
  const max = Math.max(1, ...counts);
  const bySev = {};
  for (const i of p.issues) (bySev[i.category] ||= { high: 0, medium: 0, low: 0 })[i.severity]++;
  const rows = CATEGORY_ORDER.map((c, k) => {
    const s = bySev[c] || { high: 0, medium: 0, low: 0 };
    const tip = `${CATEGORY[c].label}: ${fmt.plural(counts[k], "problem")} — ${s.high} need attention, ${s.medium} worth a look, ${s.low} minor`;
    return h("div", { class: "hbar hbar-hit", tip },
      h("span", { class: "lbl" }, icon(CATEGORY[c].icon), CATEGORY[c].label),
      h("div", { class: "bar-track" }, counts[k] ? h("div", { class: "bar", style: { width: `${(100 * counts[k]) / max}%`, background: `var(${CATEGORY[c].color})` } }) : null),
      h("span", { class: "val", text: fmt.n(counts[k]) }));
  });
  return h("section", { class: "card" },
    h("div", { class: "card-head" }, h("h2", { text: "Problems by type" })),
    h("div", { class: "card-body" }, rows,
      h("p", { class: "small light mt-s", text: "Hover a bar to see how serious the problems in it are." })));
}

function severityCard(p) {
  const s = p.summary.by_severity;
  return h("section", { class: "card" },
    h("div", { class: "card-head" }, h("h2", { text: "How serious are they?" })),
    h("div", { class: "card-body stack", style: { gap: "10px" } }, ["high", "medium", "low"].map((k) =>
      h("div", { class: `sev-tile sev-${k}` }, icon(SEVERITY[k].icon),
        h("div", { class: "n", text: fmt.n(s[k]) }),
        h("div", null, h("div", { class: "w", text: SEVERITY[k].label }), h("div", { class: "d", text: SEVERITY[k].desc }))))));
}

function topIssues(p) {
  const list = p.issues.slice(0, 8);
  const body = list.length ? list.map((i) => h("div", { class: "issue-row" },
    h("div", { class: "stack", style: { gap: "4px" } }, sevTag(i.severity), catTag(i.category)),
    h("div", null, h("div", { class: "t", text: i.title }),
      h("div", { class: "where" }, `${i.file} · line ${i.line}`, i.ai_confidence ? [" · ", aiTag(i.ai_confidence)] : null)),
    h("div", { class: "row" },
      h("button", { class: "btn sm", type: "button", on: { click: () => goCode(i.file, i.line, i.id) } }, icon("eye"), "View"),
      h("button", { class: "btn sm primary", type: "button", disabled: !aiAvailable() || null,
        tip: aiAvailable() ? "Let the AI suggest a fix and compare it with your code" : "AI fixes are offline",
        on: { click: () => fixWithAI(i.file, i) } }, icon("wand"), "Fix with AI"))))
    : [h("div", { class: "empty" }, icon("checkCircle"), h("div", { text: "Nothing to fix. Nice work." }))];
  return h("section", { class: "card" },
    h("div", { class: "card-head" }, h("h2", null, icon("target"), "Fix these first"),
      p.issues.length > 8 ? h("a", { class: "link small", href: "#/code", text: `See all ${p.issues.length}` }) : null),
    h("div", { class: "card-body" }, body));
}

function statStrip(p) {
  const s = p.summary;
  const items = [
    ["Lines of code", fmt.n(s.code_lines), "Lines that contain code (not blank, not comments)."],
    ["Functions", fmt.n(s.functions), "Functions and methods in the project."],
    ["Classes", fmt.n(s.classes), "Classes in the project."],
    ["Average complexity", s.avg_complexity, "How many decision paths a typical function has. Below 10 is easy to follow."],
    ["Maintainability", s.maintainability ?? "–", "A standard 0–100 measure of how easy the code is to maintain. Higher is better."],
  ];
  return h("section", { class: "card stat-strip" }, items.map(([k, v, tip]) =>
    h("div", { class: "stat", tip }, h("div", { class: "k", text: k }), h("div", { class: "v", text: v }))));
}

function filesTable(p) {
  let sortKey = "score", dir = 1, query = "";
  const tbody = h("tbody");
  const cols = [["path", "File"], ["score", "Health"], ["issues", "Problems", true], ["code_lines", "Lines", true], ["avg_complexity", "Complexity", true]];
  const head = h("tr", null, cols.map(([k, label, num]) => h("th", {
    class: `sortable ${num ? "num" : ""}`, tabindex: "0", "aria-sort": "none",
    on: { click: () => { dir = sortKey === k ? -dir : (k === "path" ? 1 : k === "score" ? 1 : -1); sortKey = k; draw(); } },
  }, label)));
  const draw = () => {
    const rows = p.files.filter((f) => f.path.toLowerCase().includes(query))
      .sort((a, b) => {
        const x = a[sortKey] ?? -1, y = b[sortKey] ?? -1;
        return (typeof x === "string" ? x.localeCompare(y) : x - y) * dir;
      });
    tbody.replaceChildren(...rows.map((f) => h("tr", { class: "click", tabindex: "0", on: { click: () => goCode(f.path), keydown: (e) => { if (e.key === "Enter") goCode(f.path); } } },
      h("td", null, h("span", { class: "mono", text: f.path }), f.parse_error ? h("span", { class: "tag sev-high", style: { marginLeft: "8px" }, tip: f.parse_error }, "cannot be read") : null,
        f.generated ? h("span", { class: "tag", style: { marginLeft: "8px" }, tip: "Written by a tool, not by a person, so it is not graded." }, "made by a tool") : null,
        (p.changed || []).includes(f.path) ? h("span", { class: "tag good", style: { marginLeft: "8px" } }, "changed") : null),
      h("td", null, f.score === null ? h("span", { class: "muted", text: "–" }) : scoreBar(f.score)),
      h("td", { class: "num", text: fmt.n(f.issues) }),
      h("td", { class: "num", text: fmt.n(f.code_lines) }),
      h("td", { class: "num", text: f.avg_complexity ?? "–" }))));
  };
  const search = h("div", { class: "search", style: { width: "260px" } }, icon("search"),
    h("input", { class: "input", type: "search", placeholder: "Find a file", "aria-label": "Find a file",
      on: { input: (e) => { query = e.target.value.toLowerCase(); draw(); } } }));
  draw();
  return h("section", { class: "card" },
    h("div", { class: "card-head" }, h("h2", null, icon("folder"), "Files"), search),
    h("div", { class: "card-body", style: { overflowX: "auto" } }, h("table", { class: "tbl" }, h("thead", null, head), tbody),
      h("p", { class: "small light mt-s", text: "Click a column to sort, or a file to see its code." })));
}

function duplicatesCard(p) {
  const groups = p.duplicates.slice().sort((a, b) => b.lines * b.occurrences.length - a.lines * a.occurrences.length).slice(0, 6);
  return h("section", { class: "card" },
    h("div", { class: "card-head" }, h("h2", null, icon("duplication"), "Repeated code"),
      h("span", { class: "tag cat-duplication", text: `${fmt.pct(p.summary.duplication_percent)} of the code` })),
    h("div", { class: "card-body" }, groups.length ? groups.map((g) => h("div", { class: "dup-group" },
      h("div", { class: "row small" }, h("b", { text: g.kind === "function" ? `Identical function, ${g.lines} lines` : `${g.lines} repeated lines` }),
        h("span", { class: "muted", text: `in ${g.occurrences.length} places` })),
      h("div", { class: "loc-list" }, g.occurrences.map((o) => h("button", { class: "loc", type: "button",
        on: { click: () => goCode(o.file, o.line) } }, `${o.name ? o.name + " · " : ""}${o.file}:${o.line}`)))))
      : h("div", { class: "empty" }, icon("checkCircle"), h("div", { text: "No repeated code found." }))));
}

function unusedCard(p) {
  const items = p.issues.filter((i) => i.category === "unused").slice(0, 10);
  return h("section", { class: "card" },
    h("div", { class: "card-head" }, h("h2", null, icon("unused"), "Unused code"),
      h("span", { class: "tag cat-unused", text: fmt.plural(p.summary.by_category.unused, "item") })),
    h("div", { class: "card-body" }, items.length ? h("div", { class: "ilist" }, items.map((i) =>
      h("div", { class: "it" }, icon(i.type === "Unreachable Code" ? "xCircle" : "unused"),
        h("div", null, h("div", { text: i.title }), h("button", { class: "link small", type: "button", text: `${i.file}:${i.line}`, on: { click: () => goCode(i.file, i.line, i.id) } })))))
      : h("div", { class: "empty" }, icon("checkCircle"), h("div", { text: "No unused code found." }))));
}

function complexCard(p) {
  const fns = p.summary.most_complex.filter((f) => f.cc > 1);
  return h("section", { class: "card" },
    h("div", { class: "card-head" }, h("h2", null, icon("complexity"), "Most complex functions"),
      h("span", { class: "small muted", tip: "Complexity counts the decision paths (if, for, while, and, or…). Above 15 is hard to test.", text: "What is complexity?" })),
    h("div", { class: "card-body", style: { overflowX: "auto" } }, fns.length ? h("table", { class: "tbl" },
      h("thead", null, h("tr", null, h("th", { text: "Function" }), h("th", { text: "File" }), h("th", { class: "num", text: "Complexity" }), h("th", { class: "num", text: "Lines" }))),
      h("tbody", null, fns.map((f) => h("tr", { class: "click", on: { click: () => goCode(f.file, f.line) } },
        h("td", { class: "mono", text: f.name }), h("td", { class: "muted mono", text: f.file }),
        h("td", { class: "num" }, h("b", { text: f.cc, style: { color: f.cc > 15 ? "var(--sev-high)" : f.cc > 10 ? "var(--sev-medium)" : "" } })),
        h("td", { class: "num", text: f.loc })))))
      : h("div", { class: "empty", text: "No functions found." })));
}

function notices(p) {
  const out = [];
  const ai = p.ai_status || {};
  if (ai.state === "running") {
    out.push(h("div", { class: "notice info" }, h("div", { class: "spinner" }),
      h("div", { style: { flex: "1" } }, h("b", { text: "The AI model is reviewing your files. " }),
        `${ai.done} of ${ai.total} done. New findings appear here automatically.`,
        h("div", { class: "progress mt-s" }, h("span", { style: { width: `${(100 * ai.done) / Math.max(1, ai.total)}%` } })))));
  } else if (ai.state === "unavailable") {
    out.push(h("div", { class: "notice info" }, icon("ai"), h("div", null, "The AI model is not loaded on this server, so the review uses rule-based checks only.")));
  }
  if (p.summary.unreadable_files.length) {
    out.push(h("div", { class: "notice warn" }, icon("medium"), h("div", null,
      h("b", { text: `${fmt.plural(p.summary.unreadable_files.length, "file")} could not be read` }),
      " (they are not valid Python 3, for example old Python 2 code): ",
      h("span", { class: "mono small", text: p.summary.unreadable_files.slice(0, 6).join(", ") + (p.summary.unreadable_files.length > 6 ? " …" : "") }))));
  }
  const gen = p.summary.generated_files || [];
  if (gen.length) {
    out.push(h("div", { class: "notice info" }, icon("low"), h("div", null,
      h("b", { text: `${fmt.plural(gen.length, "file")} ${gen.length === 1 ? "was" : "were"} made by a tool` }),
      " (for example code generated from protobuf / gRPC definitions). Nobody edits these by hand, so they are shown but not graded: ",
      h("span", { class: "mono small", text: gen.slice(0, 4).join(", ") + (gen.length > 4 ? " …" : "") }))));
  }
  if ((p.changed || []).length) {
    out.push(h("div", { class: "notice good" }, icon("checkCircle"), h("div", { style: { flex: "1" } },
      h("b", { text: `You changed ${fmt.plural(p.changed.length, "file")}. ` }), "Download the updated code to use it.")),
    );
  }
  return out;
}

export async function render(root) {
  const p = state.project;
  const s = p.summary;
  const src = { github: `GitHub · ${p.github && p.github.ref ? p.github.ref : "default branch"}`, zip: "Zip upload", file: "Single file", sample: "Demo project" }[p.source] || p.source;
  root.append(h("div", { class: "page stack" },
    h("div", { class: "page-head", style: { marginBottom: "0" } },
      h("div", null, h("h1", { text: p.name }),
        h("p", null, src, " · added ", p.created, p.github && p.github.url ? [" · ", h("a", { class: "link", href: p.github.url, target: "_blank", rel: "noopener" }, "open on GitHub")] : null)),
      h("div", { class: "row wrap" },
        h("a", { class: "btn", href: api.downloadUrl(p.id) }, icon("download"), "Download code"),
        h("a", { class: "btn", href: "#/report" }, icon("report"), "Report"))),
    notices(p),
    s.score === null ? h("div", { class: "notice warn" }, icon("medium"), "None of the files could be read, so there is nothing to score.") : healthCard(p),
    categoryTiles(p),
    h("div", { class: "grid g-2" }, categoryBars(p), severityCard(p)),
    topIssues(p),
    statStrip(p),
    filesTable(p),
    h("div", { class: "grid g-2" }, duplicatesCard(p), unusedCard(p)),
    complexCard(p)));
}

export { cssVar };
