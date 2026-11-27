// Report: a printable, plain-language summary (print / save as PDF from the browser).

import { api } from "../api.js";
import { state } from "../state.js";
import { CATEGORY, CATEGORY_ORDER, SEVERITY, downloadBlob, fmt, gradeBadge, h, icon } from "../ui.js";

export async function render(root) {
  const p = state.project;
  const s = p.summary;
  const today = new Date().toLocaleDateString(undefined, { year: "numeric", month: "long", day: "numeric" });
  const bySev = {};
  for (const i of p.issues) (bySev[i.category] ||= { high: 0, medium: 0, low: 0 })[i.severity]++;
  const important = p.issues.filter((i) => i.severity !== "low").slice(0, 40);
  const unused = p.issues.filter((i) => i.category === "unused").slice(0, 40);
  const files = [...p.files].sort((a, b) => (a.score ?? 101) - (b.score ?? 101));

  const exportJson = () => {
    const data = { project: { name: p.name, source: p.source, created: p.created, github: p.github || null },
      generated: new Date().toISOString(), summary: s, files: p.files, issues: p.issues, duplicates: p.duplicates };
    downloadBlob(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }), `${p.name.replace(/[^\w.-]+/g, "_")}-health.json`);
  };

  const tbl = (head, rows) => h("table", { class: "tbl" }, h("thead", null, h("tr", null, head.map(([t, num]) => h("th", { class: num ? "num" : "", text: t })))),
    h("tbody", null, rows));

  root.append(h("div", { class: "report" },
    h("div", { class: "row wrap no-print", style: { justifyContent: "flex-end", marginBottom: "14px" } },
      h("button", { class: "btn primary", type: "button", on: { click: () => window.print() } }, icon("printer"), "Print or save as PDF"),
      h("button", { class: "btn", type: "button", on: { click: exportJson } }, icon("download"), "Download data (JSON)"),
      h("a", { class: "btn", href: api.downloadUrl(p.id) }, icon("archive"), "Download code")),
    h("article", { class: "card report-doc" },
      h("div", { class: "report-brand" }, h("span", { class: "brand-icon", style: { width: "28px", height: "28px" } }, icon("layers")), "Nodus code health report"),
      h("h1", { text: p.name }),
      h("p", { class: "muted", text: `Generated on ${today} · ${fmt.plural(s.files, "file")} · ${fmt.n(s.code_lines)} lines of code` }),

      h("h2", { text: "Summary" }),
      h("div", { class: "row", style: { gap: "16px", alignItems: "center" } }, gradeBadge(s.score, s.grade, "big"),
        h("div", null, h("div", { style: { fontWeight: 700, fontSize: "16px" }, text: `Health score ${s.score ?? "–"} out of 100 (${s.label || "–"})` }),
          h("div", { class: "muted", text: s.sentence || "" }))),
      h("p", { text: `Nodus found ${fmt.plural(s.issues, "problem")}: ${s.by_severity.high} that need attention, ${s.by_severity.medium} worth a look and ${s.by_severity.low} minor ones. ` +
        `${fmt.pct(s.duplication_percent)} of the code is repeated.` + (s.cycles.length ? ` ${fmt.plural(s.cycles.length, "group")} of files depend on each other in a circle.` : "") }),

      h("h2", { text: "Problems by type" }),
      tbl([["Type"], ["Problems", 1], [SEVERITY.high.label, 1], [SEVERITY.medium.label, 1], [SEVERITY.low.label, 1]],
        CATEGORY_ORDER.map((c) => {
          const b = bySev[c] || { high: 0, medium: 0, low: 0 };
          return h("tr", null, h("td", { text: CATEGORY[c].label }), h("td", { class: "num", text: s.by_category[c] }),
            h("td", { class: "num", text: b.high }), h("td", { class: "num", text: b.medium }), h("td", { class: "num", text: b.low }));
        })),

      h("h2", { text: "Key numbers" }),
      tbl([["Measure"], ["Value", 1]], [
        ["Files", fmt.n(s.files)], ["Lines of code", fmt.n(s.code_lines)], ["Functions", fmt.n(s.functions)], ["Classes", fmt.n(s.classes)],
        ["Average complexity per function", s.avg_complexity], ["Maintainability (0–100)", s.maintainability ?? "–"], ["Repeated code", fmt.pct(s.duplication_percent)],
      ].map(([k, v]) => h("tr", null, h("td", { text: k }), h("td", { class: "num", text: v })))),

      h("h2", { text: "Most important problems" }),
      important.length ? tbl([["Seriousness"], ["Type"], ["Problem"], ["Where"]], important.map((i) => h("tr", null,
        h("td", { class: "nowrap", text: SEVERITY[i.severity].label }), h("td", { class: "nowrap", text: CATEGORY[i.category].label }),
        h("td", null, h("div", { text: i.title }), h("div", { class: "small muted", text: i.how })),
        h("td", { class: "mono small", text: `${i.file}:${i.line}` }))))
        : h("p", { class: "muted", text: "No serious problems were found." }),
      p.issues.filter((i) => i.severity !== "low").length > important.length
        ? h("p", { class: "small muted", text: `Showing the first ${important.length}; the dashboard lists all of them.` }) : null,

      h("h2", { text: "Files, least healthy first" }),
      tbl([["File"], ["Health", 1], ["Problems", 1], ["Lines", 1]], files.slice(0, 60).map((f) => h("tr", null,
        h("td", { class: "mono small", text: f.path }), h("td", { class: "num", text: f.score ?? "not readable" }),
        h("td", { class: "num", text: f.issues }), h("td", { class: "num", text: f.lines })))),

      h("h2", { text: "Repeated code" }),
      p.duplicates.length ? tbl([["What"], ["Where"]], p.duplicates.slice(0, 25).map((g) => h("tr", null,
        h("td", { class: "nowrap", text: g.kind === "function" ? `Identical function (${g.lines} lines)` : `${g.lines} repeated lines` }),
        h("td", { class: "mono small", text: g.occurrences.map((o) => `${o.file}:${o.line}`).join(", ") }))))
        : h("p", { class: "muted", text: "No repeated code was found." }),

      h("h2", { text: "Unused code" }),
      unused.length ? tbl([["What"], ["Where"]], unused.map((i) => h("tr", null, h("td", { text: i.title }), h("td", { class: "mono small", text: `${i.file}:${i.line}` }))))
        : h("p", { class: "muted", text: "No unused code was found." }),

      h("h2", { text: "How this report was made" }),
      h("p", { class: "small muted", text: "Nodus reads the Python files without running them. Rule-based checks measure size, complexity, nesting, repeated code, unused code and design patterns; " +
        "an AI model trained on thousands of real projects (a graph neural network over the code's structure) adds its own findings, shown with a confidence percentage. " +
        "The health score starts at 100 and drops with each problem, more for serious ones, adjusted for the size of the code." }))));
}
