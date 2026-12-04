// Compare: old and new versions side by side, with the analytics of both.

import { api } from "../api.js";
import { setProject, state } from "../state.js";
import {
  SEVERITY, catTag, confirmDialog, downloadBlob, fmt, gradeBadge, h, highlightPython, icon, sevTag, toast,
} from "../ui.js";
import { goCode } from "./overview.js";

const ORIGIN = { ai: ["wand", "AI suggestion"], changes: ["undo", "Your changes since upload"], upload: ["upload", "Version you provided"] };

const METRICS = [
  ["Health score", (s) => s.score, +1, "0–100, higher is better."],
  ["Problems found", (s) => s.issues, -1],
  ["Hard to follow", (s) => (s.by_category || {}).complexity || 0, -1],
  ["Design problems", (s) => (s.by_category || {}).design || 0, -1],
  ["Repeated code", (s) => (s.by_category || {}).duplication || 0, -1],
  ["Unused code", (s) => (s.by_category || {}).unused || 0, -1],
  ["Lines of code", (s) => s.code_lines, 0, "Neither better nor worse on its own."],
  ["Functions", (s) => s.functions, 0, "Splitting long functions often increases this, which is fine."],
  ["Average complexity", (s) => s.avg_complexity, -1, "Decision paths per function. Lower is easier to follow."],
  ["Highest complexity", (s) => s.max_complexity, -1],
  ["Maintainability", (s) => s.maintainability, +1, "A standard 0–100 measure. Higher is better."],
];

// The overall verdict of an AI fix. "status" is the strict level (instructions_iteration_2.md §4.2):
// "verified" needs passing tests or generated behaviour checks, so a fix that was never run is
// never shown as safe. Reviews saved before Iteration 2 have no status: they fall back to the old flag,
// which only meant "no check failed".
function verdictBadge(v) {
  const b = (cls, ic, text, tip) => h("span", { class: `badge ${cls}`, ...(tip ? { tip } : {}) }, icon(ic), text);
  const bs = v.behaviour_status;
  switch (v.status) {
    case "improved": return b("good", "shield", "Passed every check and fixed the problem");
    case "verified": return b("good", "shield", "Passed every check");
    case "safe": return b("warn", "medium", "Still works the same, but did not pass every check",
      "Its behaviour was checked, but it adds new problems or the AI reviewer had concerns. See the checks below.");
    case "no_change": return b("neutral", "low", "The AI did not change the code");
    case "rejected": return b("bad", "xCircle", "Did not pass the safety checks");
    case "unverified":
      if (bs === "regression") return b("bad", "xCircle", "Changes what the code does");
      if (bs === "not_checked") {
        return b("warn", "medium", "Not tested: check that it still works",
          "Nodus could not run tests or behaviour checks for this change, so it cannot confirm the code still does the same thing.");
      }
      if (bs === "inconclusive") {
        return b("warn", "medium", "Could not confirm it still works",
          "The tests could not give an answer (for example, they already failed on the original code).");
      }
      return b("warn", "medium", "Did not pass every safety check");
    default:
      return v.verified ? b("neutral", "low", "No check failed (saved before behaviour checks)")
        : b("warn", "medium", "Did not pass every safety check");
  }
}

function behaviourBadge(v) {
  const t = v.tests;
  const bs = v.behaviour_status || (!t ? "not_checked" : t.verdict === "pass" ? "tests_pass" : t.verdict);
  const generated = !!(t && t.kind === "characterization");
  if (bs === "tests_pass") return h("span", { class: "badge good" }, icon("check"), "Tests still pass");
  if (bs === "characterized_pass" || (bs === "pass" && generated)) {
    return h("span", { class: "badge good", tip: "No tests covered this code, so Nodus recorded what the original does on generated inputs and checked that the new version does the same." },
      icon("check"), "Behaves like the original on generated checks");
  }
  if (bs === "regression") {
    return h("span", { class: "badge bad" }, icon("xCircle"), generated ? "Behaves differently from the original" : "Breaks tests that passed before");
  }
  if (bs === "not_checked") {
    return h("span", { class: "badge neutral", tip: "The project has no tests Nodus could run, and generated checks only work when the fix is limited to one function or class." },
      icon("low"), "No tests were run");
  }
  return h("span", { class: "badge neutral", tip: (t && t.output_tail) ? t.output_tail.slice(-400) : "" }, icon("low"), "Tests were inconclusive");
}

function delta(before, after, dir) {
  if (before === null || before === undefined || after === null || after === undefined) return h("span", { class: "delta same", text: "–" });
  const d = Math.round((after - before) * 10) / 10;
  if (d === 0) return h("span", { class: "delta same", text: "no change" });
  const good = dir === 0 ? null : (d > 0) === (dir > 0);
  const txt = `${d > 0 ? "+" : "−"}${fmt.n(Math.abs(d))}`;
  return h("span", { class: `delta ${good === null ? "same" : good ? "better" : "worse"}` }, txt,
    good === null ? "" : good ? " · better" : " · worse");
}

function verdict(c) {
  const { cmp } = c;
  const fixed = cmp.resolved.length, added = cmp.introduced.length;
  const b = cmp.before.score, a = cmp.after.score;
  const iface = cmp.interface.removed.length + cmp.interface.changed.length;
  let text = fixed || added
    ? `This change fixes ${fmt.plural(fixed, "problem")}${added ? ` and adds ${fmt.plural(added, "new problem")}` : ""}.`
    : "This change does not fix or add any of the problems Nodus checks for.";
  if (b !== null && a !== null) text += ` The file's health goes from ${b} to ${a}.`;
  const pb = cmp.before.project_score, pa = cmp.after.project_score;
  // the project score weights files by size, so a longer file with the same problems moves it slightly:
  // only worth mentioning when problems were actually fixed or added
  if ((fixed || added) && pb !== null && pb !== undefined && pa !== null && pa !== undefined && pb !== pa) {
    text += ` The whole project goes from ${pb} to ${pa}.`;
  }
  if (iface) text += " It also changes how other code has to use this file, so check the places that call it.";

  const badges = [];
  if (c.origin === "ai" && c.verification) {
    const v = c.verification;
    badges.push(verdictBadge(v));
    badges.push(v.interface_preserved ? h("span", { class: "badge good" }, icon("check"), "Other code can use it the same way")
      : h("span", { class: "badge bad" }, icon("xCircle"), "Changes how other code must use it"));
    if (v.external_breaks && v.external_breaks.length) {
      badges.push(h("span", { class: "badge bad", tip: v.external_breaks.slice(0, 5).join("\n") }, icon("xCircle"),
        `Breaks ${v.external_breaks.length} use${v.external_breaks.length === 1 ? "" : "s"} in other files`));
    }
    badges.push(behaviourBadge(v));
    const sm = v.smells || {};
    if (sm.before) badges.push(h("span", { class: `badge ${sm.resolved && sm.resolved.length === sm.before ? "good" : "neutral"}` }, icon("target"),
      `Fixed ${sm.resolved ? sm.resolved.length : 0} of ${sm.before} targeted problem${sm.before === 1 ? "" : "s"}`));
  } else if (iface) {
    badges.push(h("span", { class: "badge bad" }, icon("xCircle"), "Changes how other code must use it"));
  }
  return h("section", { class: "card verdict" },
    h("div", { class: "score-change", "aria-label": `Health from ${b} to ${a}` },
      gradeBadge(b, cmp.before.grade, "big"), icon("arrowRight"), gradeBadge(a, cmp.after.grade, "big")),
    h("div", { class: "big" }, h("div", { text }), badges.length ? h("div", { class: "badges mt-s" }, badges) : null));
}

function metricsTable(cmp) {
  return h("section", { class: "card" },
    h("div", { class: "card-head" }, h("h2", null, icon("gauge"), "Analytics of both versions")),
    h("div", { class: "card-body", style: { overflowX: "auto" } }, h("table", { class: "tbl" },
      h("thead", null, h("tr", null, h("th", { text: "" }), h("th", { class: "num", text: "Old version" }), h("th", { class: "num", text: "New version" }), h("th", { text: "Change" }))),
      h("tbody", null, METRICS.map(([label, get, dir, tip]) => {
        const b = get(cmp.before), a = get(cmp.after);
        return h("tr", null, h("td", tip ? { tip } : null, label, tip ? h("span", { class: "light" }, " ⓘ") : null),
          h("td", { class: "num", text: b ?? "–" }), h("td", { class: "num" }, h("b", { text: a ?? "–" })), h("td", null, delta(b, a, dir)));
      })))));
}

function issueList(title, ic, items, empty, cls) {
  return h("section", { class: "card" },
    h("div", { class: "card-head" }, h("h2", null, icon(ic), title), h("span", { class: `tag ${cls}`, text: fmt.n(items.length) })),
    h("div", { class: "card-body" }, items.length ? h("div", { class: "ilist" }, items.map((i) => h("div", { class: "it" },
      icon(SEVERITY[i.severity].icon), h("div", null, h("div", { text: i.title }),
        h("div", { class: "row wrap mt-s", style: { gap: "6px" } }, sevTag(i.severity), catTag(i.category), h("span", { class: "small muted", text: `line ${i.line}` }))))))
      : h("p", { class: "muted", text: empty })));
}

function diffView(c) {
  let onlyChanges = c.cmp.rows.length > 120;
  const expanded = new Set();
  const left = highlightPython(c.before), right = highlightPython(c.after);
  const box = h("div", { class: "diff" });
  const draw = () => {
    const rows = c.cmp.rows;
    const out = [`<div class="diff-head"><div>Old version</div><div>New version</div></div>`];
    const row = (r) => `<div class="dr ${r.t}"><span class="n">${r.l ?? ""}</span><span class="c l">${r.l ? left[r.l - 1] || "" : ""}</span>` +
      `<span class="n">${r.r ?? ""}</span><span class="c r">${r.r ? right[r.r - 1] || "" : ""}</span></div>`;
    for (let k = 0; k < rows.length;) {
      if (rows[k].t !== "same" || !onlyChanges) { out.push(row(rows[k])); k++; continue; }
      let j = k;
      while (j < rows.length && rows[j].t === "same") j++;
      const run = j - k, ctx = 3;
      if (run > 2 * ctx + 2 && !expanded.has(k)) {
        const headCtx = k === 0 ? 0 : ctx, tailCtx = j === rows.length ? 0 : ctx;
        for (let x = k; x < k + headCtx; x++) out.push(row(rows[x]));
        out.push(`<div class="dr fold" data-fold="${k}" role="button" tabindex="0">Show ${run - headCtx - tailCtx} unchanged lines</div>`);
        for (let x = j - tailCtx; x < j; x++) out.push(row(rows[x]));
      } else for (let x = k; x < j; x++) out.push(row(rows[x]));
      k = j;
    }
    box.innerHTML = out.join("");
  };
  box.addEventListener("click", (e) => {
    const f = e.target.closest("[data-fold]");
    if (f) { expanded.add(Number(f.dataset.fold)); draw(); }
  });
  const toggle = h("label", { class: "row small" }, h("input", { type: "checkbox", checked: onlyChanges || null,
    on: { change: (e) => { onlyChanges = e.target.checked; draw(); } } }), "Only show changed parts");
  const changed = c.cmp.rows.filter((r) => r.t !== "same").length;
  draw();
  return h("section", { class: "card" },
    h("div", { class: "card-head" }, h("h2", null, icon("columns"), "Side-by-side"),
      h("div", { class: "row" }, h("span", { class: "small muted", text: `${fmt.plural(changed, "line")} differ` }), toggle)),
    h("div", { class: "card-body", style: { padding: "12px 0 0" } }, h("div", { class: "diff-wrap" }, box)));
}

function actions(c, rerender) {
  const p = state.project;
  const inProject = p && p.files.some((f) => f.path === c.path);
  const name = c.path.split("/").pop();
  const btns = [];
  const unchanged = c.after.trim() === c.before.trim();
  if (inProject && c.origin !== "changes" && !unchanged) {
    btns.push(c.applied
      ? h("span", { class: "badge good" }, icon("checkCircle"), "Saved to the project")
      : h("button", { class: "btn primary", type: "button", on: { click: async () => {
        const v = c.origin === "ai" ? c.verification : null;
        if (v && v.status && !["improved", "verified"].includes(v.status)
          && !(await confirmDialog("Use a version that did not pass every check?",
            v.behaviour_status === "regression"
              ? "Nodus found that the new version behaves differently from the original. Use it only if you have checked that the change is what you want."
              : "Nodus could not confirm that the new version still does the same thing. Check it (or run your tests) after saving; you can restore the original at any time.",
            "Use it anyway"))) return;
        try {
          setProject(await api.writeFile(p.id, c.path, c.after));
          c.applied = true;
          toast("Saved. The project now uses the new version and has been checked again.", "good");
          rerender();
        } catch (e) { toast(e.message, "bad", 7000); }
      } } }, icon("check"), "Use the new version"));
  }
  if (inProject && (c.applied || c.origin === "changes")) {
    btns.push(h("button", { class: "btn", type: "button", on: { click: async () => {
      if (!(await confirmDialog("Restore the original file?", `${c.path} will go back to the version you first uploaded. Any changes to it are discarded.`, "Restore"))) return;
      try { setProject(await api.restore(p.id, c.path)); toast("The original file is back.", "good"); state.compare = null; rerender(); }
      catch (e) { toast(e.message, "bad"); }
    } } }, icon("undo"), "Restore original"));
  }
  if (!unchanged) btns.push(h("button", { class: "btn", type: "button", on: { click: () => downloadBlob(new Blob([c.after], { type: "text/x-python" }), name) } }, icon("download"), "Download new version"));
  btns.push(h("button", { class: "btn", type: "button", on: { click: async () => {
    try { await navigator.clipboard.writeText(c.after); toast("New code copied.", "good"); } catch (e) { toast("Copying is not allowed in this browser.", "bad"); }
  } } }, icon("copy"), "Copy"));
  btns.push(h("button", { class: "btn ghost", type: "button", on: { click: () => { state.compare = null; rerender(); } } }, icon("x"), "Close"));
  return h("div", { class: "row wrap" }, btns);
}

function chooser(root, rerender) {
  const p = state.project;
  const files = p.files.filter((f) => !f.parse_error);
  const sel = h("select", { class: "select", "aria-label": "File to compare" },
    files.map((f) => h("option", { value: f.path, text: f.path, selected: f.path === state.codeFile || null })));
  const paste = h("textarea", { class: "textarea", placeholder: "Paste the new version of the file here…", "aria-label": "New version" });
  const upload = h("input", { type: "file", accept: ".py", class: "input" });
  const go = async () => {
    let after = paste.value;
    if (upload.files[0]) after = await upload.files[0].text();
    if (!after.trim()) { toast("Paste or upload the new version first.", "info"); return; }
    try {
      const cur = await api.file(p.id, sel.value);
      const cmp = await api.compare(cur.source, after, sel.value, p.id);
      state.compare = { path: sel.value, before: cur.source, after, cmp, origin: "upload" };
      rerender();
    } catch (e) { toast(e.message, "bad", 7000); }
  };
  const changed = p.changed || [];
  root.append(h("div", { class: "page stack" },
    h("div", { class: "page-head", style: { marginBottom: 0 } }, h("div", null, h("h1", { text: "Compare versions" }),
      h("p", { text: "See an old and a new version of a file side by side, with the health and problems of each. Fixes suggested by the AI open here automatically." }))),
    h("div", { class: "grid g-2" },
      h("section", { class: "card" }, h("div", { class: "card-head" }, h("h2", null, icon("upload"), "Compare with a new version")),
        h("div", { class: "card-body stack", style: { gap: "12px" } },
          h("label", { class: "stack", style: { gap: "6px" } }, h("span", { class: "small muted", text: "File in the project (old version)" }), sel),
          h("label", { class: "stack", style: { gap: "6px" } }, h("span", { class: "small muted", text: "New version: upload a .py file…" }), upload),
          h("span", { class: "small muted", text: "…or paste it:" }), paste,
          h("div", null, h("button", { class: "btn primary", type: "button", on: { click: go } }, icon("columns"), "Compare")))),
      h("div", { class: "stack" },
        h("section", { class: "card" }, h("div", { class: "card-head" }, h("h2", null, icon("undo"), "Files you changed")),
          h("div", { class: "card-body" }, changed.length ? h("div", { class: "ilist" }, changed.map((f) => h("div", { class: "it row space-between" },
            h("span", { class: "mono small", text: f }),
            h("button", { class: "btn sm", type: "button", on: { click: async () => {
              try {
                const [o, cur] = await Promise.all([api.original(p.id, f), api.file(p.id, f)]);
                state.compare = { path: f, before: o.source, after: cur.source, cmp: await api.compare(o.source, cur.source, f, p.id), origin: "changes" };
                rerender();
              } catch (e) { toast(e.message, "bad"); }
            } } }, "Compare with original"))))
            : h("p", { class: "muted", text: "You have not changed any files yet." }))),
        h("section", { class: "card card-pad" }, h("div", { class: "notice info" }, icon("wand"),
          h("div", null, "Want the AI to suggest a fix? Open a problem in the ", h("a", { class: "link", href: "#/code", text: "Code" }),
            " tab and choose ", h("b", { text: "Fix with AI" }), ".")))))));
}

export async function render(root) {
  const rerender = () => { root.replaceChildren(); render(root); };
  const c = state.compare;
  if (!c) { chooser(root, rerender); return; }
  const [ic, label] = ORIGIN[c.origin] || ["columns", "Comparison"];
  const unchanged = c.after.trim() === c.before.trim();
  const warnings = (c.warnings || []).filter((w) => !w.startsWith("Verification:") && !w.includes("returned the code unchanged"));
  const checks = c.verification && c.verification.problems && c.verification.problems.length ? c.verification.problems : [];
  root.append(h("div", { class: "page stack" },
    h("div", { class: "page-head", style: { marginBottom: 0 } },
      h("div", null, h("h1", { text: "Compare versions" }),
        h("p", null, h("span", { class: "tag ai" }, icon(ic), label), " ", h("button", { class: "link mono", type: "button", text: c.path, on: { click: () => goCode(c.path) } }),
          c.issue ? [" · fixing: ", h("b", { text: c.issue.title })] : null,
          c.scope && c.scope.mode === "entity" ? h("span", { class: "small muted", text: ` · the AI rewrote only '${c.scope.name}' (lines ${c.scope.start_line}–${c.scope.end_line})` }) : null)),
      actions(c, rerender)),
    c.cmp.after.parse_error ? h("div", { class: "notice bad" }, icon("xCircle"), `The new version is not valid Python: ${c.cmp.after.parse_error}`) : null,
    unchanged ? h("div", { class: "notice warn" }, icon("medium"), h("div", null,
      h("b", { text: c.origin === "ai" ? "The AI did not change anything. " : "The two versions are the same. " }),
      c.origin === "ai" ? "It may have judged the code fine as it is, or this kind of problem is hard to fix automatically. You can try another problem, or fix this one by hand using the advice in the Code tab." : "")) : null,
    verdict(c),
    checks.length ? h("div", { class: "notice warn" }, icon("medium"), h("div", null, h("b", { text: "Safety check notes: " }), checks.join(" · "))) : null,
    warnings.length ? h("div", { class: "notice info" }, icon("low"), h("div", null, warnings.join(" · "))) : null,
    c.cmp.interface.removed.length || c.cmp.interface.changed.length ? h("div", { class: "notice bad" }, icon("high"), h("div", null,
      h("b", { text: "Other code may break: " }),
      c.cmp.interface.removed.length ? `removed ${c.cmp.interface.removed.join(", ")}. ` : "",
      c.cmp.interface.changed.length ? `changed how to call ${c.cmp.interface.changed.join(", ")}.` : "")) : null,
    c.explanation ? h("details", { class: "card card-pad" }, h("summary", { style: { cursor: "pointer", fontWeight: 700 } }, "What the AI changed and why"),
      h("p", { class: "muted mt-s", style: { whiteSpace: "pre-wrap" }, text: c.explanation.slice(0, 4000) })) : null,
    metricsTable(c.cmp),
    h("div", { class: "grid g-2" },
      issueList("Problems fixed", "checkCircle", c.cmp.resolved, "None of the problems in the old version were removed.", "good"),
      issueList("New problems", "medium", c.cmp.introduced, "The new version does not add any problems.", c.cmp.introduced.length ? "sev-medium" : "good")),
    diffView(c)));
}
