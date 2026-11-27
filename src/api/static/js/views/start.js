// Start: bring code in (file / zip / GitHub / demo) and reopen earlier projects.

import { api } from "../api.js";
import { setProject, state } from "../state.js";
import { busy, confirmDialog, fmt, gradeBadge, h, icon, modal, toast } from "../ui.js";

const SOURCE = { zip: ["archive", "Zip upload"], file: ["file", "Single file"], github: ["github", "GitHub"], sample: ["sparkles", "Demo"] };

async function ingest(kind, arg) {
  const steps = kind === "github"
    ? ["Downloading the repository", "Reading the Python files", "Checking the code"]
    : kind === "sample" ? ["Loading the demo project", "Checking the code"]
      : ["Uploading", "Reading the Python files", "Checking the code"];
  const b = busy(kind === "github" ? "Connecting the repository" : "Analysing your code", steps,
    kind === "github" ? "Large repositories can take a minute." : "This only takes a few seconds.");
  const advance = setInterval(() => b.setStep(Math.min(steps.length - 1, (b._k = (b._k || 0) + 1))), 1600);
  try {
    const p = kind === "github" ? await api.github(arg) : kind === "sample" ? await api.sample() : await api.upload(arg);
    clearInterval(advance);
    b.close();
    setProject(p);
    const skipped = Object.entries(p.skipped || {}).filter(([, n]) => n);
    toast(`Analysed ${fmt.plural(p.summary.files, "file")}` + (skipped.length ? ` (skipped ${skipped.map(([k, n]) => `${n} ${k}`).join(", ")})` : ""), "good", 6000);
    location.hash = "#/overview";
  } catch (e) {
    clearInterval(advance);
    b.close();
    modal({ title: "That did not work", body: h("p", { class: "muted", text: e.message }), actions: [{ label: "OK", primary: true }] });
  }
}

function uploadCard() {
  const input = h("input", { type: "file", accept: ".py,.zip", hidden: true,
    on: { change: () => { if (input.files[0]) ingest("upload", input.files[0]); input.value = ""; } } });
  const zone = h("div", { class: "dropzone", tabindex: "0", role: "button", "aria-label": "Choose a file to upload",
    on: {
      click: () => input.click(),
      keydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } },
      dragover: (e) => { e.preventDefault(); zone.classList.add("over"); },
      dragleave: () => zone.classList.remove("over"),
      drop: (e) => {
        e.preventDefault(); zone.classList.remove("over");
        const f = e.dataTransfer.files[0];
        if (f) ingest("upload", f);
      },
    } }, icon("upload"), h("b", { text: "Drop a file here or click to choose" }), h("span", { class: "small", text: ".py file or .zip of a project · up to 50 MB" }));
  return h("div", { class: "card ingest-card" },
    h("div", { class: "ic" }, icon("upload")), h("h2", { text: "Upload code" }),
    h("p", { text: "A single Python file, or a whole project as a .zip. Only .py files are read; nothing is run." }), zone, input);
}

function githubCard() {
  const url = h("input", { class: "input", type: "url", placeholder: "https://github.com/owner/project", "aria-label": "GitHub repository link" });
  const go = () => {
    const v = url.value.trim();
    if (!v) { url.focus(); return; }
    ingest("github", v);
  };
  url.addEventListener("keydown", (e) => { if (e.key === "Enter") go(); });
  return h("div", { class: "card ingest-card" },
    h("div", { class: "ic" }, icon("github")), h("h2", { text: "Connect a GitHub repository" }),
    h("p", { text: "Paste the link to a public repository. You can also link a branch: …/tree/branch-name." }),
    url, h("button", { class: "btn primary", type: "button", on: { click: go } }, icon("github"), "Analyse repository"),
    h("p", { class: "small light", text: "Private repositories are not supported yet." }));
}

function demoCard() {
  return h("div", { class: "card ingest-card" },
    h("div", { class: "ic" }, icon("sparkles")), h("h2", { text: "Try the demo" }),
    h("p", { text: "Explore the dashboard with a small sample project that has a few typical problems." }),
    h("div", { style: { flex: "1" } }),
    h("button", { class: "btn", type: "button", on: { click: () => ingest("sample") } }, icon("sparkles"), "Open the demo project"));
}

function projectCard(p, refresh) {
  const [ic, label] = SOURCE[p.source] || ["folder", p.source];
  const open = async () => {
    try { setProject(await api.project(p.id)); location.hash = "#/overview"; }
    catch (e) { toast(e.message, "bad"); }
  };
  const del = async (e) => {
    e.stopPropagation();
    if (!(await confirmDialog("Delete this project?", `"${p.name}" and any changes you made to it will be removed from Nodus. Your original files are not affected.`, "Delete", true))) return;
    try {
      await api.remove(p.id);
      if (state.project && state.project.id === p.id) setProject(null);
      refresh();
    } catch (err) { toast(err.message, "bad"); }
  };
  return h("div", { class: "card project-card", tabindex: "0", role: "button", on: { click: open, keydown: (e) => { if (e.key === "Enter") open(); } } },
    gradeBadge(p.score, p.grade, "big"),
    h("div", { class: "meta" },
      h("div", { class: "name", text: p.name }),
      h("div", { class: "row small muted mt-s", style: { gap: "6px" } }, icon(ic, "icon-sm"), label, " · ", fmt.plural(p.files, "file"),
        p.issues !== null && p.issues !== undefined ? [" · ", fmt.plural(p.issues, "problem")] : null),
      h("div", { class: "small light", text: `Added ${p.created || ""}` + (p.changed && p.changed.length ? ` · ${fmt.plural(p.changed.length, "file")} changed` : "") })),
    h("button", { class: "icon-btn", type: "button", "aria-label": `Delete ${p.name}`, title: "Delete", on: { click: del } }, icon("trash")));
}

export async function render(root) {
  const list = h("div", { class: "grid g-3" });
  const recentWrap = h("section", { class: "mt", style: { marginTop: "34px" } },
    h("div", { class: "row space-between" }, h("h2", { text: "Your projects" })), h("div", { class: "mt" }, list));
  root.append(h("div", { class: "page" },
    h("div", { class: "hero" },
      h("h1", { text: "Check the health of your Python code" }),
      h("p", { text: "Nodus reads your code and shows, in plain language, what is hard to follow, what is repeated, what is never used and where the design is fragile. It can also suggest a fix and show you exactly what would change." })),
    h("div", { class: "grid g-3" }, uploadCard(), githubCard(), demoCard()),
    recentWrap));

  const refresh = async () => {
    try {
      const { projects } = await api.projects();
      list.replaceChildren(...(projects.length ? projects.map((p) => projectCard(p, refresh))
        : [h("div", { class: "card empty", style: { gridColumn: "1 / -1" } }, icon("folder"),
          h("div", { text: "Projects you analyse will appear here." }))]));
    } catch (e) {
      list.replaceChildren(h("div", { class: "notice bad", style: { gridColumn: "1 / -1" } }, icon("xCircle"), e.message));
    }
  };
  refresh();
}
