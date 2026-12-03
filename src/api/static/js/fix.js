// "Fix with AI": ask the local model for an improved version, then open it in Compare.

import { api } from "./api.js";
import { aiAvailable, state } from "./state.js";
import { busy, h, modal } from "./ui.js";

export function explainAiOffline() {
  modal({
    title: "AI fixes are not available right now",
    body: h("div", { class: "stack" },
      h("p", { class: "muted", text: "Nodus suggests fixes with a local AI model (Qwen2.5-Coder through Ollama). It is not reachable at the moment." }),
      h("p", { class: "small", html: "To turn it on, start Ollama on the server (<span class='kbd'>ollama serve</span>) and make sure the model is installed (<span class='kbd'>ollama pull qwen2.5-coder:7b-instruct-q4_K_M</span>). Everything else in the dashboard keeps working without it." })),
    actions: [{ label: "OK", primary: true }],
  });
}

export async function fixWithAI(path, issue = null) {
  if (!aiAvailable()) { explainAiOffline(); return; }
  const pid = state.project.id;
  const b = busy(issue ? "Fixing this problem with AI" : "Improving this file with AI",
    ["Reading the code", "Asking the AI model for a better version and checking it", "Comparing the old and new versions"],
    "This usually takes between 20 seconds and two minutes.");
  try {
    const f = await api.file(pid, path);
    b.setStep(1);
    const res = await api.refactor({
      // project_id: the server also checks that callers in the project's other files keep working
      source_code: f.source, file_path: path, project_id: pid, scope: "auto", apply_to_file: false, repair_attempts: 1,
      smell_title: issue ? issue.type : "General improvement",
      smell_description: issue ? `${issue.title} (lines ${issue.line}-${issue.end_line}). ${issue.why} Suggested fix: ${issue.how}`
        : "Improve readability and structure of this file without changing what it does.",
    });
    b.setStep(2);
    const cmp = await api.compare(f.source, res.refactored_code, path, pid);
    b.close();
    state.compare = {
      path, before: f.source, after: res.refactored_code, cmp, origin: "ai", issue,
      verification: res.verification, explanation: res.architectural_explanation, warnings: res.warnings || [],
      scope: res.llm_metrics && res.llm_metrics.scope,
    };
    location.hash = "#/compare";
  } catch (e) {
    b.close();
    const why = e.status === 503 ? "The AI model did not answer. It may still be starting, or Ollama is not running."
      : e.status === 413 ? "This file is too large for the local AI model. Try fixing a single problem inside a smaller function."
      : e.status === 422 ? `The AI model's answer could not be used: ${e.message}`
      : e.message;
    modal({ title: "The AI could not produce a fix", body: h("p", { class: "muted", text: why }),
      actions: [{ label: "OK", primary: true }] });
  }
}
