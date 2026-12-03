// "Fix with AI": ask the local model for an improved version, then open it in Compare.

import { api } from "./api.js";
import { aiAvailable, state } from "./state.js";
import { busy, h, modal } from "./ui.js";

// which model server the API is configured for (GET /health -> "llm")
export function llmInfo() {
  const o = (state.health && state.health.llm) || {};
  const vllm = o.backend === "openai";
  return { vllm, model: o.target_model || "the configured model", server: vllm ? "the vLLM model server" : "Ollama" };
}

const esc = (s) => String(s).replace(/[&<>"']/g, (ch) => `&#${ch.charCodeAt(0)};`);

export function explainAiOffline() {
  const { vllm, model, server } = llmInfo();
  const how = vllm
    ? "To turn it on, start the model server (see README_RUN.md: the RunPod pod and its SSH tunnel) and wait until it has loaded the model."
    : `To turn it on, start Ollama on the server (<span class='kbd'>ollama serve</span>) and make sure the model is installed (<span class='kbd'>ollama pull ${esc(model)}</span>).`;
  const p = h("p", { class: "small", html: `${how} Everything else in the dashboard keeps working without it.` });
  modal({
    title: "AI fixes are not available right now",
    body: h("div", { class: "stack" },
      h("p", { class: "muted", text: `Nodus suggests fixes with an AI model (${model}, through ${server}). It is not reachable at the moment.` }),
      p),
    actions: [{ label: "OK", primary: true }],
  });
}

export async function fixWithAI(path, issue = null) {
  if (!aiAvailable()) { explainAiOffline(); return; }
  const pid = state.project.id;
  const b = busy(issue ? "Fixing this problem with AI" : "Improving this file with AI",
    ["Reading the code", "Asking the AI model for a better version and checking it", "Comparing the old and new versions"],
    "This usually takes between 20 seconds and three minutes (longer when the project's tests are run).");
  try {
    const f = await api.file(pid, path);
    b.setStep(1);
    const res = await api.refactor({
      // project_id: the server also checks that callers in the project's other files keep working;
      // behaviour "auto": the project's own tests (Docker sandbox), else generated checks for one function / class
      source_code: f.source, file_path: path, project_id: pid, scope: "auto", behaviour: "auto",
      apply_to_file: false, repair_attempts: 1,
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
    const why = e.status === 503 ? `The AI model did not answer. It may still be starting, or ${llmInfo().server} is not running.`
      : e.status === 413 ? "This file is too large for the AI model. Try fixing a single problem inside a smaller function."
      : e.status === 422 ? `The AI model's answer could not be used: ${e.message}`
      : e.message;
    modal({ title: "The AI could not produce a fix", body: h("p", { class: "muted", text: why }),
      actions: [{ label: "OK", primary: true }] });
  }
}
