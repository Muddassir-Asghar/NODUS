/**
 * NODUS Interactive Refactoring Studio - Client Logic
 * Coordinates Cytoscape.js graph rendering, FastAPI telemetry, preset loading,
 * and end-to-end multi-agent refactoring calls.
 */

// Preset Code Snippets Catalog
const PRESETS = {
  "long-params": {
    filename: "data_processor.py",
    code: `def process_data(data, flag1, flag2, flag3, mode, opt1, opt2, opt3, thresh, max_iter, debug):
    results = []
    for item in data:
        if flag1:
            if flag2:
                if flag3:
                    if mode == 1:
                        results.append(item * 2)
                    elif mode == 2:
                        results.append(item + 10)
    return results`
  },
  "god-class": {
    filename: "user_manager.py",
    code: `class UserManager:
    def __init__(self, db_conn, email_service, sms_gateway, logger, auth_cache):
        self.db = db_conn
        self.email = email_service
        self.sms = sms_gateway
        self.logger = logger
        self.cache = auth_cache

    def create_user(self, username, email, phone, role):
        self.logger.info("Creating user: " + username)
        user_id = self.db.insert("users", {"name": username, "email": email, "phone": phone})
        self.cache.set("user:" + str(user_id), {"role": role})
        self.email.send(email, "Welcome to the Platform")
        self.sms.send(phone, "Your account is ready.")
        return user_id

    def delete_user(self, user_id):
        self.logger.warning("Deleting user: " + str(user_id))
        self.cache.delete("user:" + str(user_id))
        self.db.delete("users", user_id)
        return True`
  },
  "complex-comprehension": {
    filename: "matrix_aggregator.py",
    code: `def aggregate_matrices(tensor_batch, mask_threshold):
    # Multiply Nested Container Comprehension Anti-Pattern
    return [
        [
            [val * 2 for val in row if val > mask_threshold]
            for row in matrix
            if any(cell > mask_threshold for cell in row)
        ]
        for matrix in tensor_batch
    ]`
  },
  "clean-sample": {
    filename: "geometry_calculator.py",
    code: `class Point:
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y

    def distance_to(self, other: "Point") -> float:
        dx = self.x - other.x
        dy = self.y - other.y
        return (dx ** 2 + dy ** 2) ** 0.5`
  }
};

let cy = null;

// DOM Initialization
document.addEventListener("DOMContentLoaded", () => {
  initLineNumbers();
  initCytoscape();
  initEventListeners();
  loadPreset("long-params");
  checkApiHealth();
});

// Setup Code Editor Line Numbers
function initLineNumbers() {
  const editor = document.getElementById("source-code-editor");
  const lineNumbers = document.getElementById("editor-line-numbers");

  function update() {
    const lines = editor.value.split("\n").length;
    lineNumbers.innerHTML = Array.from({ length: lines }, (_, i) => i + 1).join("<br>");
  }

  editor.addEventListener("input", update);
  editor.addEventListener("scroll", () => {
    lineNumbers.scrollTop = editor.scrollTop;
  });
  update();
}

// Setup Cytoscape Graph Canvas
function initCytoscape() {
  cy = cytoscape({
    container: document.getElementById("cy-graph"),
    elements: [],
    style: [
      {
        selector: "node",
        style: {
          "label": "data(label)",
          "color": "#e2e8f0",
          "font-size": "9px",
          "font-family": "JetBrains Mono, monospace",
          "text-valign": "center",
          "text-halign": "center",
          "background-color": "#1e293b",
          "border-color": "#38bdf8",
          "border-width": 1.5,
          "width": 24,
          "height": 24,
          "transition-property": "background-color, border-color, width, height, shadow-blur",
          "transition-duration": "0.2s"
        }
      },
      {
        selector: "node[?is_smelly]",
        style: {
          "background-color": "#f43f5e",
          "border-color": "#fda4af",
          "border-width": 3,
          "width": 34,
          "height": 34,
          "shadow-blur": 15,
          "shadow-color": "#f43f5e",
          "shadow-opacity": 0.8,
          "font-weight": "bold",
          "color": "#ffffff"
        }
      },
      {
        selector: "node[type = 'METHOD']",
        style: {
          "shape": "round-rectangle",
          "width": 38,
          "height": 22
        }
      },
      {
        selector: "edge",
        style: {
          "width": 1.2,
          "line-color": "#475569",
          "target-arrow-color": "#475569",
          "target-arrow-shape": "triangle",
          "curve-style": "bezier",
          "arrow-scale": 0.7
        }
      },
      {
        selector: "edge[relation = 'CFG']",
        style: {
          "line-color": "#a855f7",
          "target-arrow-color": "#a855f7",
          "line-style": "dashed"
        }
      }
    ],
    layout: { name: "cose", animate: false }
  });

  // Node Hover Tooltip Events
  const inspector = document.getElementById("node-inspector");

  cy.on("mouseover", "node", (evt) => {
    const node = evt.target;
    const d = node.data();
    
    document.getElementById("ins-type").innerText = d.type || (d.is_smelly ? "SMELLY NODE" : "AST_NODE");
    document.getElementById("ins-id").innerText = d.name ? `Node #${d.id} (${d.name})` : `Node #${d.id}`;
    document.getElementById("ins-line").innerText = d.line !== undefined ? d.line : "--";
    document.getElementById("ins-code").innerText = d.code ? (d.code.length > 32 ? d.code.slice(0, 32) + "..." : d.code) : "--";
    
    const probSpan = document.getElementById("ins-prob");
    if (d.smell_prob !== undefined && d.smell_prob !== null) {
      probSpan.innerText = `${(d.smell_prob * 100).toFixed(1)}%`;
      probSpan.style.color = d.smell_prob >= 0.5 ? "#f43f5e" : "#10b981";
    } else {
      probSpan.innerText = "Clean (<0.1%)";
      probSpan.style.color = "#10b981";
    }

    inspector.style.display = "block";
  });

  cy.on("mouseout", "node", () => {
    inspector.style.display = "none";
  });
}

// Preset Loader
function loadPreset(key) {
  const preset = PRESETS[key];
  if (!preset) return;

  document.getElementById("input-filename").value = preset.filename;
  const editor = document.getElementById("source-code-editor");
  editor.value = preset.code;

  // Trigger input for line numbers
  editor.dispatchEvent(new Event("input"));

  document.querySelectorAll(".preset-btn").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.preset === key);
  });
}

// Event Listeners
function initEventListeners() {
  // Preset buttons
  document.querySelectorAll(".preset-btn").forEach(btn => {
    btn.addEventListener("click", () => loadPreset(btn.dataset.preset));
  });

  // Slider updates
  const threshSlider = document.getElementById("slider-threshold");
  threshSlider.addEventListener("input", (e) => {
    document.getElementById("val-threshold").innerText = parseFloat(e.target.value).toFixed(2);
  });

  const khopSlider = document.getElementById("slider-khop");
  khopSlider.addEventListener("input", (e) => {
    document.getElementById("val-khop").innerText = e.target.value;
  });

  // Tab views
  const tabGraph = document.getElementById("tab-btn-graph");
  const tabYaml = document.getElementById("tab-btn-yaml");
  const viewGraph = document.getElementById("graph-view-container");
  const viewYaml = document.getElementById("yaml-view-container");

  tabGraph.addEventListener("click", () => {
    tabGraph.classList.add("active");
    tabYaml.classList.remove("active");
    viewGraph.style.display = "block";
    viewYaml.style.display = "none";
    if (cy) cy.resize();
  });

  tabYaml.addEventListener("click", () => {
    tabYaml.classList.add("active");
    tabGraph.classList.remove("active");
    viewYaml.style.display = "block";
    viewGraph.style.display = "none";
  });

  // Graph Tool Buttons
  document.getElementById("btn-fit-graph").addEventListener("click", () => cy && cy.fit(undefined, 30));
  document.getElementById("btn-zoom-in").addEventListener("click", () => cy && cy.zoom(cy.zoom() * 1.25));
  document.getElementById("btn-zoom-out").addEventListener("click", () => cy && cy.zoom(cy.zoom() * 0.8));
  document.getElementById("btn-reset-layout").addEventListener("click", () => {
    if (cy) cy.layout({ name: "cose", animate: true, animationDuration: 400 }).run();
  });

  // Evaluation Modal
  const modal = document.getElementById("modal-eval");
  document.getElementById("btn-eval-modal").addEventListener("click", () => {
    modal.style.display = "flex";
  });
  document.getElementById("btn-close-modal").addEventListener("click", () => {
    modal.style.display = "none";
  });
  modal.addEventListener("click", (e) => {
    if (e.target === modal) modal.style.display = "none";
  });

  // Copy patch button
  document.getElementById("btn-copy-patch").addEventListener("click", () => {
    const patchText = document.getElementById("code-refactored-patch").innerText;
    navigator.clipboard.writeText(patchText).then(() => {
      const btn = document.getElementById("btn-copy-patch");
      btn.innerHTML = `<i class="fa-solid fa-check"></i> Copied!`;
      setTimeout(() => {
        btn.innerHTML = `<i class="fa-regular fa-copy"></i> Copy`;
      }, 2000);
    });
  });

  // Primary Run Button
  document.getElementById("btn-run-pipeline").addEventListener("click", executePipeline);
}

// API Health Telemetry Check
async function checkApiHealth() {
  try {
    const res = await fetch("/health");
    if (res.ok) {
      const data = await res.json();
      document.getElementById("val-api").innerText = "ONLINE";
      document.getElementById("val-api").style.color = "#10b981";
      if (data.classification_threshold) {
        document.getElementById("slider-threshold").value = data.classification_threshold.toFixed(2);
        document.getElementById("val-threshold").innerText = data.classification_threshold.toFixed(2);
      }
    }
  } catch (err) {
    document.getElementById("val-api").innerText = "OFFLINE";
    document.getElementById("val-api").style.color = "#f43f5e";
  }
}

// Pipeline Execution
async function executePipeline() {
  const btn = document.getElementById("btn-run-pipeline");
  const origBtnText = btn.innerHTML;
  btn.disabled = true;
  btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Processing GNN & LLM...`;

  const code = document.getElementById("source-code-editor").value;
  const filename = document.getElementById("input-filename").value || "snippet.py";
  const threshold = parseFloat(document.getElementById("slider-threshold").value);
  const kHop = parseInt(document.getElementById("slider-khop").value);
  const invokeLlm = document.getElementById("toggle-invoke-llm").checked;

  const payload = {
    file_name: filename,
    source_code: code,
    custom_threshold: threshold,
    k_hop: kHop,
    invoke_llm: invokeLlm,
    format: "yaml"
  };

  try {
    const response = await fetch("/analyze-and-refactor", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    if (!response.ok) {
      throw new Error(`HTTP Error: ${response.status} ${response.statusText}`);
    }

    const result = await response.json();
    renderPipelineResults(result);

  } catch (err) {
    alert(`Inference failed: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.innerHTML = origBtnText;
  }
}

// Render Results across all panels
function renderPipelineResults(res) {
  // 1. Telemetry & Compression Strip
  const comp = res.compression_summary || {};
  document.getElementById("stat-orig-nodes").innerText = res.total_nodes || comp.total_nodes_original || "--";
  document.getElementById("stat-retained-nodes").innerText = comp.nodes_retained || "--";
  document.getElementById("stat-compression-ratio").innerText = `${comp.compression_ratio || 0}%`;
  
  const smellyNodes = res.flagged_smelly_nodes || [];
  document.getElementById("stat-smell-count").innerText = smellyNodes.length;

  // Execution time badge
  document.getElementById("badge-llm-time").innerHTML = `<i class="fa-solid fa-check"></i> ${res.execution_time_seconds}s Total`;

  // 2. YAML Context
  document.getElementById("yaml-code-output").innerText = res.compressed_graph_context || "# No compressed context returned.";

  // 3. Identified Anti-Patterns List
  const findingsList = document.getElementById("findings-list");
  if (smellyNodes.length > 0) {
    findingsList.innerHTML = smellyNodes.slice(0, 8).map(s => `
      <li class="finding-item">
        <span class="finding-node">Node ${s.node_id} [${s.label}] (Line ${s.line})</span>
        <span class="finding-prob">${(s.smell_probability * 100).toFixed(1)}%</span>
      </li>
    `).join("");
    if (smellyNodes.length > 8) {
      findingsList.innerHTML += `<li class="empty-finding">+ ${smellyNodes.length - 8} additional flagged nodes in CPG.</li>`;
    }
  } else {
    findingsList.innerHTML = `<li class="empty-finding"><i class="fa-solid fa-check-circle" style="color: #10b981;"></i> Clean code: 0 smells detected above decision threshold.</li>`;
  }

  // 4. Refactored Code Patch & Rationale
  const patchElem = document.getElementById("code-refactored-patch");
  const explanationElem = document.getElementById("explanation-content");

  if (res.refactored_code_patch) {
    const raw = res.refactored_code_patch;
    // Extract code block vs explanation text
    const codeMatch = raw.match(/```(?:python)?([\s\S]*?)```/);
    if (codeMatch) {
      patchElem.innerText = codeMatch[1].trim();
      const afterCode = raw.replace(codeMatch[0], "").trim();
      explanationElem.innerHTML = afterCode ? afterCode.replace(/\n/g, "<br>") : "Architecture successfully simplified.";
    } else {
      patchElem.innerText = raw;
      explanationElem.innerText = "Refactored code generated by Qwen-2.5-Coder.";
    }
  } else {
    patchElem.innerText = "# LLM generation was not requested or returned empty.";
    explanationElem.innerText = "Enable 'Generate LLM Patch' to request automated architectural patches.";
  }

  // 5. Update Cytoscape Graph
  updateCytoscapeGraph(res);
}

// Convert compressed context / parsed edges into Cytoscape elements
function updateCytoscapeGraph(res) {
  if (!cy) return;

  const smellySet = new Set((res.flagged_smelly_nodes || []).map(s => String(s.node_id)));
  const nodeInfoMap = {};

  // 1. Ingest flagged smelly nodes details (contains exact line number & probability)
  (res.flagged_smelly_nodes || []).forEach(s => {
    nodeInfoMap[String(s.node_id)] = {
      line: s.line,
      type: s.label,
      name: s.name || s.label,
      code: s.code || s.name || s.label,
      smell_prob: s.smell_probability
    };
  });

  // 2. Ingest compressed graph nodes metadata (all retained structural nodes)
  (res.compressed_graph_nodes || []).forEach(n => {
    const nid = String(n.id);
    const existing = nodeInfoMap[nid] || {};
    nodeInfoMap[nid] = {
      line: n.line !== undefined ? n.line : (existing.line !== undefined ? existing.line : 1),
      type: n.label || n.type || existing.type || "AST_NODE",
      name: n.name || existing.name || n.label || "",
      code: n.code || existing.code || n.name || "--",
      smell_prob: existing.smell_prob !== undefined ? existing.smell_prob : (n.is_smelly ? 0.85 : 0.0)
    };
  });

  const elements = [];
  const addedNodes = new Set();

  // Parse YAML / dependency edges from compressed_graph_context
  const text = res.compressed_graph_context || "";
  const edgeRegex = /- source: '(\d+)'\s+target: '(\d+)'\s+relation: (\w+)/g;
  let match;

  while ((match = edgeRegex.exec(text)) !== null) {
    const src = match[1];
    const tgt = match[2];
    const rel = match[3];

    [src, tgt].forEach(nodeId => {
      if (!addedNodes.has(nodeId)) {
        const isSmelly = smellySet.has(nodeId) || (nodeInfoMap[nodeId] && nodeInfoMap[nodeId].smell_prob >= 0.5);
        const info = nodeInfoMap[nodeId] || {};
        const nodeDisplay = info.name ? `${info.name}` : nodeId;
        elements.push({
          data: {
            id: nodeId,
            label: isSmelly ? `⚠️ ${nodeDisplay}` : nodeDisplay,
            type: info.type || (isSmelly ? "SMELLY" : "AST_NODE"),
            name: info.name || "",
            code: info.code || "",
            line: info.line !== undefined ? info.line : 1,
            is_smelly: isSmelly,
            smell_prob: info.smell_prob !== undefined ? info.smell_prob : (isSmelly ? 0.85 : 0.0)
          }
        });
        addedNodes.add(nodeId);
      }
    });

    elements.push({
      data: {
        id: `${src}->${tgt}`,
        source: src,
        target: tgt,
        relation: rel
      }
    });
  }

  // If no edges parsed (or small snippet), add smelly/retained nodes standalone
  if (elements.length === 0) {
    const fallbackList = (res.compressed_graph_nodes && res.compressed_graph_nodes.length > 0)
      ? res.compressed_graph_nodes
      : (res.flagged_smelly_nodes || []);

    fallbackList.forEach(s => {
      const nid = String(s.id || s.node_id);
      const isSmelly = smellySet.has(nid) || s.is_smelly;
      const info = nodeInfoMap[nid] || {};
      elements.push({
        data: {
          id: nid,
          label: isSmelly ? `⚠️ ${s.name || s.label}` : (s.name || s.label),
          type: s.label || s.type || "AST_NODE",
          name: s.name || "",
          code: s.code || s.name || "--",
          is_smelly: isSmelly,
          line: s.line !== undefined ? s.line : (info.line || 1),
          smell_prob: s.smell_probability !== undefined ? s.smell_probability : info.smell_prob
        }
      });
    });
  }

  cy.elements().remove();
  cy.add(elements);
  cy.layout({
    name: "cose",
    animate: true,
    animationDuration: 500,
    nodeRepulsion: 4500,
    idealEdgeLength: 50
  }).run();
  cy.fit(undefined, 30);
}
