(() => {
  "use strict";

  const state = {
    runs: [],
    currentRun: null,
    trees: [],
    filter: "all",
    searchQuery: "",
    currentTreeId: null,
    activeTab: "action",
    pendingUrl: null,
    toastTimer: null,
    offlineMode: false,
    events: [],
    treeDone: false,
    cursor: 0,
    selectedNodeId: null,
    playing: false,
    playTimer: null,
    eventSource: null,
    diffCache: new Map(),
    view: { x: 24, y: 24, scale: 1 },
    showRawAction: false,
    capabilities: { live_enabled: false, daily_limit: 0, remaining_today: 0 },
    curves: [],
    activeCurveId: null,
    curvePoints: [],
    curveCollapse: null,
    curveStream: null,
    curveStatus: "",
    whatifs: [],
    whatifEventsByFork: new Map(),
    enabledWhatifs: new Set(),
    whatifStreams: new Map(),
    whatifMode: "hint",
    whatifStatus: "",
    password: (() => {
      try {
        return sessionStorage.getItem("forkworld_demo_password") || "";
      } catch {
        return "";
      }
    })(),
  };

  const $ = (id) => document.getElementById(id);

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function setModeBadge(text, cls) {
    const el = $("mode-badge");
    el.textContent = text;
    el.className = `badge ${cls}`;
  }

  function pct(val) {
    return val == null ? "—" : `${(val * 100).toFixed(1)}%`;
  }

  function showToast(msg) {
    const el = $("toast");
    if (!el) return;
    el.textContent = msg;
    el.hidden = false;
    if (state.toastTimer) clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => {
      el.hidden = true;
    }, 2200);
  }

  function syncUrl() {
    if (state.offlineMode) return;
    try {
      const url = new URL(window.location.href);
      if (state.currentRun) url.searchParams.set("run", state.currentRun);
      else url.searchParams.delete("run");
      if (state.currentTreeId) url.searchParams.set("tree", state.currentTreeId);
      else url.searchParams.delete("tree");
      if (state.selectedNodeId) url.searchParams.set("node", state.selectedNodeId);
      else url.searchParams.delete("node");
      if (state.activeTab && state.activeTab !== "action") url.searchParams.set("tab", state.activeTab);
      else url.searchParams.delete("tab");
      if (document.body.classList.contains("cinema-mode")) url.searchParams.set("cinema", "1");
      else url.searchParams.delete("cinema");
      window.history.replaceState({}, "", url.toString());
    } catch {
      // ignore
    }
  }

  function toggleCinema(forceVal = null) {
    const next = forceVal != null ? Boolean(forceVal) : !document.body.classList.contains("cinema-mode");
    document.body.classList.toggle("cinema-mode", next);
    const btn = $("cinema-btn");
    if (btn) btn.classList.toggle("active", next);
    syncUrl();
    setTimeout(() => {
      const { nodes, children } = buildTreeState(state.events, state.cursor, activeWhatifEvents());
      fitTree(layoutTree(nodes, children));
    }, 240);
  }

  function pickDefaultTree(trees) {
    if (!trees || !trees.length) return null;
    const ranked = [...trees].sort((a, b) => {
      const aScore = (a.any_solved ? 100 : 0) + (a.mixed_branch_points || 0) * 10 + (a.steps_saved || 0) * 0.01;
      const bScore = (b.any_solved ? 100 : 0) + (b.mixed_branch_points || 0) * 10 + (b.steps_saved || 0) * 0.01;
      return bScore - aScore;
    });
    return ranked[0].tree_id;
  }

  async function fetchJson(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return res.json();
  }

  function activeWhatifEvents() {
    if (state.offlineMode || state.cursor < state.events.length) return [];
    const out = [];
    for (const fid of state.enabledWhatifs) {
      const evs = state.whatifEventsByFork.get(fid);
      if (evs) out.push(...evs);
    }
    return out;
  }

  function buildTreeState(events, limit, extraEvents = []) {
    const nodes = new Map();
    const children = new Map();
    let startEv = null;
    let doneEv = null;
    const count = Math.min(limit, events.length);

    function applyEvent(ev) {
      if (ev.type === "tree_start") {
        startEv = ev;
      } else if (ev.type === "node") {
        const node = { ...ev };
        nodes.set(ev.node_id, node);
        if (!children.has(ev.node_id)) children.set(ev.node_id, []);
        if (ev.parent_id != null) {
          if (!children.has(ev.parent_id)) children.set(ev.parent_id, []);
          if (!children.get(ev.parent_id).includes(ev.node_id)) {
            children.get(ev.parent_id).push(ev.node_id);
          }
        }
      } else if (ev.type === "node_update") {
        const node = nodes.get(ev.node_id);
        if (node) {
          for (const [k, v] of Object.entries(ev)) {
            if (k !== "type" && k !== "tree_id" && k !== "node_id") {
              node[k] = v;
            }
          }
        }
      } else if (ev.type === "tree_done") {
        doneEv = ev;
      }
    }

    for (let i = 0; i < count; i++) applyEvent(events[i]);

    // Compute values V(n) and sibling advantages A(n) on the base tree first
    const values = new Map();
    const advantages = new Map();
    if (doneEv && doneEv.values) {
      for (const [k, v] of Object.entries(doneEv.values)) values.set(k, v);
      for (const [k, v] of Object.entries(doneEv.advantages || {})) advantages.set(k, v);
    } else {
      const roots = [];
      for (const [nid, n] of nodes) {
        if (n.parent_id == null) roots.push(nid);
      }
      function calcVal(nid) {
        const kids = children.get(nid) || [];
        if (!kids.length) {
          const r = nodes.get(nid)?.reward;
          const v = r != null ? Number(r) : null;
          values.set(nid, v);
          return v;
        }
        const vals = kids.map(calcVal).filter((v) => v != null);
        const v = vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
        values.set(nid, v);
        return v;
      }
      function assignAdv(nid, inherited) {
        advantages.set(nid, inherited);
        const kids = (children.get(nid) || []).filter((k) => values.get(k) != null);
        if (kids.length >= 2) {
          const total = kids.reduce((a, k) => a + values.get(k), 0);
          const n = kids.length;
          for (const k of kids) {
            const vk = values.get(k);
            assignAdv(k, vk - (total - vk) / (n - 1));
          }
        } else {
          for (const k of kids) assignAdv(k, inherited);
        }
      }
      for (const r of roots) {
        calcVal(r);
        assignAdv(r, null);
      }
    }

    const mixedParents = [];
    for (const [nid, kids] of children) {
      const kvals = kids.map((k) => values.get(k)).filter((v) => v != null);
      if (kvals.length >= 2 && Math.min(...kvals) < Math.max(...kvals)) {
        mixedParents.push(nid);
      }
    }

    // Merge what-if events without overwriting base tree values/advantages
    if (extraEvents.length) {
      for (const ev of extraEvents) applyEvent(ev);
      function calcWhatIfVal(nid) {
        const node = nodes.get(nid);
        if (!node || !node.whatif_id) return values.get(nid) ?? null;
        const kids = (children.get(nid) || []).filter((k) => nodes.get(k)?.whatif_id);
        if (!kids.length) {
          const r = node.reward;
          const v = r != null ? Number(r) : null;
          values.set(nid, v);
          return v;
        }
        const vals = kids.map(calcWhatIfVal).filter((v) => v != null);
        const v = vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
        values.set(nid, v);
        return v;
      }
      for (const [nid, n] of nodes) {
        if (n.whatif_id) calcWhatIfVal(nid);
      }
    }

    return { nodes, children, values, advantages, mixedParents, startEv, doneEv };
  }

  function layoutTree(nodes, children) {
    const DX = 164;
    const DY = 66;
    const pos = new Map();
    const roots = [];
    for (const [nid, n] of nodes) {
      if (n.parent_id == null) roots.push(nid);
    }
    let nextY = 0;

    function place(nid) {
      const node = nodes.get(nid);
      const kids = children.get(nid) || [];
      let y;
      if (!kids.length) {
        y = nextY * DY;
        nextY += 1;
      } else {
        const ys = kids.map(place);
        y = (ys[0] + ys[ys.length - 1]) / 2;
      }
      pos.set(nid, { x: (node.depth || 0) * DX, y });
      return y;
    }

    for (const r of roots) place(r);
    return pos;
  }

  function actionBadge(node) {
    if (node.parent_id == null) return "root";
    if (node.status === "error") return "err";
    const calls = node.tool_calls || [];
    if (!calls.length) return "text";
    const names = [...new Set(calls.map((c) => c.name))];
    if (names.includes("submit")) return "submit";
    if (names.includes("edit_file") || names.includes("write_file")) return "edit";
    if (names.includes("run_tests")) return "test";
    if (names.includes("read_file")) return "read";
    if (names.includes("bash")) return "bash";
    return names[0];
  }

  function nodeColors(node, val, isMixed) {
    if (node.status === "running") {
      return { fill: "#0c2530", stroke: "#22d3ee", accent: "#22d3ee", cls: "node-running" };
    }
    if (node.status === "error" || node.status === "pruned") {
      return { fill: "#131823", stroke: "#475569", accent: "#64748b", cls: "node-failed" };
    }
    if (node.status === "success" || val === 1) {
      return { fill: "#0d261a", stroke: "#22c55e", accent: "#4ade80", cls: "" };
    }
    if (val != null && val > 0 && val < 1) {
      return { fill: "#261c0b", stroke: "#f59e0b", accent: "#fbbf24", cls: isMixed ? "node-mixed" : "" };
    }
    return { fill: "#1f1218", stroke: "#881337", accent: "#f43f5e", cls: "node-failed" };
  }

  function applyTransform() {
    $("tree-viewport").setAttribute(
      "transform",
      `translate(${state.view.x}, ${state.view.y}) scale(${state.view.scale})`
    );
  }

  function fitTree(pos) {
    if (!pos || !pos.size) return;
    const wrap = $("svg-wrap").getBoundingClientRect();
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of pos.values()) {
      minX = Math.min(minX, p.x);
      maxX = Math.max(maxX, p.x + 132);
      minY = Math.min(minY, p.y - 24);
      maxY = Math.max(maxY, p.y + 28);
    }
    const w = Math.max(1, maxX - minX);
    const h = Math.max(1, maxY - minY);
    const pad = 36;
    const scale = Math.min(1.2, Math.max(0.22, Math.min((wrap.width - pad * 2) / w, (wrap.height - pad * 2) / h)));
    state.view.scale = scale;
    state.view.x = pad - minX * scale;
    state.view.y = Math.max(pad, (wrap.height - h * scale) / 2) - minY * scale;
    applyTransform();
  }

  function renderTree(shouldFit = false) {
    const { nodes, children, values, advantages, mixedParents, startEv, doneEv } = buildTreeState(
      state.events,
      state.cursor,
      activeWhatifEvents()
    );
    const pos = layoutTree(nodes, children);
    const mixedSet = new Set(mixedParents);
    const collapseIds = new Set(
      [state.curveCollapse?.from_node_id, state.curveCollapse?.to_node_id].filter(Boolean)
    );

    const edgesLayer = $("edges-layer");
    const nodesLayer = $("nodes-layer");
    edgesLayer.innerHTML = "";
    nodesLayer.innerHTML = "";

    const NS = "http://www.w3.org/2000/svg";
    const W = 126;
    const H = 42;

    for (const [nid, node] of nodes) {
      if (node.parent_id == null || !pos.has(node.parent_id) || !pos.has(nid)) continue;
      const p1 = pos.get(node.parent_id);
      const p2 = pos.get(nid);
      const x1 = p1.x + W;
      const y1 = p1.y;
      const x2 = p2.x;
      const y2 = p2.y;
      const mx = (x1 + x2) / 2;
      const dAttr = `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`;

      const path = document.createElementNS(NS, "path");
      path.setAttribute("d", dAttr);
      const val = values.get(nid);
      let edgeCls = "edge";
      const isWin = !node.whatif_id && (val === 1 || node.status === "success");
      if (node.whatif_id) edgeCls += " edge-whatif";
      else if (isWin) edgeCls += " edge-win";
      else if (val != null && val > 0 && val < 1) edgeCls += " edge-mixed";
      else if (node.status !== "running") edgeCls += " edge-failed";
      path.setAttribute("class", edgeCls);
      edgesLayer.appendChild(path);

      if (isWin) {
        const flow = document.createElementNS(NS, "path");
        flow.setAttribute("d", dAttr);
        flow.setAttribute("class", "edge-flow");
        edgesLayer.appendChild(flow);
      }
    }

    const tooltip = $("node-tooltip");
    const svgWrap = $("svg-wrap");

    for (const [nid, node] of nodes) {
      const p = pos.get(nid);
      if (!p) continue;
      const val = values.get(nid);
      const isMixed = mixedSet.has(nid);
      const isCollapse = collapseIds.has(nid);
      const colors = nodeColors(node, val, isMixed);

      const g = document.createElementNS(NS, "g");
      let gCls = `node-group ${colors.cls}`;
      if (nid === state.selectedNodeId) gCls += " node-selected";
      g.setAttribute("class", gCls);
      g.setAttribute("transform", `translate(${p.x}, ${p.y - H / 2})`);
      g.addEventListener("click", (e) => {
        e.stopPropagation();
        selectNode(nid);
      });
      g.addEventListener("mouseenter", (e) => {
        if (!tooltip || !svgWrap) return;
        const adv = advantages.get(nid);
        const obs = (node.observation_summary || node.observation || "").replace(/\s+/g, " ").slice(0, 120);
        tooltip.innerHTML = `
          <div class="tooltip-title">${esc(nid)} · ${esc(actionBadge(node))}</div>
          <div class="tooltip-meta">d=${node.depth ?? 0} · V=${val != null ? val.toFixed(2) : "—"} · A=${adv != null ? (adv >= 0 ? "+" : "") + adv.toFixed(2) : "—"}${node.diff ? " · edited" : ""}</div>
          ${obs ? `<div class="tooltip-obs">${esc(obs)}</div>` : ""}
        `;
        const rect = svgWrap.getBoundingClientRect();
        tooltip.style.left = `${Math.min(rect.width - 290, Math.max(10, e.clientX - rect.left + 14))}px`;
        tooltip.style.top = `${Math.min(rect.height - 110, Math.max(10, e.clientY - rect.top + 14))}px`;
        tooltip.hidden = false;
      });
      g.addEventListener("mousemove", (e) => {
        if (!tooltip || tooltip.hidden || !svgWrap) return;
        const rect = svgWrap.getBoundingClientRect();
        tooltip.style.left = `${Math.min(rect.width - 290, Math.max(10, e.clientX - rect.left + 14))}px`;
        tooltip.style.top = `${Math.min(rect.height - 110, Math.max(10, e.clientY - rect.top + 14))}px`;
      });
      g.addEventListener("mouseleave", () => {
        if (tooltip) tooltip.hidden = true;
      });

      if (isCollapse) {
        const ch = document.createElementNS(NS, "rect");
        ch.setAttribute("x", -6);
        ch.setAttribute("y", -6);
        ch.setAttribute("width", W + 12);
        ch.setAttribute("height", H + 12);
        ch.setAttribute("rx", 13);
        ch.setAttribute("class", "collapse-halo");
        g.appendChild(ch);
      } else if (isMixed) {
        const halo = document.createElementNS(NS, "rect");
        halo.setAttribute("x", -5);
        halo.setAttribute("y", -5);
        halo.setAttribute("width", W + 10);
        halo.setAttribute("height", H + 10);
        halo.setAttribute("rx", 13);
        halo.setAttribute("class", "div-halo");
        g.appendChild(halo);
      }

      const rect = document.createElementNS(NS, "rect");
      rect.setAttribute("width", W);
      rect.setAttribute("height", H);
      rect.setAttribute("fill", colors.fill);
      rect.setAttribute("stroke", node.whatif_id && node.status === "running" ? "#c084fc" : colors.stroke);
      rect.setAttribute("class", "node-rect");
      g.appendChild(rect);

      // Left semantic accent bar
      const strip = document.createElementNS(NS, "rect");
      strip.setAttribute("x", 0);
      strip.setAttribute("y", 4);
      strip.setAttribute("width", 3.5);
      strip.setAttribute("height", H - 8);
      strip.setAttribute("rx", 2);
      strip.setAttribute("fill", node.whatif_id ? "#c084fc" : colors.accent);
      g.appendChild(strip);

      const label = document.createElementNS(NS, "text");
      label.setAttribute("x", 10);
      label.setAttribute("y", 17);
      label.setAttribute("class", "node-label");
      const shortId = node.whatif_id ? nid.replace(`${node.whatif_id}_`, "wi:") : nid;
      label.textContent = `${shortId} · ${actionBadge(node)}`;
      g.appendChild(label);

      const sub = document.createElementNS(NS, "text");
      sub.setAttribute("x", 10);
      sub.setAttribute("y", 32);
      sub.setAttribute("class", "node-sub");
      sub.textContent = val != null ? `V=${val.toFixed(2)}` : `d=${node.depth}`;
      g.appendChild(sub);

      const adv = advantages.get(nid);
      if (adv != null) {
        const advText = document.createElementNS(NS, "text");
        advText.setAttribute("x", 58);
        advText.setAttribute("y", 32);
        advText.setAttribute("class", adv > 0 ? "node-adv-pos" : adv < 0 ? "node-adv-neg" : "node-sub");
        advText.textContent = `A=${adv >= 0 ? "+" : ""}${adv.toFixed(2)}`;
        g.appendChild(advText);
      }

      if (node.diff || node.whatif_id) {
        const dot = document.createElementNS(NS, "circle");
        dot.setAttribute("cx", W - 10);
        dot.setAttribute("cy", 11);
        dot.setAttribute("r", 3.5);
        dot.setAttribute("fill", node.whatif_id ? "#c084fc" : "#a78bfa");
        g.appendChild(dot);
      }

      nodesLayer.appendChild(g);
    }

    // Header info
    const title = startEv?.tree_id || state.currentTreeId || "Tree";
    $("tree-title").textContent = title;
    const badges = [];
    if (startEv?.package) badges.push(`<span class="badge badge-muted">${esc(startEv.package)}</span>`);
    for (const b of startEv?.bugs || []) {
      badges.push(`<span class="badge badge-amber">${esc(b)}</span>`);
    }
    if (doneEv?.metrics) {
      const m = doneEv.metrics;
      badges.push(
        m.any_solved
          ? `<span class="badge badge-green">solved ${m.leaves_solved}/${m.leaves_scored}</span>`
          : `<span class="badge badge-red">0/${m.leaves_scored} solved</span>`
      );
      $("tree-stats").textContent =
        `mixed: ${m.mixed_branch_points}/${m.branch_points} · steps: ${m.steps_used} vs ${m.equivalent_linear_steps} linear (${pct(m.prefix_reuse)} saved)`;
    } else {
      $("tree-stats").textContent = `${nodes.size} nodes · ${mixedParents.length} mixed branch points`;
    }
    $("tree-badges").innerHTML = badges.join("");

    const jumpBtn = $("jump-divergence");
    if (mixedParents.length > 0) {
      jumpBtn.hidden = false;
      jumpBtn.onclick = () => {
        selectNode(mixedParents[0]);
        activateTab("divergence");
      };
    } else {
      jumpBtn.hidden = true;
    }

    // Replay scrubber
    const scrubber = $("scrubber");
    scrubber.max = String(state.events.length);
    scrubber.value = String(state.cursor);
    const t0 = state.events[0]?.t;
    const tCur = state.events[Math.max(0, state.cursor - 1)]?.t;
    const dt = t0 != null && tCur != null ? ` +${(tCur - t0).toFixed(1)}s` : "";
    $("replay-info").textContent = `${state.cursor} / ${state.events.length}${dt}`;

    if (shouldFit) fitTree(pos);
    renderDivergenceTab(nodes, children, values, advantages, mixedParents);
    renderCurveTab(nodes, children);
    renderWhatIfTab(nodes);
    if (state.selectedNodeId && nodes.has(state.selectedNodeId)) {
      renderInspector(nodes, children, values, advantages);
    } else if (nodes.has("n0") && !state.selectedNodeId) {
      selectNode(mixedParents[0] || "n0");
    }
  }

  function renderDiffHtml(diffText) {
    if (!diffText) return `<div class="empty-hint">No file changes.</div>`;
    const lines = diffText.split("\n").map((line) => {
      let cls = "diff-line";
      if (line.startsWith("+++") || line.startsWith("---")) cls += " diff-hdr";
      else if (line.startsWith("@@")) cls += " diff-hunk";
      else if (line.startsWith("+")) cls += " diff-add";
      else if (line.startsWith("-")) cls += " diff-del";
      return `<div class="${cls}">${esc(line)}</div>`;
    });
    return `<div class="diff-block">${lines.join("")}</div>`;
  }

  async function selectNode(nid) {
    state.selectedNodeId = nid;
    syncUrl();
    const { nodes, children, values, advantages } = buildTreeState(
      state.events,
      state.cursor,
      activeWhatifEvents()
    );
    for (const g of $("nodes-layer").querySelectorAll(".node-group")) {
      g.classList.remove("node-selected");
    }
    renderTree(false);
    renderInspector(nodes, children, values, advantages);
  }

  async function renderInspector(nodes, children, values, advantages) {
    const nid = state.selectedNodeId;
    const node = nodes.get(nid);
    if (!node) return;

    const val = values.get(nid);
    const adv = advantages.get(nid);
    const statusCls =
      node.status === "success" ? "badge-green" :
      node.status === "running" ? "badge-cyan" :
      node.status === "failed" ? "badge-red" : "badge-muted";

    $("node-header").innerHTML = `
      <div class="node-header-top">
        <span class="node-id-title">${esc(nid)}</span>
        <span class="badge ${statusCls}">${esc(node.status || "unknown")}</span>
      </div>
      <div class="node-meta">
        <span>depth=${node.depth}</span>
        <span>V=${val != null ? val.toFixed(2) : "—"}</span>
        <span>A=${adv != null ? (adv >= 0 ? "+" : "") + adv.toFixed(2) : "—"}</span>
        <span>tok=${node.tokens ?? 0}</span>
        ${node.done ? `<span>done=${esc(node.done)}</span>` : ""}
        ${node.snapshot_id ? `<span>snap=${esc(node.snapshot_id.slice(0, 14))}…</span>` : ""}
      </div>
    `;

    // Action & Output tab
    const calls = node.tool_calls || [];
    const callsHtml = calls.length
      ? calls
          .map(
            (c) => `
          <div class="card">
            <div class="card-title"><span>${esc(c.name)}</span></div>
            <pre class="mono">${esc(JSON.stringify(c.arguments || {}, null, 2))}</pre>
          </div>`
          )
          .join("")
      : `<div class="card"><pre class="mono">${esc(node.action || "(root node)")}</pre></div>`;

    const rawToggle = node.action
      ? `<div class="card">
           <div class="card-title">
             <span>Assistant Reply</span>
             <button id="toggle-raw-btn" class="btn btn-ghost btn-sm">${state.showRawAction ? "Hide raw" : "Show raw"}</button>
           </div>
           ${state.showRawAction ? `<pre class="mono">${esc(node.action)}</pre>` : ""}
         </div>`
      : "";

    const obsHtml = `
      <div class="card">
        <div class="card-title"><span>Observation</span></div>
        <div class="obs-box"><pre class="mono">${esc(node.observation || node.observation_summary || "(none)")}</pre></div>
      </div>`;

    $("tab-action").innerHTML = callsHtml + rawToggle + obsHtml;
    const rawBtn = $("toggle-raw-btn");
    if (rawBtn) {
      rawBtn.onclick = () => {
        state.showRawAction = !state.showRawAction;
        renderInspector(nodes, children, values, advantages);
      };
    }

    // Diffs tab
    const parentId = node.parent_id;
    const directSibs = parentId != null ? (children.get(parentId) || []).filter((k) => k !== nid) : [];
    const sibOptions = directSibs.length ? directSibs : findBranchSiblings(nid, nodes, children);
    const defaultOther = sibOptions[0] || "";

    $("tab-diffs").innerHTML = `
      <div class="card">
        <div class="card-title"><span>Step Diff (vs parent ${esc(parentId || "—")})</span></div>
        ${renderDiffHtml(node.diff || "")}
      </div>
      <div id="server-diffs">
        <div class="empty-hint">${state.offlineMode ? "Cumulative & sibling file diffs require server mode." : "Loading cumulative & sibling diffs…"}</div>
      </div>
    `;

    if (!state.offlineMode && state.currentRun && state.currentTreeId) {
      loadAndRenderServerDiff(nid, defaultOther, sibOptions, values);
    }
  }

  function findBranchSiblings(nid, nodes, children) {
    let cur = nodes.get(nid)?.parent_id;
    let childOnPath = nid;
    while (cur != null) {
      const kids = children.get(cur) || [];
      if (kids.length >= 2) return kids.filter((k) => k !== childOnPath);
      childOnPath = cur;
      cur = nodes.get(cur)?.parent_id;
    }
    return [];
  }

  async function loadAndRenderServerDiff(nid, otherId, sibOptions, values) {
    const key = `${state.currentRun}:${state.currentTreeId}:${nid}:${otherId}`;
    let data = state.diffCache.get(key);
    if (!data) {
      try {
        const qs = new URLSearchParams({ node: nid });
        if (otherId) qs.set("other", otherId);
        data = await fetchJson(
          `/api/runs/${encodeURIComponent(state.currentRun)}/trees/${encodeURIComponent(state.currentTreeId)}/diff?${qs}`
        );
        state.diffCache.set(key, data);
      } catch (err) {
        const el = $("server-diffs");
        if (el) el.innerHTML = `<div class="empty-hint">Diff unavailable: ${esc(err.message)}</div>`;
        return;
      }
    }
    if (state.selectedNodeId !== nid) return;
    const el = $("server-diffs");
    if (!el) return;

    const sibSelect = sibOptions.length
      ? `<select id="sib-select">${sibOptions
          .map((s) => {
            const sv = values.get(s);
            const lbl = sv != null ? `${s} (V=${sv.toFixed(2)})` : s;
            return `<option value="${esc(s)}" ${s === otherId ? "selected" : ""}>${esc(lbl)}</option>`;
          })
          .join("")}</select>`
      : "";

    el.innerHTML = `
      <div class="card">
        <div class="card-title"><span>Cumulative Diff (vs initial repo)</span></div>
        ${renderDiffHtml(data.from_root_diff || "")}
      </div>
      ${
        sibOptions.length
          ? `<div class="card">
               <div class="card-title"><span>Diff vs Sibling</span>${sibSelect}</div>
               ${renderDiffHtml(data.sibling_diff || "")}
             </div>`
          : ""
      }
    `;

    const sel = $("sib-select");
    if (sel) {
      sel.onchange = () => loadAndRenderServerDiff(nid, sel.value, sibOptions, values);
    }
  }

  function renderDivergenceTab(nodes, children, values, advantages, mixedParents) {
    const el = $("tab-divergence");
    if (!mixedParents.length) {
      el.innerHTML = `<div class="empty-hint">No mixed-outcome branch points in this tree yet.</div>`;
      return;
    }
    el.innerHTML = mixedParents
      .map((pid) => {
        const p = nodes.get(pid);
        const kids = children.get(pid) || [];
        const kidCards = kids
          .map((k) => {
            const kn = nodes.get(k);
            const kv = values.get(k);
            const ka = advantages.get(k);
            const badge = kv === 1 ? "badge-green" : kv === 0 ? "badge-red" : "badge-amber";
            return `
              <div class="div-child">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                  <strong>${esc(k)} (${esc(actionBadge(kn))})</strong>
                  <span class="badge ${badge}">V=${kv != null ? kv.toFixed(2) : "—"} · A=${ka != null ? (ka >= 0 ? "+" : "") + ka.toFixed(2) : "—"}</span>
                </div>
                <div class="node-meta" style="margin-top:4px;">${esc(kn.observation_summary || "").slice(0, 120)}</div>
              </div>`;
          })
          .join("");

        return `
          <div class="card div-item" data-node="${esc(pid)}">
            <div class="card-title">
              <span>Branch at ${esc(pid)} (depth ${p?.depth ?? 0})</span>
              <span class="badge badge-amber">V=${values.get(pid)?.toFixed(2) ?? "—"}</span>
            </div>
            <div class="div-children">${kidCards}</div>
          </div>`;
      })
      .join("");

    for (const card of el.querySelectorAll(".div-item")) {
      card.addEventListener("click", () => selectNode(card.dataset.node));
    }
  }

  function savePassword(val) {
    state.password = val;
    try {
      sessionStorage.setItem("forkworld_demo_password", val);
    } catch {
      // ignore storage errors
    }
  }

  function renderCurveChartHtml(points, collapse) {
    if (!points.length) {
      return `<div class="empty-hint">No curve points yet.</div>`;
    }
    const W = 360;
    const H = 200;
    const padL = 36;
    const padR = 14;
    const padT = 14;
    const padB = 28;
    const cw = W - padL - padR;
    const ch = H - padT - padB;
    const maxD = Math.max(1, ...points.map((p) => p.depth));
    const sx = (d) => padL + (d / maxD) * cw;
    const sy = (r) => padT + (1 - r) * ch;

    let collapseRect = "";
    if (collapse && collapse.from_depth != null && collapse.to_depth != null) {
      const x1 = sx(collapse.from_depth);
      const x2 = sx(collapse.to_depth);
      collapseRect = `<rect class="curve-collapse-zone" x="${Math.min(x1, x2)}" y="${padT}" width="${Math.max(2, Math.abs(x2 - x1))}" height="${ch}" />`;
    }

    const gridLines = [0, 0.25, 0.5, 0.75, 1]
      .map((r) => {
        const y = sy(r);
        return `<line class="curve-grid" x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" />
                <text class="curve-label" x="${padL - 4}" y="${y + 3}" text-anchor="end">${Math.round(r * 100)}%</text>`;
      })
      .join("");

    const sorted = [...points].sort((a, b) => a.depth - b.depth);
    const poly = sorted.map((p) => `${sx(p.depth)},${sy(p.rate)}`).join(" ");
    const areaPath =
      sorted.length >= 2
        ? `M ${sx(sorted[0].depth)} ${H - padB} L ${sorted.map((p) => `${sx(p.depth)} ${sy(p.rate)}`).join(" L ")} L ${sx(sorted[sorted.length - 1].depth)} ${H - padB} Z`
        : "";
    const ciBars = sorted
      .map((p) => {
        const x = sx(p.depth);
        const y1 = sy(p.ci_high ?? p.rate);
        const y2 = sy(p.ci_low ?? p.rate);
        return `<line class="curve-ci" x1="${x}" y1="${y1}" x2="${x}" y2="${y2}" />`;
      })
      .join("");

    const ptsSvg = sorted
      .map((p) => {
        const x = sx(p.depth);
        const y = sy(p.rate);
        const title = `step ${p.depth} (${p.node_id || ""}): ${p.solved}/${p.total} (${Math.round(p.rate * 100)}%)`;
        return `<circle class="curve-point" cx="${x}" cy="${y}" r="4.5" data-node="${esc(p.node_id || "")}">
                  <title>${esc(title)}</title>
                </circle>
                <text class="curve-label" x="${x}" y="${H - 8}" text-anchor="middle">${p.depth}</text>`;
      })
      .join("");

    return `
      <svg class="curve-svg" viewBox="0 0 ${W} ${H}">
        <defs>
          <linearGradient id="curve-area-grad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.28" />
            <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.0" />
          </linearGradient>
        </defs>
        ${gridLines}
        ${collapseRect}
        <line class="curve-axis" x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" />
        <line class="curve-axis" x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" />
        ${areaPath ? `<path class="curve-area" d="${areaPath}" />` : ""}
        ${sorted.length >= 2 ? `<polyline class="curve-line" points="${poly}" />` : ""}
        ${ciBars}
        ${ptsSvg}
      </svg>`;
  }

  function connectCurveStream(runId, treeId, curveId, fromIndex = 0) {
    if (state.curveStream) {
      state.curveStream.close();
      state.curveStream = null;
    }
    const url = `/api/runs/${encodeURIComponent(runId)}/trees/${encodeURIComponent(treeId)}/curves/${encodeURIComponent(curveId)}/stream?from_index=${fromIndex}`;
    const es = new EventSource(url);
    state.curveStream = es;
    state.curveStatus = "Running success curve on Modal…";

    const upsertPoint = (pt) => {
      const idx = state.curvePoints.findIndex((p) => p.depth === pt.depth);
      if (idx >= 0) state.curvePoints[idx] = pt;
      else state.curvePoints.push(pt);
      state.curvePoints.sort((a, b) => a.depth - b.depth);
    };

    es.addEventListener("curve_point", (e) => {
      upsertPoint(JSON.parse(e.data));
      renderTree(false);
    });
    es.addEventListener("curve_done", (e) => {
      const ev = JSON.parse(e.data);
      state.curvePoints = ev.points || state.curvePoints;
      state.curveCollapse = ev.collapse || null;
      state.curveStatus = "Curve complete.";
      es.close();
      state.curveStream = null;
      refreshCurves(runId, treeId);
      renderTree(false);
    });
    es.addEventListener("curve_error", (e) => {
      const ev = JSON.parse(e.data);
      state.curveStatus = `Error: ${ev.error || "curve failed"}`;
      es.close();
      state.curveStream = null;
      renderTree(false);
    });
    es.addEventListener("stream_end", () => {
      es.close();
      state.curveStream = null;
    });
  }

  async function refreshCurves(runId, treeId) {
    try {
      const data = await fetchJson(
        `/api/runs/${encodeURIComponent(runId)}/trees/${encodeURIComponent(treeId)}/curves`
      );
      state.curves = data.curves || [];
      if (state.curves.length && !state.activeCurveId) {
        const first = state.curves[0];
        state.activeCurveId = first.curve_id;
        state.curvePoints = first.points || [];
        state.curveCollapse = first.collapse || null;
        if (first.status === "running") {
          connectCurveStream(runId, treeId, first.curve_id, 0);
        }
      }
      renderTree(false);
    } catch {
      // ignore
    }
  }

  function renderCurveTab(nodes, children) {
    const el = $("tab-curve");
    if (!el) return;
    if (state.offlineMode) {
      el.innerHTML = `<div class="empty-hint">Success curves require server mode.</div>`;
      return;
    }

    const leaves = [];
    for (const [nid, kids] of children) {
      const node = nodes.get(nid);
      if (!node || node.whatif_id) continue;
      if (!kids.some((k) => !nodes.get(k)?.whatif_id)) leaves.push(node);
    }
    const defaultLeaf =
      (state.selectedNodeId && leaves.some((l) => l.node_id === state.selectedNodeId) && state.selectedNodeId) ||
      leaves.find((l) => l.status === "failed")?.node_id ||
      leaves[0]?.node_id ||
      "";

    const collapseBanner = state.curveCollapse
      ? `<div class="curve-collapse-banner">
           <strong>Collapse detected:</strong> step ${state.curveCollapse.from_depth} (${esc(state.curveCollapse.from_node_id || "—")}: ${pct(state.curveCollapse.from_rate)})
           → step ${state.curveCollapse.to_depth} (${esc(state.curveCollapse.to_node_id || "—")}: ${pct(state.curveCollapse.to_rate)})
           (−${pct(state.curveCollapse.drop)})
         </div>`
      : "";

    const curvePicker = state.curves.length
      ? `<div class="form-field">
           <label>Saved Curves</label>
           <select id="curve-select">
             ${state.curves
               .map(
                 (c) =>
                   `<option value="${esc(c.curve_id)}" ${c.curve_id === state.activeCurveId ? "selected" : ""}>${esc(c.leaf_id || c.curve_id)} (${esc(c.status)})</option>`
               )
               .join("")}
           </select>
         </div>`
      : "";

    const cap = state.capabilities;
    const disabledAttr = cap.live_enabled ? "" : "disabled";
    const quotaText = cap.live_enabled
      ? `Remaining today: ${cap.remaining_today}/${cap.daily_limit}`
      : "Live GPU runner not configured on this server.";

    el.innerHTML = `
      ${curvePicker}
      ${collapseBanner}
      <div class="card">
        <div class="card-title"><span>Success Probability p(step)</span></div>
        ${renderCurveChartHtml(state.curvePoints, state.curveCollapse)}
      </div>
      <div class="card">
        <div class="card-title"><span>Run Success Curve</span></div>
        <div class="form-field">
          <label>Target Leaf</label>
          <select id="curve-leaf">
            ${leaves
              .map(
                (l) =>
                  `<option value="${esc(l.node_id)}" ${l.node_id === defaultLeaf ? "selected" : ""}>${esc(l.node_id)} (d=${l.depth}, ${esc(l.status || "unknown")})</option>`
              )
              .join("")}
          </select>
        </div>
        <div class="form-grid">
          <div class="form-field"><label>Rollouts/step</label><input id="curve-rollouts" type="number" min="1" max="8" value="4" /></div>
          <div class="form-field"><label>Anchors</label><input id="curve-anchors" type="number" min="2" max="8" value="4" /></div>
        </div>
        <div class="form-grid">
          <div class="form-field"><label>Bisect rounds</label><input id="curve-bisect" type="number" min="0" max="5" value="2" /></div>
          <div class="form-field"><label>Demo Password</label><input id="curve-password" type="password" value="${esc(state.password)}" placeholder="Password" /></div>
        </div>
        <div class="form-row">
          <span class="status-msg">${esc(quotaText)}</span>
          <button id="run-curve-btn" class="btn btn-primary btn-sm" ${disabledAttr}>Run Curve</button>
        </div>
        ${state.curveStatus ? `<div class="status-msg">${esc(state.curveStatus)}</div>` : ""}
      </div>
    `;

    for (const ptEl of el.querySelectorAll(".curve-point")) {
      ptEl.addEventListener("click", () => {
        if (ptEl.dataset.node) selectNode(ptEl.dataset.node);
      });
    }
    const sel = $("curve-select");
    if (sel) {
      sel.onchange = () => {
        const c = state.curves.find((x) => x.curve_id === sel.value);
        if (c) {
          state.activeCurveId = c.curve_id;
          state.curvePoints = c.points || [];
          state.curveCollapse = c.collapse || null;
          renderTree(false);
        }
      };
    }
    const pwdInput = $("curve-password");
    if (pwdInput) pwdInput.oninput = () => savePassword(pwdInput.value);

    const runBtn = $("run-curve-btn");
    if (runBtn) {
      runBtn.onclick = async () => {
        const leafId = $("curve-leaf")?.value;
        if (!leafId) return;
        savePassword($("curve-password")?.value || "");
        state.curveStatus = "Submitting curve job…";
        renderCurveTab(nodes, children);
        try {
          const res = await fetch(
            `/api/runs/${encodeURIComponent(state.currentRun)}/trees/${encodeURIComponent(state.currentTreeId)}/curve`,
            {
              method: "POST",
              headers: {
                "Content-Type": "application/json",
                "X-Forkworld-Password": state.password,
              },
              body: JSON.stringify({
                leaf_id: leafId,
                rollouts_per_step: Number($("curve-rollouts")?.value || 4),
                anchors: Number($("curve-anchors")?.value || 4),
                bisect_rounds: Number($("curve-bisect")?.value || 2),
              }),
            }
          );
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || `${res.status}`);
          state.capabilities.remaining_today = data.remaining_today;
          state.activeCurveId = data.curve_id;
          state.curvePoints = [];
          state.curveCollapse = null;
          connectCurveStream(state.currentRun, state.currentTreeId, data.curve_id, 0);
          renderCurveTab(nodes, children);
        } catch (err) {
          state.curveStatus = `Error: ${err.message}`;
          renderCurveTab(nodes, children);
        }
      };
    }
  }

  function connectWhatIfStream(runId, treeId, forkId, fromIndex = 0) {
    if (state.whatifStreams.has(forkId)) {
      state.whatifStreams.get(forkId).close();
    }
    const url = `/api/runs/${encodeURIComponent(runId)}/trees/${encodeURIComponent(treeId)}/whatif/${encodeURIComponent(forkId)}/stream?from_index=${fromIndex}`;
    const es = new EventSource(url);
    state.whatifStreams.set(forkId, es);
    state.enabledWhatifs.add(forkId);
    state.whatifStatus = `Fork ${forkId} running…`;

    const pushEv = (ev) => {
      const arr = state.whatifEventsByFork.get(forkId) || [];
      arr.push(ev);
      state.whatifEventsByFork.set(forkId, arr);
    };

    es.addEventListener("node", (e) => {
      pushEv(JSON.parse(e.data));
      renderTree(false);
    });
    es.addEventListener("node_update", (e) => {
      pushEv(JSON.parse(e.data));
      renderTree(false);
    });
    es.addEventListener("whatif_done", (e) => {
      const ev = JSON.parse(e.data);
      state.whatifStatus = `Done: ${ev.leaves_solved}/${ev.leaves_scored} solved.`;
      es.close();
      state.whatifStreams.delete(forkId);
      refreshWhatIfs(runId, treeId);
    });
    es.addEventListener("whatif_error", (e) => {
      const ev = JSON.parse(e.data);
      state.whatifStatus = `Error: ${ev.error || "whatif failed"}`;
      es.close();
      state.whatifStreams.delete(forkId);
      renderTree(false);
    });
    es.addEventListener("stream_end", () => {
      es.close();
      state.whatifStreams.delete(forkId);
    });
  }

  async function refreshWhatIfs(runId, treeId) {
    try {
      const data = await fetchJson(
        `/api/runs/${encodeURIComponent(runId)}/trees/${encodeURIComponent(treeId)}/whatifs`
      );
      state.whatifs = data.whatifs || [];
      for (const wi of state.whatifs) {
        if (!state.whatifEventsByFork.has(wi.fork_id)) {
          const evData = await fetchJson(
            `/api/runs/${encodeURIComponent(runId)}/trees/${encodeURIComponent(treeId)}/whatif/${encodeURIComponent(wi.fork_id)}/events`
          );
          state.whatifEventsByFork.set(wi.fork_id, evData.events || []);
          state.enabledWhatifs.add(wi.fork_id);
          if (!evData.done) {
            connectWhatIfStream(runId, treeId, wi.fork_id, (evData.events || []).length);
          }
        }
      }
      renderTree(false);
    } catch {
      // ignore
    }
  }

  function renderWhatIfTab(nodes) {
    const el = $("tab-whatif");
    if (!el) return;
    if (state.offlineMode) {
      el.innerHTML = `<div class="empty-hint">What-if forks require server mode.</div>`;
      return;
    }

    const selNode = nodes.get(state.selectedNodeId);
    const defaultAction = selNode?.action || "";
    const cap = state.capabilities;
    const disabledAttr = cap.live_enabled && selNode ? "" : "disabled";
    const quotaText = cap.live_enabled
      ? `Remaining today: ${cap.remaining_today}/${cap.daily_limit}`
      : "Live GPU runner not configured on this server.";

    const listHtml = state.whatifs.length
      ? state.whatifs
          .map((w) => {
            const checked = state.enabledWhatifs.has(w.fork_id) ? "checked" : "";
            const badge =
              w.status === "running"
                ? `<span class="badge badge-cyan">running</span>`
                : w.any_solved
                ? `<span class="badge badge-green">${w.leaves_solved}/${w.leaves_scored}</span>`
                : `<span class="badge badge-red">${w.leaves_solved}/${w.leaves_scored}</span>`;
            return `
              <div class="whatif-item">
                <label>
                  <input type="checkbox" class="wi-toggle" data-fork="${esc(w.fork_id)}" ${checked} />
                  <span><strong>${esc(w.fork_id)}</strong> (${esc(w.mode)} @ ${esc(w.fork_from_node_id || "—")})</span>
                </label>
                ${badge}
              </div>`;
          })
          .join("")
      : `<div class="empty-hint">No what-if forks for this tree yet.</div>`;

    el.innerHTML = `
      <div class="card">
        <div class="card-title"><span>Fork from ${esc(state.selectedNodeId || "—")}</span></div>
        <div class="mode-toggle">
          <button id="wi-mode-hint" class="btn btn-sm ${state.whatifMode === "hint" ? "active" : ""}">Add Hint</button>
          <button id="wi-mode-edit" class="btn btn-sm ${state.whatifMode === "edit_action" ? "active" : ""}">Override Action</button>
        </div>
        ${
          state.whatifMode === "hint"
            ? `<div class="form-field"><label>Hint (appended at ${esc(state.selectedNodeId || "node")})</label><textarea id="wi-hint" placeholder="e.g. Check the off-by-one condition in calculate_total()"></textarea></div>`
            : `<div class="form-field"><label>Replacement Action (forks from parent ${esc(selNode?.parent_id || state.selectedNodeId || "—")})</label><textarea id="wi-action">${esc(defaultAction)}</textarea></div>`
        }
        <div class="form-grid">
          <div class="form-field"><label>Samples</label><input id="wi-samples" type="number" min="1" max="4" value="2" /></div>
          <div class="form-field"><label>Demo Password</label><input id="wi-password" type="password" value="${esc(state.password)}" placeholder="Password" /></div>
        </div>
        <div class="form-row">
          <span class="status-msg">${esc(quotaText)}</span>
          <button id="run-whatif-btn" class="btn btn-primary btn-sm" ${disabledAttr}>Fork &amp; Run</button>
        </div>
        ${state.whatifStatus ? `<div class="status-msg">${esc(state.whatifStatus)}</div>` : ""}
      </div>
      <div class="card">
        <div class="card-title"><span>What-if Branches</span></div>
        ${listHtml}
      </div>
    `;

    $("wi-mode-hint").onclick = () => {
      state.whatifMode = "hint";
      renderWhatIfTab(nodes);
    };
    $("wi-mode-edit").onclick = () => {
      state.whatifMode = "edit_action";
      renderWhatIfTab(nodes);
    };
    const pwdInput = $("wi-password");
    if (pwdInput) pwdInput.oninput = () => savePassword(pwdInput.value);

    for (const cb of el.querySelectorAll(".wi-toggle")) {
      cb.onchange = () => {
        if (cb.checked) state.enabledWhatifs.add(cb.dataset.fork);
        else state.enabledWhatifs.delete(cb.dataset.fork);
        renderTree(false);
      };
    }

    const runBtn = $("run-whatif-btn");
    if (runBtn) {
      runBtn.onclick = async () => {
        if (!state.selectedNodeId) return;
        savePassword($("wi-password")?.value || "");
        state.whatifStatus = "Submitting what-if fork…";
        const hint = $("wi-hint")?.value || "";
        const action = $("wi-action")?.value || "";
        const samples = Number($("wi-samples")?.value || 2);
        renderWhatIfTab(nodes);
        try {
          const res = await fetch(
            `/api/runs/${encodeURIComponent(state.currentRun)}/trees/${encodeURIComponent(state.currentTreeId)}/whatif`,
            {
              method: "POST",
              headers: {
                "Content-Type": "application/json",
                "X-Forkworld-Password": state.password,
              },
              body: JSON.stringify({
                node_id: state.selectedNodeId,
                mode: state.whatifMode,
                hint,
                action,
                samples,
              }),
            }
          );
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || `${res.status}`);
          state.capabilities.remaining_today = data.remaining_today;
          connectWhatIfStream(state.currentRun, state.currentTreeId, data.fork_id, 0);
          refreshWhatIfs(state.currentRun, state.currentTreeId);
        } catch (err) {
          state.whatifStatus = `Error: ${err.message}`;
          renderWhatIfTab(nodes);
        }
      };
    }
  }

  function activateTab(name) {
    state.activeTab = name;
    for (const b of document.querySelectorAll(".tab")) {
      b.classList.toggle("active", b.dataset.tab === name);
    }
    for (const p of document.querySelectorAll(".tab-panel")) {
      p.classList.toggle("active", p.id === `tab-${name}`);
    }
    syncUrl();
  }

  function stopReplay() {
    state.playing = false;
    $("play-btn").textContent = "Play";
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
  }

  function startReplay() {
    if (state.cursor >= state.events.length) state.cursor = 0;
    state.playing = true;
    $("play-btn").textContent = "Pause";
    const speed = Number($("speed-select").value) || 5;
    const ms = Math.max(40, Math.round(500 / speed));
    state.playTimer = setInterval(() => {
      if (state.cursor >= state.events.length) {
        stopReplay();
        return;
      }
      state.cursor += 1;
      renderTree(false);
    }, ms);
  }

  function closeStream() {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
    if (state.curveStream) {
      state.curveStream.close();
      state.curveStream = null;
    }
    for (const es of state.whatifStreams.values()) {
      es.close();
    }
    state.whatifStreams.clear();
  }

  function connectStream(runId, treeId, fromIndex) {
    closeStream();
    const url = `/api/runs/${encodeURIComponent(runId)}/trees/${encodeURIComponent(treeId)}/stream?from_index=${fromIndex}`;
    const es = new EventSource(url);
    state.eventSource = es;
    setModeBadge("Live SSE", "badge-cyan");

    const onEv = (e) => {
      const ev = JSON.parse(e.data);
      const wasAtEnd = state.cursor === state.events.length;
      state.events.push(ev);
      if (wasAtEnd) state.cursor = state.events.length;
      if (ev.type === "tree_done") state.treeDone = true;
      renderTree(false);
    };

    for (const t of ["tree_start", "node", "node_update", "tree_done"]) {
      es.addEventListener(t, onEv);
    }
    es.addEventListener("stream_end", () => {
      closeStream();
      setModeBadge("Completed", "badge-green");
    });
    es.onerror = () => {
      closeStream();
    };
  }

  function renderTreeList() {
    const q = (state.searchQuery || "").trim().toLowerCase();
    const filtered = state.trees.filter((t) => {
      if (state.filter === "mixed" && !(t.mixed_branch_points > 0)) return false;
      if (state.filter === "solved" && !t.any_solved) return false;
      if (state.filter === "failed" && t.any_solved) return false;
      if (q) {
        const hay = `${t.tree_id} ${(t.bugs || []).join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    $("tree-list").innerHTML = filtered.length
      ? filtered
          .map((t) => {
            const active = !state.offlineMode && t.tree_id === state.currentTreeId ? "active" : "";
            const badge =
              t.status === "running"
                ? `<span class="badge badge-cyan">running</span>`
                : t.any_solved
                ? `<span class="badge badge-green">${t.leaves_solved}/${t.leaves_scored}</span>`
                : `<span class="badge badge-red">0/${t.leaves_scored}</span>`;
            const mixed = t.mixed_branch_points > 0 ? `<span class="badge badge-amber">${t.mixed_branch_points} mixed</span>` : "";
            return `
              <div class="tree-item ${active}" data-tree="${esc(t.tree_id)}">
                <div class="tree-item-top">
                  <span>${esc(t.tree_id)}</span>
                  ${badge}
                </div>
                <div class="tree-item-sub">
                  ${(t.bugs || []).map((b) => `<span>${esc(b)}</span>`).join("")}
                  ${mixed}
                  <span>${t.steps_saved} saved</span>
                </div>
              </div>`;
          })
          .join("")
      : `<div class="empty-hint" style="padding:12px;">No trees match filter.</div>`;

    for (const el of $("tree-list").querySelectorAll(".tree-item")) {
      el.addEventListener("click", () => selectTree(el.dataset.tree));
    }
  }

  async function selectRun(runId) {
    state.currentRun = runId;
    state.offlineMode = false;
    closeStream();
    stopReplay();
    const data = await fetchJson(`/api/runs/${encodeURIComponent(runId)}/trees`);
    state.trees = data.trees || [];
    const r = data.summary?.results || {};
    const cfg = data.config || {};
    $("run-summary").innerHTML = `
      <div class="stat-box"><div class="stat-label">Tree Solve</div><div class="stat-val">${pct(r.tree_solve_rate)}</div></div>
      <div class="stat-box"><div class="stat-label">Mixed Branches</div><div class="stat-val">${r.mixed_branch_points ?? "—"} / ${r.branch_points ?? "—"}</div></div>
      <div class="stat-box"><div class="stat-label">Prefix Reuse</div><div class="stat-val">${pct(r.prefix_reuse)}</div></div>
      <div class="stat-box"><div class="stat-label">Model</div><div class="stat-val" style="font-size:11px;">${esc((cfg.model || "—").split("/").pop())}</div></div>
    `;
    renderTreeList();
    const requestedTree = state.pendingUrl?.tree;
    if (requestedTree && state.trees.some((t) => t.tree_id === requestedTree)) {
      await selectTree(requestedTree);
    } else if (state.trees.length) {
      await selectTree(pickDefaultTree(state.trees));
    }
  }

  async function selectTree(treeId) {
    state.offlineMode = false;
    state.currentTreeId = treeId;
    state.selectedNodeId = null;
    state.diffCache.clear();
    state.curves = [];
    state.activeCurveId = null;
    state.curvePoints = [];
    state.curveCollapse = null;
    state.curveStatus = "";
    state.whatifs = [];
    state.whatifEventsByFork.clear();
    state.enabledWhatifs.clear();
    state.whatifStatus = "";
    closeStream();
    stopReplay();
    renderTreeList();

    const data = await fetchJson(
      `/api/runs/${encodeURIComponent(state.currentRun)}/trees/${encodeURIComponent(treeId)}/events`
    );
    state.events = data.events || [];
    state.treeDone = Boolean(data.done);
    state.cursor = state.events.length;
    setModeBadge(state.treeDone ? "Completed" : "Running", state.treeDone ? "badge-green" : "badge-cyan");
    $("live-btn").hidden = false;
    $("live-btn").onclick = () => connectStream(state.currentRun, treeId, state.events.length);

    if (state.pendingUrl?.node) {
      state.selectedNodeId = state.pendingUrl.node;
      state.pendingUrl.node = null;
    }
    if (state.pendingUrl?.tab) {
      activateTab(state.pendingUrl.tab);
      state.pendingUrl.tab = null;
    }
    state.pendingUrl = null;
    syncUrl();

    renderTree(true);
    refreshCurves(state.currentRun, treeId);
    refreshWhatIfs(state.currentRun, treeId);
    if (!state.treeDone) {
      connectStream(state.currentRun, treeId, state.events.length);
    }
  }

  function loadOfflineText(filename, text) {
    closeStream();
    stopReplay();
    state.offlineMode = true;
    state.currentTreeId = filename.replace(/\.jsonl$/, "");
    state.selectedNodeId = null;
    state.events = [];
    for (const line of text.split(/\r?\n/)) {
      if (!line.trim()) continue;
      try {
        state.events.push(JSON.parse(line));
      } catch {
        // skip truncated line
      }
    }
    state.treeDone = state.events.some((e) => e.type === "tree_done");
    state.cursor = state.events.length;
    $("live-btn").hidden = true;
    setModeBadge("Offline Replay", "badge-muted");
    renderTree(true);
  }

  function wireEvents() {
    $("run-select").addEventListener("change", (e) => selectRun(e.target.value));
    const searchEl = $("tree-search");
    if (searchEl) {
      searchEl.addEventListener("input", (e) => {
        state.searchQuery = e.target.value;
        renderTreeList();
      });
    }
    const cinemaBtn = $("cinema-btn");
    if (cinemaBtn) {
      cinemaBtn.addEventListener("click", () => toggleCinema());
    }
    const shareBtn = $("share-btn");
    if (shareBtn) {
      shareBtn.addEventListener("click", async () => {
        syncUrl();
        try {
          await navigator.clipboard.writeText(window.location.href);
          showToast("Link copied to clipboard");
        } catch {
          showToast("URL updated in address bar");
        }
      });
    }
    window.addEventListener("keydown", (e) => {
      const tag = e.target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.code === "Space") {
        e.preventDefault();
        if (state.playing) stopReplay();
        else startReplay();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        stopReplay();
        state.cursor = Math.max(0, state.cursor - 1);
        renderTree(false);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        stopReplay();
        state.cursor = Math.min(state.events.length, state.cursor + 1);
        renderTree(false);
      } else if (e.key === "f" || e.key === "F") {
        const { nodes, children } = buildTreeState(state.events, state.cursor, activeWhatifEvents());
        fitTree(layoutTree(nodes, children));
      } else if (e.key === "d" || e.key === "D") {
        const jumpBtn = $("jump-divergence");
        if (jumpBtn && !jumpBtn.hidden) jumpBtn.click();
      } else if (e.key === "c" || e.key === "C") {
        toggleCinema();
      }
    });
    $("offline-file").addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => loadOfflineText(file.name, String(reader.result || ""));
      reader.readAsText(file);
    });

    for (const pill of document.querySelectorAll(".pill")) {
      pill.addEventListener("click", () => {
        state.filter = pill.dataset.filter;
        for (const p of document.querySelectorAll(".pill")) p.classList.toggle("active", p === pill);
        renderTreeList();
      });
    }

    for (const tab of document.querySelectorAll(".tab")) {
      tab.addEventListener("click", () => activateTab(tab.dataset.tab));
    }

    $("play-btn").addEventListener("click", () => (state.playing ? stopReplay() : startReplay()));
    $("step-back").addEventListener("click", () => {
      stopReplay();
      state.cursor = Math.max(0, state.cursor - 1);
      renderTree(false);
    });
    $("step-fwd").addEventListener("click", () => {
      stopReplay();
      state.cursor = Math.min(state.events.length, state.cursor + 1);
      renderTree(false);
    });
    $("scrubber").addEventListener("input", (e) => {
      stopReplay();
      state.cursor = Number(e.target.value);
      renderTree(false);
    });
    $("speed-select").addEventListener("change", () => {
      if (state.playing) {
        stopReplay();
        startReplay();
      }
    });

    // Pan & zoom
    const wrap = $("svg-wrap");
    let dragging = false;
    let lastPt = { x: 0, y: 0 };
    wrap.addEventListener("mousedown", (e) => {
      if (e.target.closest(".node-group")) return;
      dragging = true;
      lastPt = { x: e.clientX, y: e.clientY };
    });
    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      state.view.x += e.clientX - lastPt.x;
      state.view.y += e.clientY - lastPt.y;
      lastPt = { x: e.clientX, y: e.clientY };
      applyTransform();
    });
    window.addEventListener("mouseup", () => { dragging = false; });
    wrap.addEventListener("wheel", (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.1 : 0.9;
      const rect = wrap.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const next = Math.min(2.5, Math.max(0.18, state.view.scale * factor));
      const ratio = next / state.view.scale;
      state.view.x = mx - (mx - state.view.x) * ratio;
      state.view.y = my - (my - state.view.y) * ratio;
      state.view.scale = next;
      applyTransform();
    }, { passive: false });

    $("zoom-in").addEventListener("click", () => {
      state.view.scale = Math.min(2.5, state.view.scale * 1.2);
      applyTransform();
    });
    $("zoom-out").addEventListener("click", () => {
      state.view.scale = Math.max(0.18, state.view.scale / 1.2);
      applyTransform();
    });
    $("zoom-fit").addEventListener("click", () => {
      const { nodes, children } = buildTreeState(state.events, state.cursor, activeWhatifEvents());
      fitTree(layoutTree(nodes, children));
    });
  }

  async function init() {
    wireEvents();
    const params = new URLSearchParams(window.location.search);
    const reqRun = params.get("run");
    const reqTree = params.get("tree");
    const reqNode = params.get("node");
    const reqTab = params.get("tab");
    if (params.get("cinema") === "1") {
      document.body.classList.add("cinema-mode");
      const btn = $("cinema-btn");
      if (btn) btn.classList.add("active");
    }
    if (reqTree || reqNode || reqTab) {
      state.pendingUrl = { tree: reqTree, node: reqNode, tab: reqTab };
    }
    try {
      state.capabilities = await fetchJson("/api/capabilities");
    } catch {
      // offline or older server
    }
    try {
      const data = await fetchJson("/api/runs");
      state.runs = data.runs || [];
      const sel = $("run-select");
      sel.innerHTML = state.runs
        .map((r) => `<option value="${esc(r.run_id)}">${esc(r.run_id)} (${r.trees_done ?? 0} trees)</option>`)
        .join("");
      if (state.runs.length) {
        const initialRun =
          reqRun && state.runs.some((r) => r.run_id === reqRun) ? reqRun : state.runs[0].run_id;
        sel.value = initialRun;
        await selectRun(initialRun);
      } else {
        setModeBadge("No Runs", "badge-muted");
      }
    } catch {
      setModeBadge("Offline", "badge-muted");
    }
  }

  init();
})();
