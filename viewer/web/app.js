(() => {
  "use strict";

  const state = {
    runs: [],
    currentRun: null,
    trees: [],
    filter: "all",
    currentTreeId: null,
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

  async function fetchJson(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return res.json();
  }

  function buildTreeState(events, limit) {
    const nodes = new Map();
    const children = new Map();
    let startEv = null;
    let doneEv = null;
    const count = Math.min(limit, events.length);

    for (let i = 0; i < count; i++) {
      const ev = events[i];
      if (ev.type === "tree_start") {
        startEv = ev;
      } else if (ev.type === "node") {
        const node = { ...ev };
        nodes.set(ev.node_id, node);
        if (!children.has(ev.node_id)) children.set(ev.node_id, []);
        if (ev.parent_id != null) {
          if (!children.has(ev.parent_id)) children.set(ev.parent_id, []);
          children.get(ev.parent_id).push(ev.node_id);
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

    // Compute values V(n) and sibling advantages A(n)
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

    return { nodes, children, values, advantages, mixedParents, startEv, doneEv };
  }

  function layoutTree(nodes, children) {
    const DX = 148;
    const DY = 58;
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
      return { fill: "#132933", stroke: "#39c5cf", cls: "node-running" };
    }
    if (node.status === "error" || node.status === "pruned") {
      return { fill: "#21262d", stroke: "#6e7681", cls: "" };
    }
    if (node.status === "success" || val === 1) {
      return { fill: "#132e1e", stroke: "#3fb950", cls: "" };
    }
    if (val != null && val > 0 && val < 1) {
      return { fill: "#2e2412", stroke: "#d29922", cls: isMixed ? "node-mixed" : "" };
    }
    return { fill: "#241619", stroke: "#7a3535", cls: "" };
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
      maxX = Math.max(maxX, p.x + 112);
      minY = Math.min(minY, p.y - 20);
      maxY = Math.max(maxY, p.y + 24);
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
      state.cursor
    );
    const pos = layoutTree(nodes, children);
    const mixedSet = new Set(mixedParents);

    const edgesLayer = $("edges-layer");
    const nodesLayer = $("nodes-layer");
    edgesLayer.innerHTML = "";
    nodesLayer.innerHTML = "";

    const NS = "http://www.w3.org/2000/svg";
    const W = 108;
    const H = 36;

    for (const [nid, node] of nodes) {
      if (node.parent_id == null || !pos.has(node.parent_id) || !pos.has(nid)) continue;
      const p1 = pos.get(node.parent_id);
      const p2 = pos.get(nid);
      const x1 = p1.x + W;
      const y1 = p1.y;
      const x2 = p2.x;
      const y2 = p2.y;
      const mx = (x1 + x2) / 2;

      const path = document.createElementNS(NS, "path");
      path.setAttribute("d", `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`);
      const val = values.get(nid);
      let edgeCls = "edge";
      if (val === 1 || node.status === "success") edgeCls += " edge-win";
      else if (val != null && val > 0 && val < 1) edgeCls += " edge-mixed";
      path.setAttribute("class", edgeCls);
      edgesLayer.appendChild(path);
    }

    for (const [nid, node] of nodes) {
      const p = pos.get(nid);
      if (!p) continue;
      const val = values.get(nid);
      const isMixed = mixedSet.has(nid);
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

      if (isMixed) {
        const halo = document.createElementNS(NS, "rect");
        halo.setAttribute("x", -4);
        halo.setAttribute("y", -4);
        halo.setAttribute("width", W + 8);
        halo.setAttribute("height", H + 8);
        halo.setAttribute("rx", 10);
        halo.setAttribute("class", "div-halo");
        g.appendChild(halo);
      }

      const rect = document.createElementNS(NS, "rect");
      rect.setAttribute("width", W);
      rect.setAttribute("height", H);
      rect.setAttribute("fill", colors.fill);
      rect.setAttribute("stroke", colors.stroke);
      rect.setAttribute("class", "node-rect");
      g.appendChild(rect);

      const label = document.createElementNS(NS, "text");
      label.setAttribute("x", 8);
      label.setAttribute("y", 15);
      label.setAttribute("class", "node-label");
      label.textContent = `${nid} · ${actionBadge(node)}`;
      g.appendChild(label);

      const sub = document.createElementNS(NS, "text");
      sub.setAttribute("x", 8);
      sub.setAttribute("y", 28);
      sub.setAttribute("class", "node-sub");
      const vTxt = val != null ? `V=${val.toFixed(2)}` : `d=${node.depth}`;
      const adv = advantages.get(nid);
      const aTxt = adv != null ? ` A=${adv >= 0 ? "+" : ""}${adv.toFixed(2)}` : "";
      sub.textContent = `${vTxt}${aTxt}`;
      g.appendChild(sub);

      if (node.diff) {
        const dot = document.createElementNS(NS, "circle");
        dot.setAttribute("cx", W - 9);
        dot.setAttribute("cy", 9);
        dot.setAttribute("r", 3.5);
        dot.setAttribute("fill", "#a371f7");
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
    const { nodes, children, values, advantages } = buildTreeState(state.events, state.cursor);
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

  function activateTab(name) {
    for (const b of document.querySelectorAll(".tab")) {
      b.classList.toggle("active", b.dataset.tab === name);
    }
    for (const p of document.querySelectorAll(".tab-panel")) {
      p.classList.toggle("active", p.id === `tab-${name}`);
    }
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
    const filtered = state.trees.filter((t) => {
      if (state.filter === "mixed") return t.mixed_branch_points > 0;
      if (state.filter === "solved") return t.any_solved;
      if (state.filter === "failed") return !t.any_solved;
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
    if (state.trees.length) {
      await selectTree(state.trees[0].tree_id);
    }
  }

  async function selectTree(treeId) {
    state.offlineMode = false;
    state.currentTreeId = treeId;
    state.selectedNodeId = null;
    state.diffCache.clear();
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

    renderTree(true);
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
      const { nodes, children } = buildTreeState(state.events, state.cursor);
      fitTree(layoutTree(nodes, children));
    });
  }

  async function init() {
    wireEvents();
    try {
      const data = await fetchJson("/api/runs");
      state.runs = data.runs || [];
      const sel = $("run-select");
      sel.innerHTML = state.runs
        .map((r) => `<option value="${esc(r.run_id)}">${esc(r.run_id)} (${r.trees_done ?? 0} trees)</option>`)
        .join("");
      if (state.runs.length) {
        await selectRun(state.runs[0].run_id);
      } else {
        setModeBadge("No Runs", "badge-muted");
      }
    } catch {
      setModeBadge("Offline", "badge-muted");
    }
  }

  init();
})();
