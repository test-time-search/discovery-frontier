(async function () {
  "use strict";

  const COLORS = { state: "#91a1b4", bootstrap: "#28838e", pool: "#2874ba", selected: "#cc711b", best: "#804cba", unknown: "#a2acb8" };
  const CURVE_COLORS = [COLORS.pool, COLORS.selected, COLORS.best, COLORS.bootstrap, "#ad555b", "#64748b"];
  const PHASES = { selection_input: "Selection input", attempt_final: "Final rollout archive" };
  const finite = value => typeof value === "number" && Number.isFinite(value);
  const text = value => value === null || value === undefined ? "Unavailable" : String(value);
  const format = value => finite(value) ? (Number.isInteger(value) ? String(value) : Number(value.toPrecision(7)).toString()) : text(value);
  // Presentation only: comparisons, ties and trajectories use the original numbers.
  function formatScore(value, display, raw = false) {
    if (!finite(value)) return text(value);
    if (!display || !Number.isInteger(display.decimals)) return String(value);
    const decimals = Math.max(0, Math.min(20, display.decimals));
    const scale = raw || !finite(display.scale) ? 1 : display.scale;
    return (value * scale).toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  }
  const bootstrap = node => /initial|bootstrap|problem_root|virtual/.test(String(node.role || ""));
  // A states-table observation is evidence even without a recorded insertion.
  const lineageOnly = node => !bootstrap(node) && node.state_evidenced !== true && node.inserted !== true;
  const nodeDepth = node => Array.isArray(node.historical_lineage_path) ? Math.max(0, node.historical_lineage_path.length - 1) : null;
  const orderedRollouts = run => [...new Set((run.snapshots || []).map(row => row.rollout_id))].sort((a, b) => a - b);
  // Keep points visible after fitting a wide tree without changing its layout.
  const nodeRadius = scale => Math.max(3, Math.min(7, 3 * scale)) / scale;
  const displayPosition = (node, stretch = 1) => ({ x: finite(node.x) ? node.x * 42 : 0, y: finite(node.y) ? node.y * 75 * stretch : 0 });
  function verticalStretch(nodes, width, height) {
    if (!nodes.length) return 1;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const node of nodes) {
      const point = displayPosition(node);
      minX = Math.min(minX, point.x); maxX = Math.max(maxX, point.x);
      minY = Math.min(minY, point.y); maxY = Math.max(maxY, point.y);
    }
    if (maxY === minY) return 1;
    const horizontalFit = Math.max(1, width - 85) / Math.max(maxX - minX, 120);
    const verticalFit = Math.max(1, height - 85) / Math.max(maxY - minY, 130);
    // Expand depth only when horizontal history forces the uniform fit to
    // flatten it. Compact trees keep their original presentation geometry.
    return horizontalFit < Math.min(verticalFit, 2.5) ? Math.max(1, verticalFit / horizontalFit) : 1;
  }

  function bestStateIds(run, rollout) {
    return new Set(rollout ? rollout.best_state_ids || [] : []);
  }

  function selectionIncumbent(run, rolloutId) {
    const facts = run._frontier || {};
    if (rolloutId === 0) {
      const initial = (facts.events || []).find(event => event.kind === "baseline" && event.rollout_id < 0);
      const performance = (facts.performance_events || []).find(event => event.kind === "baseline" && event.rollout_id < 0);
      return { best_so_far: performance ? performance.value : null,
        admitted_best_so_far: initial ? initial.value : null,
        best_state_ids: initial ? initial.tied_state_ids || [] : [],
        best_child_ids: initial ? initial.tied_child_ids || [] : [],
        representative_state_id: initial ? initial.representative_state_id : null,
        representative_child_id: initial ? initial.representative_child_id : null,
        representative_status: initial ? initial.representative_status : "unavailable",
        locations_complete: initial ? initial.locations_complete : false };
    }
    return (facts.rollouts || []).find(row => row.rollout_id === rolloutId - 1)
      || { best_so_far: null, best_state_ids: [], best_child_ids: [] };
  }

  function offspringEntries(run, parentId, rolloutId, phase) {
    const lastEvaluated = phase === "selection_input" ? rolloutId - 1 : rolloutId;
    if (run._offspring_index) return (run._offspring_index[parentId] || []).filter(entry => entry[0] <= lastEvaluated);
    return (run.offspring || []).filter(child => child.parent_state_id === parentId && child.rollout_id <= lastEvaluated).sort((a, b) => a.rollout_id - b.rollout_id || String(a.child_attempt_id).localeCompare(String(b.child_attempt_id)));
  }

  // Frontier classification is shared Python evidence. This function only
  // projects the admitted representative's events onto real edges and arrows.
  const edgeKey = (parent, child) => JSON.stringify([parent, child]);
  function bestTrajectory(run, snapshot, byId, available) {
    const last = snapshot ? snapshot.rollout_id - (snapshot.phase === "selection_input" ? 1 : 0) : -1;
    const facts = run._frontier || { events: [], rollouts: [] };
    const nodeIds = new Set(), edgeKeys = new Set(), coBestIds = new Set();
    const transitions = [], events = [];
    let gaps = 0, previousRollout = -1;
    const located = ids => (ids || []).filter(id => byId.has(id) && available(byId.get(id)));
    function path(id) {
      return byId.get(id).historical_lineage_path || [];
    }
    function segment(ids) {
      for (const id of ids) if (byId.has(id) && available(byId.get(id))) nodeIds.add(id);
      for (let i = 1; i < ids.length; i++) {
        const child = byId.get(ids[i]), parent = byId.get(ids[i - 1]);
        if (child && parent && available(child) && available(parent) && child.parent_state_id === parent.state_id) edgeKeys.add(edgeKey(parent.state_id, child.state_id));
      }
    }
    for (const fact of facts.events || []) {
      if (fact.rollout_id > last) continue;
      const ids = located(fact.state_ids), previousIds = located(fact.previous_state_ids);
      const unlocated = fact.locations_complete !== true || ids.length !== (fact.state_ids || []).length;
      if (fact.kind === "baseline" || fact.kind === "first_observed") {
        for (const id of ids) segment(path(id));
      } else {
        for (const id of ids) nodeIds.add(id);
        if (fact.transition === "continuation") {
          for (const id of ids) {
            const lineage = path(id);
            const start = lineage.reduce((latest, ancestor, index) => previousIds.includes(ancestor) ? index : latest, -1);
            if (start >= 0) segment(lineage.slice(start));
          }
        }
        if (fact.transition === "branch_switch" && previousIds.length === 1 && ids.length === 1
            && fact.previous_locations_complete === true && !unlocated) {
          transitions.push({ from: previousIds[0], to: ids[0], rollout_id: fact.rollout_id,
            previous_rollout_id: previousRollout, kind: "best_transition" });
        }
      }
      if (unlocated) gaps++;
      events.push({ ...fact, unlocated });
      previousRollout = fact.rollout_id;
    }
    const current = (facts.rollouts || []).find(row => row.rollout_id === last);
    const initial = last < 0 ? (facts.events || []).find(event => event.kind === "baseline") : null;
    for (const id of located(current ? current.best_state_ids : initial ? initial.tied_state_ids : [])) coBestIds.add(id);
    const beforeFirst = Boolean(snapshot && snapshot.rollout_id === 0 && snapshot.phase === "selection_input"
      && (facts.rollouts || []).some(row => row.rollout_id === 0));
    const statistics = {};
    for (const key of ["strict_improvement_count", "branch_switch_count"]) {
      statistics[key] = current && finite(current[key]) ? current[key] : beforeFirst ? 0 : null;
    }
    return { nodeIds, edgeKeys, coBestIds, transitions, events, gaps, statistics };
  }

  function trajectoryStatus(trail, showLinks = true) {
    const stats = trail.statistics || {};
    return `${text(stats.strict_improvement_count)} admitted improvements · ${text(stats.branch_switch_count)} branch switches · ${showLinks ? trail.transitions.length : 0} dashed links drawn. Dashed links join representative updates; ties keep the path fixed. Stars include admitted ties. Score panels include all valid attempts.${trail.gaps ? " Some representative locations are unavailable; their gaps are not linked." : ""}`;
  }

  function computeView(run, snapshot, options) {
    const nodes = run.nodes || [];
    const byId = new Map(nodes.map(node => [node.state_id, node]));
    const rolloutId = snapshot ? snapshot.rollout_id : -1;
    const rollout = (run.rollouts || []).find(row => row.rollout_id === rolloutId);
    const selected = new Set(snapshot ? snapshot.selected_ids || [] : []);
    const pool = new Set(snapshot ? snapshot.pool_ids || [] : []);
    const retained = new Set(snapshot ? snapshot.node_ids || [] : []);
    const historicalKnown = new Set(snapshot ? snapshot.historical_node_ids || [] : []);
    const beforeEvaluation = snapshot && snapshot.phase === "selection_input";
    const availableAtSnapshot = node => historicalKnown.has(node.state_id) || retained.has(node.state_id) || (finite(node.first_seen_rollout) && (node.first_seen_rollout < rolloutId || (!beforeEvaluation && node.first_seen_rollout === rolloutId)));
    const eligible = new Set(retained);
    if (options.history) {
      for (const node of nodes) {
        if (historicalKnown.has(node.state_id) || (availableAtSnapshot(node) && (node.state_evidenced === true || node.inserted === true || bootstrap(node)))) eligible.add(node.state_id);
      }
    }
    const incumbent = beforeEvaluation ? selectionIncumbent(run, rolloutId)
      : ((run._frontier || {}).rollouts || []).find(row => row.rollout_id === rolloutId) || null;
    const best = bestStateIds(run, incumbent);
    const bestParentFallback = Boolean(incumbent && finite(incumbent.admitted_best_so_far) && incumbent.representative_status !== "available");
    const availableBest = new Set();
    let deferredBest = false;
    for (const id of best) {
      const node = byId.get(id);
      if (!node) continue;
      if (availableAtSnapshot(node)) availableBest.add(id);
      else {
        deferredBest = true;
        for (const ancestor of node.historical_lineage_path || []) {
          if (byId.has(ancestor) && availableAtSnapshot(byId.get(ancestor))) availableBest.add(ancestor);
        }
      }
    }
    const trajectory = bestTrajectory(run, snapshot, byId, availableAtSnapshot);
    const required = new Set([...pool, ...selected, ...availableBest, ...trajectory.nodeIds, ...trajectory.coBestIds]);
    if (options.focusId && byId.has(options.focusId)) {
      const focus = byId.get(options.focusId);
      if (availableAtSnapshot(focus)) required.add(focus.state_id);
    }
    function includePath(id, destination) {
      const node = byId.get(id);
      if (!node) return;
      destination.add(id);
      for (const ancestor of node.historical_lineage_path || []) if (byId.has(ancestor)) destination.add(ancestor);
    }
    const bestPath = new Set();
    for (const id of availableBest) includePath(id, bestPath);
    for (const id of [...required]) includePath(id, required);
    for (const id of required) eligible.add(id);
    if (options.ancestors) for (const id of [...eligible]) includePath(id, eligible);
    const eligibleNodes = nodes.filter(node => eligible.has(node.state_id));
    const background = eligibleNodes.filter(node => !required.has(node.state_id) && (nodeDepth(node) === null || nodeDepth(node) <= options.depth));
    const limit = Math.max(0, Number(options.limit) || 0);
    const displayed = new Set(required);
    function sampleBackground(candidates, budget) {
      if (budget <= 0) return 0;
      // Visit interval midpoints breadth first. Every budget takes a prefix
      // of the same spread-out order, so expansion keeps all visible nodes.
      const intervals = [[0, candidates.length]];
      let count = 0;
      for (let next = 0; next < intervals.length && count < budget; next++) {
        const [start, end] = intervals[next];
        if (start >= end) continue;
        const middle = Math.floor((start + end) / 2);
        displayed.add(candidates[middle].state_id);
        count++;
        if (start < middle) intervals.push([start, middle]);
        if (middle + 1 < end) intervals.push([middle + 1, end]);
      }
      return count;
    }
    // Extra history never replaces the current archive's sampled background.
    const archiveCount = sampleBackground(background.filter(node => retained.has(node.state_id)), limit);
    sampleBackground(background.filter(node => !retained.has(node.state_id)), limit - archiveCount);
    // Keep real ancestry of every visible point.  The budget applies to
    // background expansion, never to selected/best/search ancestry.
    if (options.ancestors) for (const id of [...displayed]) includePath(id, displayed);
    const visible = eligibleNodes.filter(node => displayed.has(node.state_id));
    const visibleIds = new Set(visible.map(node => node.state_id));
    const edges = (run.edges || []).filter(edge => visibleIds.has(edge.parent_state_id) && visibleIds.has(edge.child_state_id) && (!finite(edge.rollout_id) || edge.rollout_id <= rolloutId)).map(edge => ({ ...edge, lineageOnly: Boolean(edge.kind && edge.kind !== "generation") }));
    // Lineage-only/bootstrap links are explicit node parent facts, not
    // invented generated-state events.  They are drawn as dashed ancestry.
    const edgeKeys = new Set(edges.map(edge => JSON.stringify([edge.parent_state_id, edge.child_state_id])));
    const ancestryEdges = [];
    for (const node of visible) {
      if (node.parent_state_id && visibleIds.has(node.parent_state_id) && !edgeKeys.has(JSON.stringify([node.parent_state_id, node.state_id]))) {
        ancestryEdges.push({ parent_state_id: node.parent_state_id, child_state_id: node.state_id, lineageOnly: true });
      }
    }
    return { nodes: visible, edges: [...edges, ...ancestryEdges], byId, focusId: visibleIds.has(options.focusId) ? options.focusId : null, selected, pool, retained, bestPath, trajectory, deferredBest, bestParentFallback, eligibleCount: eligibleNodes.length, foldedCount: eligibleNodes.length - visible.length, rollout, incumbent };
  }

  function comparisonForRun(bundle, run) {
    const comparison = bundle.comparison || { eligible: false, reason: "Comparison evidence for shared rollouts is unavailable" };
    if (Array.isArray(comparison.groups)) {
      return comparison.groups.find(group => (group.run_ids || []).includes(run.run_id)) || { eligible: false, reason: "No comparable same-task group for this run" };
    }
    return comparison;
  }

  function initialViewForRun(run, requested) {
    if (!requested || !orderedRollouts(run).includes(requested.rollout_id)) return null;
    const snapshot = (run.snapshots || []).find(row => row.rollout_id === requested.rollout_id && row.phase === requested.phase);
    return snapshot ? { rollout_id: snapshot.rollout_id, phase: snapshot.phase } : null;
  }

  function catalogModelOptions(catalog) {
    const entries = catalog.runs || [];
    const models = new Map((catalog.models || []).map(model => [model.id, model.label]));
    for (const run of entries) if (!models.has(run.model_id)) models.set(run.model_id, run.model_label || run.model_id);
    const available = new Set(entries.map(run => run.model_id));
    return [...models].map(([id, label]) => ({ id, label, available: available.has(id) }));
  }

  function catalogRunOptions(catalog, taskId, currentRunId, modelId = null) {
    const entries = catalog.runs || [];
    const candidates = entries.filter(run => run.task_id === taskId && (modelId === null || run.model_id === modelId));
    const current = entries.find(run => run.run_id === currentRunId);
    const selected = candidates.find(run => run.run_id === currentRunId)
      || (current && candidates.find(run => run.method === current.method && run.replicate === current.replicate))
      || (current && candidates.find(run => run.method === current.method))
      || (current && candidates.find(run => run.replicate === current.replicate))
      || candidates[0];
    return { runs: candidates, selectedRunId: selected ? selected.run_id : null };
  }

  function keyboardRolloutStep(event) {
    if (event.defaultPrevented || event.isComposing || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return 0;
    const target = event.target;
    if (target && (target.isContentEditable || (typeof target.closest === "function" && target.closest("input, select, textarea")))) return 0;
    return event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0;
  }

  function nodeObservation(node, snapshot) {
    const observation = snapshot ? (snapshot.state_observations || []).find(row => row.state_id === node.state_id) : null;
    if (!observation) return node;
    const result = { ...node };
    for (const key of ["raw_score", "state_value", "program_id", "code_hash", "construction_hash", "construction_length", "evidence_refs"]) {
      if (Object.prototype.hasOwnProperty.call(observation, key)) result[key] = observation[key];
    }
    return result;
  }

  function createChunkStore(readText, limit) {
    const cache = new Map();
    let parses = 0;
    return {
      get(id) {
        if (cache.has(id)) {
          const value = cache.get(id); cache.delete(id); cache.set(id, value); return value;
        }
        const value = JSON.parse(readText(id)); parses++;
        cache.set(id, value);
        while (cache.size > limit) cache.delete(cache.keys().next().value);
        return value;
      },
      cachedIds() { return [...cache.keys()]; },
      parseCount() { return parses; }
    };
  }

  function snapshotWithDetails(run, snapshot, chunk) {
    if (!snapshot) return snapshot;
    const result = { ...snapshot, ...chunk.shared_snapshot || {}, ...(chunk.snapshots || {})[snapshot.phase] || {} };
    const candidatePhase = snapshot.candidate_details_phase;
    if (candidatePhase && candidatePhase !== snapshot.phase) {
      const source = run._detail_chunks ? { ...chunk.shared_snapshot || {}, ...(chunk.snapshots || {})[candidatePhase] || {} } : (run.snapshots || []).find(row => row.rollout_id === snapshot.rollout_id && row.phase === candidatePhase) || {};
      result.candidate_details = source.candidate_details || [];
    }
    return result;
  }

  // Pure presentation projections are exported for small offline tests.
  if (typeof module !== "undefined" && module.exports) module.exports = { computeView, bestTrajectory, trajectoryStatus, bestStateIds, selectionIncumbent, offspringEntries, comparisonForRun, initialViewForRun, catalogModelOptions, catalogRunOptions, keyboardRolloutStep, nodeObservation, nodeRadius, lineageOnly, displayPosition, verticalStretch, createChunkStore, snapshotWithDetails, orderedRollouts, format, formatScore };
  if (typeof document === "undefined") return;

  const $ = id => document.getElementById(id);
  function element(tag, content, className) {
    const node = document.createElement(tag);
    if (content !== undefined) node.textContent = text(content);
    if (className) node.className = className;
    return node;
  }
  function clear(id) { const node = typeof id === "string" ? $(id) : id; node.replaceChildren(); return node; }
  function badge(content, kind) { return element("span", content, "badge " + (kind || "")); }
  function facts(values, scoreKeys = []) {
    const list = element("dl", undefined, "facts");
    for (const [key, value] of Object.entries(values)) {
      const isScore = scoreKeys.includes(key);
      const item = element("dd", isScore ? formatScore(value, state.run._score_display, true)
        : typeof value === "object" && value !== null ? JSON.stringify(value) : format(value));
      if (isScore && finite(value)) item.title = "Raw score: " + String(value);
      list.append(element("dt", key), item);
    }
    return list;
  }
  function loadFailure(error, retry) {
    const box = element("div", undefined, "notice");
    box.append(element("p", "Details unavailable: " + error.message));
    const button = element("button", "Retry", "secondary");
    button.addEventListener("click", retry, {once:true});
    box.append(button);
    return box;
  }

  function rawDetails(title, value) {
    const details = element("details", undefined, "raw");
    details.append(element("summary", title));
    function appendValue() {
      const placeholder = element("p", "Loading details…", "muted");
      details.append(placeholder);
      const show = data => placeholder.replaceWith(element("pre", data == null ? "Unavailable" : JSON.stringify(data, null, 2)));
      const fail = error => {
        const notice = loadFailure(error, () => { notice.remove(); appendValue(); });
        placeholder.replaceWith(notice);
      };
      try {
        const resolved = typeof value === "function" ? value() : value;
        if (resolved && typeof resolved.then === "function") resolved.then(show, fail);
        else show(resolved);
      } catch (error) { fail(error); }
    }
    if (typeof value !== "function") appendValue();
    else details.addEventListener("toggle", () => { if (details.open && details.childElementCount === 1) appendValue(); });
    return details;
  }
  function option(select, value, label) { const node = element("option", label); node.value = String(value); select.append(node); return node; }

  let bundle;
  try {
    bundle = JSON.parse($("search-tree-bundle").textContent);
    if (bundle.schema_version === "search_tree_static_v1") {
      $("bundle-status").textContent = "Loading tree structure…";
      bundle = await SearchTreeStatic.readStructure(bundle.structure);
    }
  }
  catch (error) { $("bundle-status").textContent = "Unable to read data: " + error.message; return; }
  const runs = bundle.runs || [];
  let viewerCatalog = null;
  try {
    const catalogElement = $("search-tree-viewer-catalog");
    if (catalogElement) {
      const catalog = JSON.parse(catalogElement.textContent);
      if (catalog.schema_version !== "search_tree_viewer_catalog_v1" || runs.length !== 1
          || catalog.current_run_id !== runs[0].run_id
          || !Array.isArray(catalog.models) || !catalog.models.some(model => model.id === catalog.current_model_id)
          || !Array.isArray(catalog.runs) || !catalog.runs.some(run => run.run_id === catalog.current_run_id)) {
        throw new Error("Catalog does not match this run");
      }
      viewerCatalog = catalog;
    }
  } catch (error) { $("bundle-status").textContent = "Unable to read navigation: " + error.message; return; }
  const navigationEntries = viewerCatalog ? viewerCatalog.runs : runs.map(run => ({
    run_id: run.run_id,
    model_id: run.model_id || (run.task || {}).model || "unspecified",
    model_label: run.model_label || (run.task || {}).model || "Unspecified model",
    task_id: (run.task || {}).task_id || (run.task || {}).family || "unspecified",
    task_label: (run.task || {}).task_id || (run.task || {}).family || "Unspecified experiment",
    method: run.method, replicate: run.replicate,
    label: `${run.label || run.run_id} · ${run.method || "Unknown method"}`
  }));
  let requestedView = bundle.initial_view;
  if (viewerCatalog) {
    const params = new URLSearchParams(window.location.hash.slice(1));
    const rollout = params.get("rollout");
    const request = { rollout_id: rollout !== null && /^\d+$/.test(rollout) ? Number(rollout) : null, phase: params.get("phase") };
    if (initialViewForRun(runs[0], request)) requestedView = request;
  }
  const chunkStore = createChunkStore(id => {
    const script = $(id);
    if (!script) throw new Error("Missing detail data chunk " + id);
    return script.textContent;
  }, 3);
  function chunkFor(run, rolloutId) {
    const id = (run._detail_chunks || {})[String(rolloutId)];
    return id ? chunkStore.get(id) : {};
  }
  function detailedSnapshot(run, snapshot, read = rid => chunkFor(run, rid)) {
    return snapshotWithDetails(run, snapshot, snapshot ? read(snapshot.rollout_id) : {});
  }
  function detailedNode(run, node, snapshot, read = rid => chunkFor(run, rid)) {
    const nodeDetails = node._detail_rollout === undefined ? {} : (read(node._detail_rollout).nodes || {})[node.state_id] || {};
    return nodeObservation({ ...node, ...nodeDetails }, detailedSnapshot(run, snapshot, read));
  }
  function offspringRow(entry, read) {
    return Array.isArray(entry) ? (read(entry[0]).offspring || [])[entry[1]] : entry;
  }
  const state = { run: null, rolloutId: null, phase: "selection_input", snapshot: null, focusId: null, offspringPage: 0, view: null, transform: { x: 0, y: 0, scale: 1 }, verticalStretch: 1, canvasWidth: 0, canvasHeight: 0 };
  const canvas = $("tree-canvas");
  const ctx = canvas.getContext("2d");
  const availableRuns = viewerCatalog ? viewerCatalog.runs.length : runs.length;
  $("bundle-status").textContent = availableRuns + (availableRuns === 1 ? " run" : " runs") + (viewerCatalog ? " available" : "") + " · " + text(bundle.schema_version) + " · Offline";
  if (!runs.length) {
    $("canvas-empty").hidden = false;
    $("canvas-empty").textContent = "No runs to display. See the export availability notes.";
    $("run-context").append(rawDetails("Bundle", bundle));
    return;
  }

  function runContext() {
    const run = state.run;
    const task = run.task || {};
    clear("run-context").append(facts({ task: task.task_id || task.family, profile: task.profile, model: task.model, direction: task.direction, metric: task.metric, "score display": (run._score_display || {}).unit, coverage: run.coverage ? `${run.coverage.start}–${run.coverage.end} (${run.coverage.count})` : null }));
    const availability = clear("capabilities");
    availability.append(element("h3", "Evidence availability"));
    for (const [scope, value] of Object.entries(run.capabilities || {})) {
      const row = element("div", undefined, "availability-row");
      row.append(element("span", scope), document.createTextNode(" "), badge(value.status, ["eligible", "available", "verified_prefix"].includes(value.status) ? "good" : "unknown"));
      if (value.reasons && value.reasons.length) row.append(element("small", value.reasons.join(" · ")));
      availability.append(row);
    }
    availability.append(rawDetails("Run source and policy", { status: run.status, scope: run.scope, profile_id: run.profile_id, history_observation_policy: run.history_observation_policy, source: run.source }));
  }

  function populateExperiments(preferredTask = $("experiment-select").value) {
    const entries = navigationEntries.filter(run => run.model_id === $("model-select").value);
    const experiments = new Map(entries.map(run => [run.task_id, run.task_label]));
    const select = clear("experiment-select");
    for (const [id, label] of experiments) option(select, id, label);
    select.value = experiments.has(preferredTask) ? preferredTask : entries.length ? entries[0].task_id : "";
    populateRuns();
  }

  function populateRuns() {
    const currentRunId = state.run ? state.run.run_id : viewerCatalog ? viewerCatalog.current_run_id : runs[0].run_id;
    const options = catalogRunOptions({ runs: navigationEntries }, $("experiment-select").value, currentRunId, $("model-select").value);
    const select = clear("run-select");
    for (const run of options.runs) option(select, run.run_id, run.label);
    select.value = options.selectedRunId || "";
    if (!options.selectedRunId) return;
    if (options.selectedRunId !== currentRunId) navigateRun(options.selectedRunId);
    else if (!state.run) selectRun(currentRunId);
  }

  function navigateRun(id) {
    if (!viewerCatalog) { selectRun(id); return; }
    const target = viewerCatalog.runs.find(run => run.run_id === id);
    if (target && target.run_id !== viewerCatalog.current_run_id) {
      const destination = new URL(target.href, window.location.href);
      destination.hash = new URLSearchParams({ rollout: String(state.rolloutId), phase: state.phase || "attempt_final" }).toString();
      window.location.assign(destination.href);
    }
  }

  function selectRun(id) {
    state.run = runs.find(run => run.run_id === id);
    if (!state.run) return;
    state.focusId = null;
    state.offspringPage = 0;
    const ids = orderedRollouts(state.run);
    const select = clear("rollout-select");
    for (const value of ids) option(select, value, `Rollout ${value}`);
    const previous = state.rolloutId;
    const initialView = initialViewForRun(state.run, requestedView);
    state.rolloutId = ids.includes(previous) ? previous : initialView ? initialView.rollout_id : ids[0];
    if (!ids.includes(previous) && initialView) state.phase = initialView.phase;
    select.value = String(state.rolloutId);
    $("rollout-range").max = String(Math.max(0, ids.length - 1));
    const depths = (state.run.nodes || []).map(nodeDepth).filter(finite);
    $("depth-limit").max = String(depths.reduce((largest, value) => Math.max(largest, value), 0));
    $("depth-limit").value = $("depth-limit").max;
    $("node-search").value = "";
    $("search-result").textContent = "";
    runContext();
    updateSnapshot(true);
  }

  function updateSnapshot(fit) {
    const snapshots = (state.run.snapshots || []).filter(row => row.rollout_id === state.rolloutId);
    const phases = clear("phase-select");
    for (const row of snapshots) option(phases, row.phase, PHASES[row.phase] || row.phase);
    state.phase = snapshots.some(row => row.phase === state.phase) ? state.phase : snapshots.length ? snapshots[0].phase : null;
    phases.value = state.phase || "";
    state.snapshot = snapshots.find(row => row.phase === state.phase) || null;
    const historicalDepth = state.snapshot && (state.snapshot.historical_metrics || {}).max_depth;
    if (finite(historicalDepth)) {
      const depth = $("depth-limit"), wasMaximum = depth.value === depth.max;
      depth.max = String(historicalDepth);
      if (wasMaximum) depth.value = depth.max;
    }
    const ids = orderedRollouts(state.run);
    const index = ids.indexOf(state.rolloutId);
    $("rollout-range").value = String(Math.max(0, index));
    $("previous-rollout").disabled = index <= 0;
    $("next-rollout").disabled = index < 0 || index >= ids.length - 1;
    $("rollout-select").value = String(state.rolloutId);
    updateView(fit);
  }

  function updateView(fit) {
    state.view = computeView(state.run, state.snapshot, {
      history: $("layer-history").checked, ancestors: $("layer-ancestors").checked,
      focusId: state.focusId, limit: Number($("node-limit").value), depth: Number($("depth-limit").value)
    });
    if (state.focusId !== state.view.focusId) {
      state.focusId = state.view.focusId;
      state.offspringPage = 0;
      $("search-result").textContent = "";
    }
    $("node-tooltip").hidden = true;
    $("depth-caption").textContent = `Background depth ≤ ${$("depth-limit").value}; pool, selected, best, and focused paths remain visible`;
    const membershipUnavailable = state.snapshot && state.snapshot.status === "unavailable";
    $("snapshot-label").textContent = `Rollout ${text(state.rolloutId)} · ${PHASES[state.phase] || text(state.phase)}${membershipUnavailable ? " · Archive membership evidence unavailable" : ""}`;
    $("display-count").textContent = `Showing ${state.view.nodes.length} / ${state.view.eligibleCount} nodes · ${state.view.foldedCount} folded · ${$("layer-history").checked ? "Including state history" : membershipUnavailable ? "Known selected lineages only" : "Current snapshot and lineage paths"}`;
    const trail = state.view.trajectory;
    $("trajectory-status").textContent = trajectoryStatus(trail, $("layer-best").checked);
    $("canvas-empty").hidden = state.view.nodes.length > 0;
    $("canvas-empty").textContent = state.snapshot ? "No displayable states in this snapshot; see rollout records for offspring and evidence status." : "This rollout has no snapshot for this phase. Missing evidence does not imply an empty tree.";
    renderMetrics();
    renderRolloutFacts();
    renderComparison();
    renderDetails();
    resizeCanvas();
    if (fit) fitTree(); else draw();
  }

  function renderMetrics() {
    const row = state.view.rollout || {};
    const snapshotMetrics = state.snapshot ? state.snapshot.metrics || {} : {};
    const beforeEvaluation = state.phase === "selection_input";
    const historicalMetrics = beforeEvaluation ? (state.snapshot || {}).historical_metrics || {} : row.tree || {};
    const strip = clear("metric-strip");
    const display = state.run._score_display;
    const scoreLabel = display && display.scale !== 1 ? `score (mean × ${display.scale})` : "raw score";
    for (const [label, value, isScore] of [[`Rollout best ${scoreLabel}`, beforeEvaluation ? "Not evaluated" : row.raw_best, true], [beforeEvaluation ? `Best before selection${display && display.scale !== 1 ? ` (mean × ${display.scale})` : ""}` : `Best-so-far ${scoreLabel}`, beforeEvaluation ? (state.view.incumbent || {}).best_so_far : row.best_so_far, true], ["Selected parents", (row.counts || {}).selected], [beforeEvaluation ? "Evaluated offspring" : "Offspring", beforeEvaluation ? 0 : (row.counts || {}).offspring], ["Archived nodes", snapshotMetrics.archive_node_count], ["Historical maximum depth", historicalMetrics.max_depth]]) {
      const formatted = isScore ? formatScore(value, display) : format(value);
      const card = element("div", undefined, "metric" + (isScore && finite(value) && formatted.length > 12 ? " long-score" : ""));
      const number = element("div", formatted, "metric-value");
      if (isScore && finite(value)) number.title = "Raw score: " + String(value);
      card.append(element("div", label, "metric-label"), number);
      strip.append(card);
    }
  }

  function renderRolloutFacts() {
    const panel = clear("rollout-facts");
    const row = state.view.rollout;
    if (!row) { panel.append(element("p", "Rollout statistics unavailable", "empty")); return; }
    const run = state.run, snapshot = state.snapshot;
    const load = project => () => run._web_parts
      ? SearchTreeStatic.context(run, row.rollout_id).then(project)
      : project(chunkFor(run, row.rollout_id));
    if (state.phase === "selection_input") {
      panel.append(element("p", "Before offspring evaluation. Switch to Final rollout archive to inspect this rollout's outcomes.", "notice"));
      panel.append(facts({ "Selected parents": (row.counts || {}).selected, "Candidate pool": state.view.pool.size,
        "Known / unknown pairs": `${text((row.pairs || {}).known_pair_count)} / ${text((row.pairs || {}).unknown_pair_count)}`,
        "Mean pair distance": (row.pairs || {}).mean_distance }));
      panel.append(rawDetails("Selected-parent pair metrics", row.pairs), rawDetails("Selection method parameters", row.method_parameters),
        rawDetails("Initial baseline evidence", state.rolloutId === 0 ? state.run.initial_baseline : null),
        rawDetails("Snapshot metrics and selection details", load(chunk => {
          const current = snapshotWithDetails(run, snapshot, chunk);
          return current ? { metrics: current.metrics, historical_metrics: current.historical_metrics, selection_details: current.selection_details } : null;
        })));
      return;
    }
    panel.append(facts({ "Completed / infra": `${text((row.counts || {}).completed)} / ${text((row.counts || {}).infra)}`, "Finite sampler rewards": (row.counts || {}).finite_reward, "Inserted / retained / rejected": `${text((row.counts || {}).inserted)} / ${text((row.counts || {}).retained)} / ${text((row.counts || {}).rejected)}`, "Known / unknown pairs": `${text((row.pairs || {}).known_pair_count)} / ${text((row.pairs || {}).unknown_pair_count)}`, "Mean pair distance": (row.pairs || {}).mean_distance, "Breakthrough gain": row.breakthrough_gain }));
    panel.append(rawDetails("Precomputed tree and pair metrics", { tree: row.tree, pairs: row.pairs }),
      rawDetails("Quality / allocation / retention details", load(chunk => ({ quality_composition: row.quality_composition,
        selection_comparison: row.selection_comparison, retention_counts: row.retention_counts, method_details: {...row, ...chunk.rollout}.method_details }))),
      rawDetails("Method parameters and PUCT lineage decisions", load(chunk => ({ method_parameters: row.method_parameters, puct_decisions: {...row, ...chunk.rollout}.puct_decisions }))),
      rawDetails("Parent bundles and observation policy", load(chunk => ({ history_observation_policy: run.history_observation_policy, bundles: {...row, ...chunk.rollout}.bundles }))),
      rawDetails("Snapshot metrics and selection details", load(chunk => {
        const current = snapshotWithDetails(run, snapshot, chunk);
        return current ? { metrics: current.metrics, selection_details: current.selection_details } : null;
      })));
  }

  function renderComparison() {
    const panel = clear("comparison-panel");
    if (runs.length === 1) {
      panel.append(element("p", "Compare runs from the Search Tree index.", "muted"));
      return;
    }
    const comparison = comparisonForRun(bundle, state.run);
    if (comparison.eligible !== true) {
      panel.append(element("p", comparison.reason || "Task, profile, direction, or shared rollouts failed the compatibility checks.", "warning-box"));
      return;
    }
    const compared = runs.filter(run => (comparison.run_ids || []).includes(run.run_id));
    panel.append(element("p", `Shared rollouts ${text(comparison.common_start)}–${text(comparison.common_end)} · ${text((state.run.task || {}).direction)} · ${text((state.run._score_display || {}).unit || "raw_score")}`, "comparison-note"));
    const table = element("table");
    const header = element("tr");
    for (const label of ["Run / method", "Best at shared endpoint"]) header.append(element("th", label));
    const head = element("thead"); head.append(header); table.append(head);
    const body = element("tbody");
    for (const [index, run] of compared.entries()) {
      const endpoint = (run.rollouts || []).find(row => row.rollout_id === comparison.common_end);
      const tr = element("tr");
      const name = element("td");
      const swatch = element("span", "● ");
      swatch.style.color = CURVE_COLORS[index % CURVE_COLORS.length];
      name.append(swatch, document.createTextNode(`${run.label || run.run_id} · ${run.method}`));
      tr.append(name, element("td", endpoint ? formatScore(endpoint.best_so_far, run._score_display) : "Unavailable", "numeric"));
      body.append(tr);
    }
    table.append(body); panel.append(table);
    const chart = element("canvas", undefined, "comparison-chart");
    chart.setAttribute("aria-label", "Precomputed best-so-far raw score over shared rollouts");
    panel.append(chart, element("p", "Recorded best-so-far values over shared rollouts; missing rollouts are not interpolated.", "caption"));
    requestAnimationFrame(() => drawComparison(chart, compared, comparison));
  }

  function drawComparison(chart, compared, comparison) {
    const width = chart.clientWidth || 280, height = 125, dpr = Math.min(window.devicePixelRatio || 1, 2);
    chart.width = Math.round(width * dpr); chart.height = Math.round(height * dpr);
    const c = chart.getContext("2d"); c.scale(dpr, dpr);
    const curves = compared.map(run => (run.rollouts || []).filter(row => row.rollout_id >= comparison.common_start && row.rollout_id <= comparison.common_end).sort((a, b) => a.rollout_id - b.rollout_id));
    const values = curves.flat().map(row => row.best_so_far).filter(finite);
    if (!values.length) { c.fillStyle = COLORS.state; c.fillText("Finite raw score unavailable", 15, 55); return; }
    const min = values.reduce((a, b) => Math.min(a, b), Infinity), max = values.reduce((a, b) => Math.max(a, b), -Infinity), span = max - min || Math.max(Math.abs(min) * 0.02, 1);
    c.font = "10px system-ui";
    const maxLabel = formatScore(max, state.run._score_display), minLabel = formatScore(min, state.run._score_display);
    const left = Math.min(width * .55, Math.max(55, c.measureText(maxLabel).width + 8, c.measureText(minLabel).width + 8)), right = width - 12, top = 10, bottom = 99;
    const x = value => left + (value - comparison.common_start) / Math.max(1, comparison.common_end - comparison.common_start) * (right - left);
    const y = value => bottom - (value - min) / span * (bottom - top);
    c.font = "10px system-ui"; c.fillStyle = "#617083"; c.fillText(maxLabel, 0, top + 5); c.fillText(minLabel, 0, bottom + 3);
    c.fillText(String(comparison.common_start), left, 119); c.fillText(String(comparison.common_end), right - 15, 119);
    c.strokeStyle = "#dce3eb"; c.beginPath(); c.moveTo(left, top); c.lineTo(left, bottom); c.lineTo(right, bottom); c.stroke();
    curves.forEach((rows, index) => {
      c.strokeStyle = CURVE_COLORS[index % CURVE_COLORS.length]; c.lineWidth = 1.8; c.beginPath();
      let previous = null;
      for (const row of rows) {
        if (!finite(row.best_so_far)) { previous = null; continue; }
        if (previous === null || row.rollout_id !== previous + 1) c.moveTo(x(row.rollout_id), y(row.best_so_far)); else c.lineTo(x(row.rollout_id), y(row.best_so_far));
        previous = row.rollout_id;
      }
      c.stroke();
    });
  }

  function chooseNode(id, center) {
    if (!state.view.byId.has(id)) return;
    const node = state.view.byId.get(id);
    if (state.phase === "selection_input" && !state.view.retained.has(id) && node.first_seen_rollout === state.rolloutId) state.phase = "attempt_final";
    state.focusId = id; state.offspringPage = 0;
    updateSnapshot(false);
    if (center) focusNodes([id]);
  }

  function nodeButton(id) {
    const node = element("button", id, "node-link" + (id === state.focusId ? " active" : ""));
    node.addEventListener("click", () => chooseNode(id, true));
    return node;
  }

  let detailRequest = 0;
  const offspringPageSize = 12;
  async function renderDetails() {
    const request = ++detailRequest;
    const panel = clear("node-details");
    const base = state.view.nodes.find(node => node.state_id === state.focusId);
    if (!base) { panel.append(element("p", "Click a tree node to inspect ancestors, offspring, and V2 references.", "muted")); return; }
    const run = state.run;
    const children = offspringEntries(run, base.state_id, state.rolloutId, state.phase);
    const pages = Math.max(1, Math.ceil(children.length / offspringPageSize));
    state.offspringPage = Math.min(state.offspringPage, pages - 1);
    const start = state.offspringPage * offspringPageSize;
    const page = children.slice(start, start + offspringPageSize);
    let read = rid => chunkFor(run, rid);
    if (run._web_parts) {
      panel.append(element("p", "Loading node details…", "muted"));
      try { read = await SearchTreeStatic.nodeChunks(run, state.rolloutId, base, page); }
      catch (error) {
        if (request === detailRequest) panel.replaceChildren(loadFailure(error, renderDetails));
        return;
      }
      if (request !== detailRequest) return;
      panel.replaceChildren();
    }
    const node = detailedNode(run, base, state.snapshot, read);
    panel.append(element("div", node.state_id, "node-name"), badge(node.role || "unknown", lineageOnly(node) ? "unknown" : "good"));
    if (state.view.selected.has(node.state_id)) panel.append(badge("selected"));
    if (state.view.retained.has(node.state_id)) panel.append(badge("Current snapshot"));
    if (lineageOnly(node)) panel.append(element("p", "Lineage evidence only; this does not count as a generated or inserted state.", "notice"));
    panel.append(facts({ "parent state": node.parent_state_id, "program ID": node.program_id, "first seen rollout": node.first_seen_rollout, "raw_score": node.raw_score, "state.value": node.state_value, "construction length": node.construction_length, "code hash": node.code_hash, "construction hash": node.construction_hash }, ["raw_score"]));
    panel.append(element("h3", "Historical ancestor path"));
    const ancestors = element("div", undefined, "ancestor-list");
    if (!(node.historical_lineage_path || []).length) ancestors.append(element("p", "Unavailable: no historical path evidence", "muted"));
    for (const id of node.historical_lineage_path || []) ancestors.append(state.view.byId.has(id) ? nodeButton(id) : element("div", id + " · Unavailable", "muted"));
    panel.append(ancestors);
    const snapshot = detailedSnapshot(run, state.snapshot, read);
    const details = snapshot ? (snapshot.selection_details || []).filter(row => row.state_id === node.state_id) : [];
    const candidate = snapshot ? (snapshot.candidate_details || []).find(row => row.state_id === node.state_id) : null;
    const decisions = (read(state.rolloutId).rollout || {}).puct_decisions || (state.view.rollout || {}).puct_decisions || [];
    const decision = decisions.find(row => row.candidate_state_id === node.state_id);
    const observation = snapshot ? (snapshot.state_observations || []).find(row => row.state_id === node.state_id) : null;
    panel.append(rawDetails("Rollout candidate quality / PUCT fields", candidate), rawDetails("Raw rollout selection fields", details.length ? details : null), rawDetails("PUCT lineage decision", decision));
    if (state.phase !== "selection_input") panel.append(rawDetails("First recorded state facts", node.state_fact));
    panel.append(rawDetails("Current snapshot observations", observation ? { ...observation, snapshot_evidence_ref: snapshot.state_observation_evidence_ref } : { status: "No separate observation for this phase; showing recorded state facts." }), rawDetails("V2 evidence references", node.evidence_refs));
    panel.append(element("h3", "Code and prompts"), element("p", "Full text is not included in this bundle; hashes and V2 references are shown above.", "muted"));
    panel.append(element("h3", `Offspring attempts · ${children.length}`), element("p", state.phase === "selection_input" ? "Completed earlier rollouts only; this rollout has not been evaluated at selection input." : "Recorded attempts up to this rollout, including results that did not become states.", "caption"));
    if (!children.length) { panel.append(element("p", "No offspring in the available records.", "empty")); return; }
    const pager = element("div", undefined, "pagination");
    const previous = element("button", "Previous"), next = element("button", "Next");
    previous.disabled = state.offspringPage === 0; next.disabled = state.offspringPage + 1 >= pages;
    previous.addEventListener("click", () => { state.offspringPage--; renderDetails(); });
    next.addEventListener("click", () => { state.offspringPage++; renderDetails(); });
    pager.append(previous, element("span", `${state.offspringPage + 1} / ${pages}`, "muted"), next); panel.append(pager);
    for (const entry of page) {
      const child = offspringRow(entry, read);
      const card = element("details", undefined, "offspring-card");
      card.append(element("summary", `r${child.rollout_id} · ${text(child.classification)} · ${text(child.child_attempt_id)}`));
      card.append(facts({ "child state": child.child_state_id, "raw_score": child.raw_score, "sampler reward": child.sampler_reward, "recorded training reward": child.train_reward_observation, "correctness": child.correctness, "evaluation completed": child.evaluation_completed, "infra excluded": child.infra_excluded }, ["raw_score"]));
      if (child.child_state_id && state.view.byId.has(child.child_state_id)) card.append(nodeButton(child.child_state_id));
      card.append(rawDetails("Sampler update", child.child_outcome_sampler_update), rawDetails("V2 references", child.evidence_refs));
      panel.append(card);
    }
  }

  function position(node) { return displayPosition(node, state.verticalStretch); }
  function resizeCanvas() {
    const rect = canvas.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
    const changed = state.canvasWidth !== rect.width || state.canvasHeight !== rect.height;
    state.canvasWidth = rect.width; state.canvasHeight = rect.height;
    const width = Math.round(rect.width * dpr), height = Math.round(rect.height * dpr);
    if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
    return changed;
  }
  function focusNodes(ids) {
    const points = ids.map(id => state.view.byId.get(id)).filter(Boolean).map(position);
    if (!points.length) return;
    const xs = points.map(point => point.x), ys = points.map(point => point.y);
    const minX = xs.reduce((a, b) => Math.min(a, b), Infinity), maxX = xs.reduce((a, b) => Math.max(a, b), -Infinity);
    const minY = ys.reduce((a, b) => Math.min(a, b), Infinity), maxY = ys.reduce((a, b) => Math.max(a, b), -Infinity);
    const scale = Math.max(1e-6, Math.min((state.canvasWidth - 85) / Math.max(maxX - minX, 120), (state.canvasHeight - 85) / Math.max(maxY - minY, 130), 2.5));
    state.transform = { scale, x: state.canvasWidth / 2 - (minX + maxX) / 2 * scale, y: state.canvasHeight / 2 - (minY + maxY) / 2 * scale };
    draw();
  }
  function fitTree() {
    state.verticalStretch = verticalStretch(state.view.nodes, state.canvasWidth, state.canvasHeight);
    focusNodes(state.view.nodes.map(node => node.state_id));
  }
  function zoom(factor, anchorX, anchorY) {
    const t = state.transform, next = Math.max(1e-6, Math.min(25, t.scale * factor));
    t.x = anchorX - (anchorX - t.x) * next / t.scale;
    t.y = anchorY - (anchorY - t.y) * next / t.scale;
    t.scale = next; draw();
  }
  function nodeColor(node) {
    const id = node.state_id;
    if (state.view.trajectory.coBestIds.has(id)) return COLORS.best;
    if ($("layer-selected").checked && state.view.selected.has(id)) return COLORS.selected;
    if ($("layer-best").checked && state.view.trajectory.nodeIds.has(id)) return COLORS.best;
    if (bootstrap(node)) return COLORS.bootstrap;
    if ($("layer-pool").checked && state.view.pool.has(id)) return COLORS.pool;
    if (lineageOnly(node)) return COLORS.unknown;
    return COLORS.state;
  }
  function nodeMarker(node) {
    const scale = state.transform.scale;
    const currentBest = state.view.trajectory.coBestIds.has(node.state_id);
    const selected = $("layer-selected").checked && state.view.selected.has(node.state_id);
    const initial = bootstrap(node);
    const radius = currentBest ? Math.max(9 / scale, nodeRadius(scale) * 1.6)
      : nodeRadius(scale) * (selected || initial ? 1.35 : 1);
    return { currentBest, selected, radius, shape: currentBest ? "star" : initial ? "diamond" : "circle",
      outerRadius: selected ? radius + 3.5 / scale : radius };
  }
  function draw() {
    // Screen coordinates may have changed without a pointermove (zoom/fit).
    $("node-tooltip").hidden = true;
    if (!state.view) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2), t = state.transform;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, state.canvasWidth, state.canvasHeight);
    ctx.translate(t.x, t.y); ctx.scale(t.scale, t.scale);
    for (const edge of state.view.edges) {
      const parent = state.view.byId.get(edge.parent_state_id), child = state.view.byId.get(edge.child_state_id);
      if (!parent || !child) continue;
      const a = position(parent), b = position(child);
      const best = $("layer-best").checked && state.view.trajectory.edgeKeys.has(edgeKey(parent.state_id, child.state_id));
      ctx.strokeStyle = best ? COLORS.best : edge.lineageOnly ? "#b5c0cdaa" : "#bac7d78a";
      ctx.lineWidth = (best ? 2 : 1) / t.scale; ctx.setLineDash(edge.lineageOnly ? [4 / t.scale, 4 / t.scale] : []);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
    // These arrows encode chronological improvement, never generated-state edges.
    if ($("layer-best").checked) for (const jump of state.view.trajectory.transitions) {
      const from = position(state.view.byId.get(jump.from)), to = position(state.view.byId.get(jump.to));
      const dx = to.x - from.x, dy = to.y - from.y, distance = Math.hypot(dx, dy);
      if (!distance) continue;
      const bend = Math.min(38 / t.scale, distance * .18);
      const control = { x: (from.x + to.x) / 2 - dy / distance * bend, y: (from.y + to.y) / 2 + dx / distance * bend };
      const angle = Math.atan2(to.y - control.y, to.x - control.x), arrow = 7 / t.scale;
      const clearance = nodeMarker(state.view.byId.get(jump.to)).outerRadius + 2 / t.scale;
      const end = { x: to.x - Math.cos(angle) * clearance, y: to.y - Math.sin(angle) * clearance };
      ctx.strokeStyle = "#804cbae0"; ctx.fillStyle = "#804cbae0"; ctx.lineWidth = 1.8 / t.scale;
      ctx.setLineDash([6 / t.scale, 4 / t.scale]);
      ctx.beginPath(); ctx.moveTo(from.x, from.y); ctx.quadraticCurveTo(control.x, control.y, end.x, end.y); ctx.stroke();
      ctx.setLineDash([]); ctx.beginPath(); ctx.moveTo(end.x, end.y);
      ctx.lineTo(end.x - arrow * Math.cos(angle - .45), end.y - arrow * Math.sin(angle - .45));
      ctx.lineTo(end.x - arrow * Math.cos(angle + .45), end.y - arrow * Math.sin(angle + .45)); ctx.closePath(); ctx.fill();
    }
    ctx.setLineDash([]);
    const currentBestIds = state.view.trajectory.coBestIds;
    const selectedIds = $("layer-selected").checked ? state.view.selected : new Set();
    // Keep selected outlines above the background and current endpoints on top.
    const drawNodes = [...state.view.nodes.filter(node => !currentBestIds.has(node.state_id) && !selectedIds.has(node.state_id)),
      ...state.view.nodes.filter(node => !currentBestIds.has(node.state_id) && selectedIds.has(node.state_id)),
      ...state.view.nodes.filter(node => currentBestIds.has(node.state_id))];
    for (const node of drawNodes) {
      const point = position(node), focus = node.state_id === state.focusId;
      const marker = nodeMarker(node), { selected, radius: r } = marker;
      ctx.beginPath();
      if (marker.shape === "star") {
        for (let i = 0; i < 10; i++) {
          const angle = -Math.PI / 2 + i * Math.PI / 5, length = i % 2 ? r * .45 : r;
          const x = point.x + Math.cos(angle) * length, y = point.y + Math.sin(angle) * length;
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.closePath();
        ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 3.5 / t.scale; ctx.stroke();
      } else if (marker.shape === "diamond") {
        ctx.moveTo(point.x, point.y - r); ctx.lineTo(point.x + r, point.y);
        ctx.lineTo(point.x, point.y + r); ctx.lineTo(point.x - r, point.y); ctx.closePath();
      } else ctx.arc(point.x, point.y, r, 0, 2 * Math.PI);
      const unknown = lineageOnly(node);
      ctx.fillStyle = unknown ? "#f5f8fc" : nodeColor(node); ctx.fill();
      ctx.strokeStyle = focus ? "#14293f" : nodeColor(node); ctx.lineWidth = (focus ? 2 : 1) / t.scale;
      ctx.setLineDash(unknown ? [2 / t.scale, 2 / t.scale] : []); ctx.stroke(); ctx.setLineDash([]);
      if (selected) {
        // Selection is independent of the node's shape and best-score colour.
        ctx.beginPath(); ctx.arc(point.x, point.y, marker.outerRadius, 0, 2 * Math.PI);
        ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 3.5 / t.scale; ctx.stroke();
        ctx.strokeStyle = "#31435a"; ctx.lineWidth = 1.5 / t.scale; ctx.stroke();
      }
      if (focus || (selected && t.scale > .25)) {
        ctx.font = `${11 / t.scale}px system-ui`; ctx.fillStyle = "#31435a";
        const label = String(node.state_id); ctx.fillText(label.length > 25 ? label.slice(0, 22) + "…" : label, point.x + marker.outerRadius + 5 / t.scale, point.y - 5 / t.scale);
      }
    }
  }
  function hit(x, y) {
    const t = state.transform;
    let closest = null, distance = Infinity;
    for (const node of state.view.nodes) {
      const point = position(node), dx = point.x * t.scale + t.x - x, dy = point.y * t.scale + t.y - y;
      const square = dx * dx + dy * dy;
      const marker = nodeMarker(node), currentBest = marker.currentBest;
      const reach = Math.max(10, marker.outerRadius * t.scale + 2);
      if (square <= reach * reach && (square < distance || (square === distance && currentBest))) { closest = node; distance = square; }
    }
    return closest;
  }

  let pointer = null;
  canvas.addEventListener("pointerdown", event => {
    if (event.button !== 0) return;
    canvas.focus(); canvas.setPointerCapture(event.pointerId);
    pointer = { startX: event.offsetX, startY: event.offsetY, lastX: event.offsetX, lastY: event.offsetY, moved: false };
    canvas.classList.add("dragging"); $("node-tooltip").hidden = true;
  });
  canvas.addEventListener("pointermove", event => {
    if (pointer) {
      const dx = event.offsetX - pointer.lastX, dy = event.offsetY - pointer.lastY;
      pointer.moved = pointer.moved || Math.hypot(event.offsetX - pointer.startX, event.offsetY - pointer.startY) > 4;
      state.transform.x += dx; state.transform.y += dy; pointer.lastX = event.offsetX; pointer.lastY = event.offsetY; draw();
    } else {
      const node = hit(event.offsetX, event.offsetY), tooltip = $("node-tooltip");
      tooltip.hidden = !node;
      if (node) {
        const scores = (state.snapshot || {})._hover_scores || {};
        const rawScore = state.run._web_parts ? (Object.hasOwn(scores, node.state_id) ? scores[node.state_id] : node.raw_score)
          : detailedNode(state.run, node, state.snapshot).raw_score;
        tooltip.textContent = `${state.view.trajectory.coBestIds.has(node.state_id) ? "★ Best admitted at this phase\n" : ""}${node.state_id}\n${node.role || "unknown"} · raw_score ${formatScore(rawScore, state.run._score_display, true)}${finite(rawScore) ? `\nFull raw score: ${rawScore}` : ""}`;
        tooltip.style.left = Math.max(5, Math.min(event.offsetX + 12, state.canvasWidth - 285)) + "px";
        tooltip.style.top = Math.max(5, event.offsetY - 45) + "px";
      }
    }
  });
  canvas.addEventListener("pointerup", event => {
    const clicked = pointer && !pointer.moved;
    pointer = null; canvas.classList.remove("dragging");
    if (clicked) { const node = hit(event.offsetX, event.offsetY); if (node) chooseNode(node.state_id, false); }
  });
  canvas.addEventListener("pointercancel", () => { pointer = null; canvas.classList.remove("dragging"); });
  canvas.addEventListener("pointerleave", () => { $("node-tooltip").hidden = true; });
  canvas.addEventListener("wheel", event => { event.preventDefault(); zoom(Math.exp(-event.deltaY * .0015), event.offsetX, event.offsetY); }, { passive: false });
  canvas.addEventListener("keydown", event => {
    if (event.key === "+" || event.key === "=") zoom(1.3, state.canvasWidth / 2, state.canvasHeight / 2);
    else if (event.key === "-") zoom(1 / 1.3, state.canvasWidth / 2, state.canvasHeight / 2);
    else if (event.key === "0") fitTree();
    else return;
    event.preventDefault();
  });
  $("model-select").addEventListener("change", () => populateExperiments());
  $("experiment-select").addEventListener("change", populateRuns);
  $("run-select").addEventListener("change", event => navigateRun(event.target.value));
  $("rollout-select").addEventListener("change", event => { state.rolloutId = Number(event.target.value); updateSnapshot(true); });
  $("rollout-range").addEventListener("input", event => { state.rolloutId = orderedRollouts(state.run)[Number(event.target.value)]; updateSnapshot(true); });
  function shiftRollout(delta) {
    const ids = orderedRollouts(state.run), index = ids.indexOf(state.rolloutId) + delta;
    if (index >= 0 && index < ids.length) { state.rolloutId = ids[index]; updateSnapshot(true); }
  }
  document.addEventListener("keydown", event => {
    const step = keyboardRolloutStep(event);
    if (!step || !state.run) return;
    event.preventDefault();
    shiftRollout(step);
  });
  $("previous-rollout").addEventListener("click", () => shiftRollout(-1));
  $("next-rollout").addEventListener("click", () => shiftRollout(1));
  $("phase-select").addEventListener("change", event => { state.phase = event.target.value; updateSnapshot(true); });
  for (const id of ["layer-history", "layer-pool", "layer-selected", "layer-best", "layer-ancestors", "node-limit", "depth-limit"]) $(id).addEventListener("input", () => updateView(false));
  $("expand-tree").addEventListener("click", () => {
    const options = [...$("node-limit").options].map(row => Number(row.value)), current = Number($("node-limit").value);
    $("node-limit").value = String(options.find(value => value > current) || current); updateView(true);
  });
  $("fit-tree").addEventListener("click", fitTree);
  $("zoom-in").addEventListener("click", () => zoom(1.4, state.canvasWidth / 2, state.canvasHeight / 2));
  $("zoom-out").addEventListener("click", () => zoom(1 / 1.4, state.canvasWidth / 2, state.canvasHeight / 2));
  $("find-best").addEventListener("click", () => {
    const ids = new Set([...state.view.trajectory.nodeIds, ...state.view.trajectory.coBestIds]);
    if (!ids.size) { $("search-result").textContent = "No locatable admitted best path is recorded at this phase."; return; }
    $("layer-best").checked = true; updateView(false); focusNodes([...ids]);
    $("search-result").textContent = "Located the admitted best path up to this phase. Dashed arrows connect representative updates.";
  });
  $("clear-selection").addEventListener("click", () => {
    state.focusId = null; state.offspringPage = 0;
    $("node-search").value = ""; $("search-result").textContent = "";
    updateView(true);
  });
  $("node-search").addEventListener("keydown", event => {
    if (event.key !== "Enter") return;
    const query = event.target.value.trim().toLowerCase();
    if (!query) return;
    const matches = (state.run.nodes || []).filter(node => String(node.state_id).toLowerCase().includes(query) || String(node.program_id || "").toLowerCase().includes(query));
    const match = matches.find(node => node.state_id.toLowerCase() === query) || matches[0];
    if (!match) { $("search-result").textContent = "No matching state / program ID"; return; }
    if (finite(match.first_seen_rollout) && match.first_seen_rollout > state.rolloutId) {
      const next = orderedRollouts(state.run).find(value => value >= match.first_seen_rollout);
      if (next !== undefined) state.rolloutId = next;
    }
    if (state.phase === "selection_input" && match.first_seen_rollout === state.rolloutId && !((state.snapshot || {}).node_ids || []).includes(match.state_id)) state.phase = "attempt_final";
    state.focusId = match.state_id; state.offspringPage = 0; updateSnapshot(false); focusNodes([match.state_id]);
    $("search-result").textContent = `${matches.length} matches; located ${match.state_id}`;
  });
  function onResize() { if (resizeCanvas() && state.view) fitTree(); else draw(); }
  if (typeof ResizeObserver !== "undefined") new ResizeObserver(onResize).observe(canvas.parentElement);
  else window.addEventListener("resize", onResize);
  const initialRunId = viewerCatalog ? viewerCatalog.current_run_id : runs[0].run_id;
  const initialEntry = navigationEntries.find(run => run.run_id === initialRunId);
  for (const model of catalogModelOptions({ models: viewerCatalog ? viewerCatalog.models : [], runs: navigationEntries })) {
    const item = option($("model-select"), model.id, model.label + (model.available ? "" : " (No runs yet)"));
    item.disabled = !model.available;
  }
  $("model-select").value = initialEntry.model_id;
  populateExperiments(initialEntry.task_id);
}());
