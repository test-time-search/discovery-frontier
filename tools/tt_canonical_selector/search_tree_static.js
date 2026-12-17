// Static resources used by the optional split-data export.
const SearchTreeStatic = (() => {
  const cached = new Map();
  const pending = new Map();
  const cacheLimit = 12;

  function readAsset(path) {
    if (!/^tree-data\/[a-z0-9-]+\.js$/.test(path)) throw new Error("Invalid tree resource path");
    if (cached.has(path)) {
      const value = cached.get(path);
      cached.delete(path);
      cached.set(path, value);
      return Promise.resolve(value);
    }
    if (pending.has(path)) return pending.get(path);
    const request = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = path;
      script.onerror = () => { script.remove(); reject(new Error("Could not load " + path)); };
      script.onload = async () => {
        try {
          const bytes = Uint8Array.from(atob(script.treeData), char => char.charCodeAt(0));
          const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
          const value = await new Response(stream).json();
          cached.set(path, value);
          while (cached.size > cacheLimit) cached.delete(cached.keys().next().value);
          resolve(value);
        } catch (error) { reject(error); }
        finally { script.remove(); }
      };
      document.head.append(script);
    }).finally(() => pending.delete(path));
    pending.set(path, request);
    return request;
  }

  async function readStructure(path) {
    if (typeof DecompressionStream === "undefined") throw new Error("Use a browser with gzip decompression support.");
    const bundle = await readAsset(path);
    for (const run of bundle.runs) {
      if (run._offspring_ranges) {
        const index = Object.create(null);
        for (const [parent, spans] of Object.entries(run._offspring_ranges)) {
          const entries = [];
          for (const [rid, start, length] of spans) {
            for (let slot = start; slot < start + length; slot++) entries.push([rid, slot]);
          }
          index[parent] = entries;
        }
        run._offspring_index = index;
        delete run._offspring_ranges;
      }
      const ids = run._state_ids;
      const decode = value => Number.isInteger(value) ? ids[value] : value;
      for (const node of run.nodes || []) {
        node.state_id = decode(node.state_id);
        if ("parent_state_id" in node) node.parent_state_id = decode(node.parent_state_id);
        if (node.historical_lineage_path) node.historical_lineage_path = node.historical_lineage_path.map(decode);
      }
      for (const edge of run.edges || []) {
        edge.parent_state_id = decode(edge.parent_state_id);
        edge.child_state_id = decode(edge.child_state_id);
      }
      let history = new Set();
      for (const snap of run.snapshots || []) {
        for (const field of ["node_ids", "pool_ids", "candidate_ids", "selected_ids"]) {
          if (snap[field]) snap[field] = snap[field].map(decode);
        }
        if (snap._history_delta) {
          const [removed, added] = snap._history_delta;
          for (const id of removed) history.delete(id);
          for (const id of added) history.add(id);
          snap.historical_node_ids = Array.from(history).sort((a,b) => a-b).map(decode);
          delete snap._history_delta;
        } else if (snap.historical_node_ids) {
          history = snap.historical_node_ids.every(Number.isInteger) ? new Set(snap.historical_node_ids) : new Set();
          snap.historical_node_ids = snap.historical_node_ids.map(decode);
        }
      }
      delete run._state_ids;
    }
    cached.delete(path);
    return bundle;
  }

  function context(run, rid) {
    const path = (run._web_parts[rid] || {}).context;
    return path ? readAsset(path) : Promise.resolve({});
  }

  async function nodeChunks(run, rid, node, pageEntries) {
    // Keep this selection's data local: subsequent selections may resolve in
    // another order or evict these files from the shared cache.
    const chunks = {};
    const at = id => chunks[id] || (chunks[id] = {});
    const work = [context(run, rid).then(data => Object.assign(at(rid), data))];
    const birth = node._detail_rollout;
    const nodeFile = (run._web_parts[birth] || {}).nodes;
    if (nodeFile) work.push(readAsset(nodeFile).then(nodes => { at(birth).nodes = nodes; }));
    const blockSize = run._web_offspring_block_size;
    const slices = new Map();
    for (const [step, offset] of pageEntries) {
      const block = Math.floor(offset / blockSize);
      const path = run._web_parts[step].offspring[block];
      slices.set(path, {step, start: block * blockSize});
    }
    for (const [path, {step, start}] of slices) {
      work.push(readAsset(path).then(rows => {
        const chunk = at(step);
        if (!chunk.offspring) chunk.offspring = {};
        rows.forEach((row,i) => { chunk.offspring[start+i] = row; });
      }));
    }
    await Promise.all(work);
    return id => chunks[id] || {};
  }
  return {readStructure, context, nodeChunks};
})();
