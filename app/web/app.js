(() => {
  'use strict';

  const state = {
    overview: null,
    memory: null,
    versions: null,
    cluster: null,
    lastBenchmark: null,
    lastVector: null,
    selectedLibId: null,
    currentView: 'overview',
    stageMode: 'stack',
    benchAutoRunning: false,
    vectorsLibId: null,
    stageVectors: [],
    last3DQueryChunkId: null,
    engine3d: null,
  };

  const prefersReduced = () =>
    window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const $ = (id) => document.getElementById(id);
  const esc = (str) =>
    String(str ?? '').replace(/[&<>"']/g, (ch) => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;',
    }[ch]));

  function fmtBytes(b) {
    if (!Number.isFinite(b) || b <= 0) return '0 B';
    if (b < 1024) return `${b} B`;
    if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
    return `${(b / (1024 * 1024)).toFixed(2)} MB`;
  }

  function fmtTime(iso) {
    if (!iso) return '—';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleTimeString([], { hour12: false });
  }

  function showError(msg) {
    const text = $('global-error-text');
    const banner = $('global-error');
    if (text) text.textContent = msg;
    if (banner) banner.classList.remove('hidden');
  }

  function clearError() {
    $('global-error')?.classList.add('hidden');
  }

  function toast(msg, kind = 'info') {
    const region = $('toast-region');
    if (!region) return;
    const el = document.createElement('div');
    el.className = `toast ${kind}`;
    el.textContent = msg;
    region.appendChild(el);
    setTimeout(() => el.remove(), 3400);
  }

  const API_KEY_STORAGE = 'memcloud_api_key';

  function getStoredApiKey() {
    try {
      return (localStorage.getItem(API_KEY_STORAGE) || '').trim();
    } catch {
      return '';
    }
  }

  function syncApiKeyControl() {
    const inp = $('api-key-input');
    const btn = $('btn-api-key-save');
    const key = getStoredApiKey();
    if (inp && inp.value.trim() !== key) inp.value = key;
    if (btn) {
      btn.textContent = key ? 'Key Set' : 'Unlock';
      btn.classList.toggle('btn-solid', Boolean(key));
      btn.classList.toggle('btn-ghost', !key);
    }
  }

  async function api(path, opts = {}) {
    const headers = { 'Content-Type': 'application/json', ...(opts.headers || {}) };
    const apiKey = getStoredApiKey();
    if (apiKey) headers['X-API-Key'] = apiKey;

    const res = await fetch(path, {
      ...opts,
      headers,
    });
    if (res.status === 204) return null;
    const contentType = res.headers.get('content-type') || '';
    const data = contentType.includes('application/json') ? await res.json() : await res.text();
    if (!res.ok) {
      const detail = typeof data === 'object' && data?.detail ? data.detail : String(data || res.statusText);
      if (res.status === 401 || res.status === 403) {
        const hint = res.status === 401
          ? 'Authentication required — enter your API key in the topbar Unlock box.'
          : 'Invalid API key — check the API key in the topbar Unlock box.';
        showError(`HTTP ${res.status}: ${hint} (${detail})`);
        throw new Error(`HTTP ${res.status}: ${hint}`);
      }
      throw new Error(`HTTP ${res.status}: ${detail}`);
    }
    return data;
  }

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  // ── Inspector Drawer Helpers ──
  function openInspector(title, sub, html) {
    const box = $('stage-inspector');
    if (!box) return;
    $('insp-title').textContent = title;
    $('insp-sub').textContent = sub || '';
    $('insp-body').innerHTML = html;
    box.classList.remove('hidden');
  }

  function closeInspector() {
    $('stage-inspector')?.classList.add('hidden');
  }

  // ── 3D Stage Mode Configuration ──
  const STAGE_MODES = {
    stack: {
      title: 'Memory Architecture',
      hint: 'Drag to orbit · Scroll to zoom · Click any layer to inspect',
      action: 'Open Live Race',
      secondary: null,
      showExplode: true,
      showLegend: false,
    },
    compress: {
      title: 'Footprint Comparison',
      hint: 'Physical height = live measured KB · Click any block to inspect',
      action: 'Re-run Benchmark',
      secondary: null,
      showExplode: false,
      showLegend: false,
    },
    vectors: {
      title: '3D Embedding Space',
      hint: 'Real 3D PCA projection · Click any sphere to run live search',
      action: 'Fire Query',
      secondary: null,
      showExplode: false,
      showLegend: true,
    },
    cluster: {
      title: 'Replica Failover Rack',
      hint: 'Click any green tower to crash it · Live traffic reroutes immediately',
      action: '20-Read Burst',
      secondary: 'Bring All Online',
      showExplode: false,
      showLegend: false,
    },
    crash: {
      title: 'Crash & Recovery',
      hint: 'Drops RAM to zero, verifies SHA-256 checksum, restores exact answers',
      action: 'Simulate Crash',
      secondary: 'Open Recovery',
      showExplode: false,
      showLegend: false,
    },
  };

  function updateStageTelemetry(bench) {
    const hb = bench?.highlights;
    if ($('t-speed')) $('t-speed').textContent = hb ? `${hb.simd_speedup_x}×` : '—';
    if ($('t-size')) $('t-size').textContent = hb ? `${hb.int8_smaller_than_sqlite_x}×` : '—';
    if ($('t-recall')) $('t-recall').textContent = hb ? `${hb.int8_recall_pct}%` : '—';
  }

  function renderVectorLegend(chunks) {
    const el = $('stage-vec-legend');
    if (!el) return;
    const cats = [...new Set((chunks || []).map((c) => c.metadata?.category || 'cloud'))];
    const pal = window.MEMCLOUD_CAT_COLORS || {};
    el.innerHTML = cats
      .map((cat) => `<span class="vec-leg-item"><i class="vec-leg-dot" style="background:${pal[cat] || '#475569'}"></i>${esc(cat)}</span>`)
      .join('');
  }

  async function ensureVectorsLoaded(force = false) {
    const libs = state.overview?.libraries || [];
    if (!libs.length) return;
    const lib = libs.find((l) => l.id === state.selectedLibId) || libs[0];
    if (!force && state.vectorsLibId === lib.id && state.stageVectors.length) return;
    try {
      const chunks = await api(`/libraries/${lib.id}/chunks`);
      state.vectorsLibId = lib.id;
      state.stageVectors = chunks || [];
      renderVectorLegend(state.stageVectors);
      state.engine3d?.setVectors(state.stageVectors);
    } catch (err) {
      toast(`Failed to load vectors: ${err.message}`, 'err');
    }
  }

  async function run3DVectorSearch(chunkId) {
    const libs = state.overview?.libraries || [];
    const lib = libs.find((l) => l.id === state.vectorsLibId) || libs[0];
    if (!lib || !state.stageVectors.length) return toast('Load demo dataset first', 'err');
    const chosen = chunkId
      ? state.stageVectors.find((c) => c.id === chunkId)
      : state.stageVectors[Math.floor(Math.random() * Math.min(state.stageVectors.length, 40))];
    if (!chosen) return;
    try {
      const res = await api(`/libraries/${lib.id}/chunks/search`, {
        method: 'POST',
        body: JSON.stringify({
          vector: chosen.embedding,
          k: 8,
          routing: 'primary_only',
          use_cache: true,
        }),
      });
      state.last3DQueryChunkId = chosen.id;
      state.engine3d?.setSearchResults(chosen.id, res.results || []);
      const qp = res.query_plan || {};
      const rows = (res.results || []).slice(0, 6).map((m, idx) => `
        <div class="insp-match">
          <div class="insp-match-head"><span>#${idx + 1} · ${esc(m.metadata?.category || 'item')}</span><span>${m.score.toFixed(4)}</span></div>
          <div>${esc((m.text || '').slice(0, 68))}</div>
        </div>`).join('');
      openInspector(
        '3D Vector Match',
        `${lib.name} · ${qp.algorithm || 'simd'}`,
        `<div class="insp-kv">
          <div class="insp-cell"><span>Latency</span><strong>${qp.execution_time_ms} ms</strong></div>
          <div class="insp-cell"><span>Cache</span><strong>${qp.cache_hit ? 'HIT' : 'MISS'}</strong></div>
          <div class="insp-cell"><span>Scanned</span><strong>${qp.candidates_scanned ?? 0}</strong></div>
          <div class="insp-cell"><span>Node</span><strong>${esc(qp.served_by_node || 'primary')}</strong></div>
        </div>
        <div style="font-size:12px;color:#434C56"><strong>Query:</strong> ${esc((chosen.text || '').slice(0, 90))}</div>
        <div class="insp-list">${rows}</div>
        <button class="btn btn-sm btn-primary" id="btn-insp-repeat-q" type="button">Repeat Query (test cache hit)</button>`
      );
      $('btn-insp-repeat-q')?.addEventListener('click', () => run3DVectorSearch(chosen.id));
    } catch (err) {
      toast(err.message, 'err');
    }
  }

  async function toggleReplicaNode(nodeId, action) {
    try {
      const res = await api(`/memcloud/cluster/nodes/${nodeId}/${action}`, { method: 'POST' });
      state.cluster = res.topology;
      state.engine3d?.updateCluster(res.topology);
      renderCluster(res.topology);
      renderTopbar({ current_version: state.overview?.current_version ?? 0, cluster: res.topology });
      toast(`${nodeId} → ${res.node.status}`, res.node.status === 'healthy' ? 'ok' : 'info');
      const down = (res.topology.nodes || []).filter((n) => n.role !== 'primary' && n.status === 'down').map((n) => n.node_id);
      openInspector(
        nodeId,
        `${res.node.status.toUpperCase()} · v${res.node.version}`,
        `<div class="insp-kv">
          <div class="insp-cell"><span>Reads Served</span><strong>${res.node.served_reads}</strong></div>
          <div class="insp-cell"><span>Healthy Pool</span><strong>${res.topology.healthy_replicas}/${res.topology.total_replicas}</strong></div>
        </div>
        <div>${down.length ? `Traffic automatically rerouted away from <strong>${esc(down.join(', '))}</strong>.` : 'All replicas healthy and sharing read load evenly.'}</div>
        <button class="btn btn-sm ${res.node.status === 'down' ? 'btn-primary' : 'btn-danger'}" id="btn-insp-toggle-node" type="button">${res.node.status === 'down' ? 'Recover Replica' : 'Stop Replica'}</button>`
      );
      $('btn-insp-toggle-node')?.addEventListener('click', () =>
        toggleReplicaNode(nodeId, res.node.status === 'down' ? 'restart' : 'stop')
      );
    } catch (err) {
      toast(err.message, 'err');
    }
  }

  async function run3DCrash() {
    const actBtn = $('btn-stage-action');
    if (actBtn) actBtn.disabled = true;
    closeInspector();
    state.engine3d?.setCrashPhase('drop');
    try {
      if (!prefersReduced()) await sleep(780);
      state.engine3d?.setCrashPhase('verify');
      const res = await api('/memcloud/restart', { method: 'POST', body: JSON.stringify({}) });
      renderRestartProof(res);
      if (!prefersReduced()) await sleep(880);
      state.engine3d?.setCrashPhase('restore', res);
      const chk = res.consistency_check || {};
      const ok = chk.checked ? chk.consistent === true : true;
      openInspector(
        ok ? 'Recovery Verified' : 'Mismatch Detected',
        `v${res.recovered_version} · SHA-256 valid`,
        `<div class="insp-kv">
          <div class="insp-cell"><span>During Crash</span><strong>${res.wiped_counts_during_crash.chunks} chunks</strong></div>
          <div class="insp-cell"><span>Restored</span><strong>${res.restored_counts.chunks} chunks</strong></div>
          <div class="insp-cell"><span>Recovery Time</span><strong>${res.recovery_time_ms} ms</strong></div>
          <div class="insp-cell"><span>Top-k Match</span><strong>${chk.checked ? (chk.consistent ? 'EXACT' : 'DIFF') : 'OK'}</strong></div>
        </div>
        <div class="mono" style="font-size:11px;word-break:break-all;color:#434C56">SHA-256: ${esc(res.checksum_sha256.slice(0, 32))}…</div>`
      );
      toast(`Recovered v${res.recovered_version} in ${res.recovery_time_ms} ms`, ok ? 'ok' : 'err');
      await refreshOverview(false);
      await refreshVersions();
    } catch (err) {
      state.engine3d?.setCrashPhase('idle');
      toast(err.message, 'err');
    } finally {
      if (actBtn) actBtn.disabled = false;
    }
  }

  async function run3DBurst() {
    const libs = state.overview?.libraries || [];
    if (!libs.length) return toast('Load demo dataset first', 'err');
    const lib = libs[0];
    try {
      const emb = await api('/memcloud/embed-local', {
        method: 'POST',
        body: JSON.stringify({ text: 'cloud dataset shard read burst', dim: lib.embedding_dim || 32 }),
      });
      const res = await api('/memcloud/cluster/burst', {
        method: 'POST',
        body: JSON.stringify({ library_id: lib.id, vector: emb.embedding, k: 5, requests_count: 20, routing: 'round_robin' }),
      });
      state.cluster = res.topology;
      state.engine3d?.updateCluster(res.topology);
      state.engine3d?.triggerBurst();
      renderCluster(res.topology);
      const distHtml = Object.entries(res.distribution)
        .map(([k, v]) => `<div class="insp-cell"><span>${esc(k)}</span><strong>${v} reads</strong></div>`)
        .join('');
      openInspector(
        '20-Read Burst Complete',
        `Avg ${res.avg_latency_ms} ms`,
        `<div class="insp-kv">${distHtml}</div>`
      );
      toast('20-read burst distributed across healthy nodes', 'ok');
    } catch (err) {
      toast(err.message, 'err');
    }
  }

  function setStageMode(mode) {
    state.stageMode = mode;
    const cfg = STAGE_MODES[mode] || STAGE_MODES.stack;
    document.querySelectorAll('.mode-tab').forEach((btn) => {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    });
    $('stage-title').textContent = cfg.title;
    $('stage-hint').textContent = cfg.hint;
    $('btn-stage-action').textContent = cfg.action;
    const sec = $('btn-stage-secondary');
    if (cfg.secondary) {
      sec.textContent = cfg.secondary;
      sec.classList.remove('hidden');
    } else {
      sec.classList.add('hidden');
    }
    $('explode-wrap').classList.toggle('hidden', !cfg.showExplode);
    $('stage-vec-legend').classList.toggle('hidden', !cfg.showLegend);
    closeInspector();
    if (mode === 'crash') state.engine3d?.setCrashPhase('idle');
    state.engine3d?.setMode(mode);
    if (mode === 'vectors') ensureVectorsLoaded();
  }

  function handle3DSelect(hit) {
    if (!hit) return closeInspector();
    if (hit.kind === 'replica') {
      toggleReplicaNode(hit.node.node_id, hit.node.status === 'down' ? 'restart' : 'stop');
      return;
    }
    if (hit.kind === 'vector') {
      run3DVectorSearch(hit.chunkId);
      return;
    }
    if (hit.kind === 'node') {
      openInspector(hit.title, hit.metric, `<div>${esc(hit.role)}</div>`);
      return;
    }
    const r = hit.row;
    if (r) {
      openInspector(
        hit.title,
        esc(r.metric || 'measured'),
        `<div class="insp-kv">
          <div class="insp-cell"><span>Footprint</span><strong>${r.memory_kb} KB</strong></div>
          <div class="insp-cell"><span>p50 Latency</span><strong>${r.latency_p50_ms} ms</strong></div>
          <div class="insp-cell"><span>Speedup</span><strong>${r.speedup_vs_sqlite_p50}×</strong></div>
          <div class="insp-cell"><span>Recall@k</span><strong>${r.recall_at_k_pct}%</strong></div>
        </div>
        <div>${esc(hit.role)}</div>
        <button class="btn btn-sm btn-primary" id="btn-insp-bench" type="button">Open Full Benchmarks</button>`
      );
      $('btn-insp-bench')?.addEventListener('click', () => switchView('benchmarks'));
    } else {
      openInspector(hit.title, hit.metric, `<div>${esc(hit.role)}</div>`);
    }
  }

  function init3DEngine() {
    const canvas = $('canvas-3d');
    if (!canvas || !window.MemCloud3D) return;
    const tip = $('stage-tooltip');
    state.engine3d = new window.MemCloud3D(canvas, {
      onHover: (hit, mx, my) => {
        if (!tip) return;
        if (!hit || mx < 0) {
          tip.classList.add('hidden');
          return;
        }
        tip.innerHTML = `<strong>${esc(hit.title)}</strong><span>${esc(hit.metric)}</span>`;
        tip.classList.remove('hidden');
        const left = Math.min(mx + 14, canvas.clientWidth - 270);
        const top = Math.max(60, Math.min(my - 12, canvas.clientHeight - 90));
        tip.style.left = `${left}px`;
        tip.style.top = `${top}px`;
      },
      onSelect: handle3DSelect,
    });
  }

  // ── View Switching ──
  function switchView(viewName) {
    state.currentView = viewName;
    document.querySelectorAll('.nav-item').forEach((btn) => {
      const active = btn.dataset.view === viewName;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    });
    document.querySelectorAll('.view').forEach((sec) => {
      sec.classList.toggle('active', sec.id === `view-${viewName}`);
    });
    state.engine3d?.setActive(viewName === 'overview');
    if (viewName === 'query') renderCosineRadar([], $('q-metric')?.value || 'cosine');
    if (viewName === 'memory') refreshMemory();
    if (viewName === 'versions') refreshVersions();
    if (viewName === 'cluster') refreshCluster();
    if (viewName !== 'overview') window.scrollTo({ top: 0 });
  }

  // ── Data Refresh ──
  async function ensureLiveBenchmark() {
    if (state.lastBenchmark || state.benchAutoRunning) return;
    state.benchAutoRunning = true;
    try {
      const res = await api('/memcloud/benchmarks/run', {
        method: 'POST',
        body: JSON.stringify({ num_vectors: 500, dim: 32, num_queries: 40, k: 10 }),
      });
      state.lastBenchmark = res;
      state.engine3d?.updateBenchmark(res);
      updateStageTelemetry(res);
      renderBenchmark(res);
    } catch (err) {
      toast(`Initial benchmark failed: ${err.message}`, 'err');
    } finally {
      state.benchAutoRunning = false;
    }
  }

  async function refreshOverview(forceVectors = false) {
    try {
      const data = await api('/memcloud/overview');
      state.overview = data;
      state.memory = { ...data.memory, query_cache: data.query_cache };
      state.cluster = data.cluster;
      if (data.latest_benchmark) state.lastBenchmark = data.latest_benchmark;
      renderTopbar(data);
      syncLibrarySelect(data.libraries || []);
      renderMemory(state.memory);
      renderCluster(data.cluster);
      state.engine3d?.updateOverview(data);
      updateStageTelemetry(state.lastBenchmark);
      if (state.lastBenchmark) renderBenchmark(state.lastBenchmark);
      else ensureLiveBenchmark();
      if (forceVectors || state.stageMode === 'vectors') ensureVectorsLoaded(forceVectors);
      clearError();
    } catch (err) {
      showError(`Failed to load engine state: ${err.message}. Check that the FastAPI server is running.`);
    }
  }

  async function refreshMemory() {
    try {
      const data = await api('/memcloud/memory');
      state.memory = data;
      renderMemory(data);
    } catch (err) {
      showError(`Memory refresh failed: ${err.message}`);
    }
  }

  async function refreshVersions() {
    try {
      const data = await api('/memcloud/versions');
      state.versions = data;
      renderVersions(data);
    } catch (err) {
      showError(`Version refresh failed: ${err.message}`);
    }
  }

  async function refreshCluster() {
    try {
      const data = await api('/memcloud/cluster');
      state.cluster = data;
      state.engine3d?.updateCluster(data);
      renderCluster(data);
    } catch (err) {
      showError(`Cluster refresh failed: ${err.message}`);
    }
  }

  function renderTopbar(ov) {
    const el = $('top-status');
    if (!el || !ov) return;
    const cl = ov.cluster || { healthy_replicas: 0, total_replicas: 0 };
    el.textContent = `v${ov.current_version} · ${cl.healthy_replicas}/${cl.total_replicas}`;
    el.className = 'status-text mono' + (cl.healthy_replicas === cl.total_replicas ? '' : cl.healthy_replicas > 0 ? ' warn' : ' err');
  }

  // ── Library Select ──
  function syncLibrarySelect(libs) {
    const sel = $('q-library');
    if (!sel) return;
    const prev = state.selectedLibId || sel.value;
    if (!libs.length) {
      sel.innerHTML = '<option value="">No libraries — click Load Demo</option>';
      return;
    }
    sel.innerHTML = libs
      .map((l) => `<option value="${esc(l.id)}">${esc(l.name)} (${l.chunks} chunks · ${l.index?.algorithm || 'none'})</option>`)
      .join('');
    if (prev && libs.some((l) => l.id === prev)) sel.value = prev;
    state.selectedLibId = sel.value;
    const chosen = libs.find((l) => l.id === sel.value);
    if (chosen && chosen.index) {
      if (['vectorized', 'hnsw', 'quantized_int8', 'binary_hamming', 'linear', 'kdtree', 'lsh'].includes(chosen.index.algorithm)) {
        $('q-algo').value = chosen.index.algorithm;
      }
      if (['cosine', 'euclidean'].includes(chosen.index.metric)) {
        $('q-metric').value = chosen.index.metric;
      }
    }
    const atSel = $('at-library');
    if (atSel) {
      const prevAt = atSel.value;
      atSel.innerHTML = '<option value="">Synthetic (500 × 32D)</option>' + libs
        .map((l) => `<option value="${esc(l.id)}">${esc(l.name)} (${l.chunks} chunks)</option>`)
        .join('');
      if (prevAt && libs.some((l) => l.id === prevAt)) atSel.value = prevAt;
    }
  }

  // ── Memory View ──
  function renderMemory(mem) {
    if (!mem || !$('mem-policy-pill')) return;
    $('mem-policy-pill').textContent = mem.policy;
    $('mem-policy-select').value = mem.policy;
    $('mem-limit-kb').value = Math.max(16, Math.round(mem.bytes_limit / 1024));
    $('mem-data-val').textContent = fmtBytes(mem.data_bytes);
    $('mem-index-val').textContent = fmtBytes(mem.index_bytes);
    $('mem-cache-val').textContent = fmtBytes(mem.query_cache_bytes);
    $('mem-limit-val').textContent = `${fmtBytes(mem.bytes_used)} / ${fmtBytes(mem.bytes_limit)}`;
    $('mem-util').textContent = `${mem.utilization_pct}%`;
    $('mem-f32-save').textContent = `${mem.float32_savings_pct ?? 0}%`;
    $('mem-evictions').textContent = mem.evictions_total;
    const sp = mem.spill || {};
    $('mem-hot-spilled').textContent = `${sp.hot_chunks ?? 0} / ${sp.spilled_chunks ?? 0}`;
    $('mem-spill-bytes').textContent = fmtBytes(sp.spill_bytes_on_disk ?? 0);
    $('mem-spill-reloads').textContent = sp.spill_reloads_total ?? 0;
    $('mem-rejected').textContent = mem.rejected_writes_total;
    $('mem-cache-hits').textContent = mem.query_cache?.hits ?? 0;
    $('mem-cache-misses').textContent = mem.query_cache?.misses ?? 0;

    const activeDenom = Math.max(mem.data_bytes + mem.index_bytes + mem.query_cache_bytes, 1);
    $('mem-seg-data').style.width = `${(mem.data_bytes / activeDenom) * 100}%`;
    $('mem-seg-index').style.width = `${(mem.index_bytes / activeDenom) * 100}%`;
    $('mem-seg-cache').style.width = `${(mem.query_cache_bytes / activeDenom) * 100}%`;

    const libs = mem.libraries || [];
    $('mem-libs-table').innerHTML = !libs.length
      ? '<div class="empty-state">No libraries loaded yet.</div>'
      : `<div class="table-wrap"><table>
          <thead><tr><th>Library</th><th class="num">Chunks</th><th class="num">Text</th><th class="num">Vectors</th><th class="num">Meta &amp; Overhead</th><th class="num">Index</th><th class="num">Total</th><th class="num">Accesses</th></tr></thead>
          <tbody>${libs.map((l) => `<tr>
            <td><strong>${esc(l.name)}</strong></td>
            <td class="num">${l.chunks}</td>
            <td class="num">${fmtBytes(l.text_bytes)}</td>
            <td class="num">${fmtBytes(l.vector_bytes)}</td>
            <td class="num">${fmtBytes((l.metadata_bytes || 0) + (l.overhead_bytes || 0))}</td>
            <td class="num">${fmtBytes(l.index_bytes)}</td>
            <td class="num"><strong>${fmtBytes(l.total_bytes)}</strong></td>
            <td class="num">${l.access_count}</td>
          </tr>`).join('')}</tbody>
        </table></div>`;

    const evts = mem.recent_evictions || [];
    $('mem-eviction-log').innerHTML = !evts.length
      ? '<div class="empty-state">No evictions yet. Lower the budget limit or click <strong>Evict Cold Cache</strong>.</div>'
      : `<div class="event-list">${evts.map((e) => `
          <div class="event-item">
            <div><span class="pill pill-warn">${esc(e.policy)}</span> <span class="mono">${esc(e.target)}</span> freed <strong>${fmtBytes(e.bytes_freed)}</strong> (${esc(e.reason)})</div>
            <span class="event-time">${fmtTime(new Date(e.timestamp * 1000).toISOString())}</span>
          </div>`).join('')}</div>`;
  }

  // ── Versions View ──
  function renderVersions(data) {
    if (!data || !$('versions-table-wrap')) return;
    $('ver-current-note').textContent = `Active: v${data.current_version}`;
    const list = data.versions || [];
    if (!list.length) {
      $('versions-table-wrap').innerHTML = '<div class="empty-state">No committed versions yet.</div>';
      return;
    }
    $('versions-table-wrap').innerHTML = `
      <div class="table-wrap"><table>
        <thead><tr><th>Version</th><th>Label</th><th>SHA-256 Checksum</th><th class="num">Chunks</th><th class="num">Size</th><th>Actions</th></tr></thead>
        <tbody>${list.map((v) => {
          const active = v.version === data.current_version;
          return `<tr>
            <td><span class="pill ${active ? 'pill-ok' : 'pill-neutral'}">v${v.version}${active ? ' · active' : ''}</span></td>
            <td>${esc(v.label)}</td>
            <td class="mono">${esc((v.checksum_sha256 || '').slice(0, 16))}…</td>
            <td class="num">${v.counts?.chunks ?? 0}</td>
            <td class="num">${fmtBytes(v.size_bytes)}</td>
            <td><div class="btn-group">
              <button class="btn btn-sm btn-ghost" data-verify="${v.version}" type="button">Verify</button>
              <button class="btn btn-sm btn-primary" data-reload="${v.version}" type="button">Atomic Reload</button>
            </div></td>
          </tr>`;
        }).join('')}</tbody>
      </table></div>`;

    $('versions-table-wrap').querySelectorAll('[data-verify]').forEach((b) => {
      b.addEventListener('click', async () => {
        try {
          const res = await api(`/memcloud/versions/${b.dataset.verify}/verify`);
          toast(res.valid ? `v${res.version} checksum verified (${res.actual_checksum.slice(0, 10)})` : `v${res.version} CHECKSUM MISMATCH`, res.valid ? 'ok' : 'err');
        } catch (err) { toast(err.message, 'err'); }
      });
    });
    $('versions-table-wrap').querySelectorAll('[data-reload]').forEach((b) => {
      b.addEventListener('click', async () => {
        try {
          const res = await api(`/memcloud/versions/${b.dataset.reload}/reload`, { method: 'POST' });
          toast(`Reloaded v${res.version} atomically in ${res.reload_time_ms} ms`, 'ok');
          await refreshOverview(true);
          await refreshVersions();
        } catch (err) { toast(err.message, 'err'); }
      });
    });
  }

  // ── Cluster View (2D CAD schematic) ──
  function renderCluster(cl) {
    if (!cl || !$('cluster-svg-wrap')) return;
    $('cl-mode').value = cl.replication_mode;
    const nodes = cl.nodes || [];
    const primary = nodes[0] || { node_id: 'primary', status: 'healthy', version: 0, served_reads: 0 };
    const replicas = nodes.slice(1);
    const w = 780, h = 212, px = 390, py = 46;
    const statusColor = (st) => (st === 'healthy' ? '#1D6A54' : st === 'lagging' ? '#B05F24' : '#9E322A');
    const statusFill = (st) => (st === 'healthy' ? '#EDF5F2' : st === 'lagging' ? '#FBF3EC' : '#F9EEEE');
    const spacing = replicas.length > 1 ? 520 / (replicas.length - 1) : 0;
    const startX = replicas.length > 1 ? 130 : 390;

    const lines = replicas.map((r, i) => {
      const rx = startX + i * spacing;
      return `<line x1="${px}" y1="${py + 28}" x2="${rx}" y2="128" stroke="${statusColor(r.status)}" stroke-width="2" ${r.status === 'down' ? 'stroke-dasharray="5 5"' : ''} />`;
    }).join('');
    const repNodesSvg = replicas.map((r, i) => {
      const rx = startX + i * spacing;
      return `<g>
        <rect x="${rx - 90}" y="128" width="180" height="66" rx="2" fill="${statusFill(r.status)}" stroke="${statusColor(r.status)}" stroke-width="1.6"/>
        <text x="${rx}" y="150" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="12" font-weight="700" fill="#11161C">${esc(r.node_id)}</text>
        <text x="${rx}" y="167" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="10.5" fill="#434C56">${esc(r.status)} · v${r.version} · lag ${r.lag_versions}</text>
        <text x="${rx}" y="183" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="10.5" fill="#11161C" font-weight="700">${r.served_reads} ${r.served_reads === 1 ? 'read' : 'reads'} (${r.avg_latency_ms} ms)</text>
      </g>`;
    }).join('');
    const packetLayer = replicas.map((r, i) => {
      const rx = startX + i * spacing;
      return `<circle class="packet-dot" data-pkt="${esc(r.node_id)}" cx="${px}" cy="${py + 28}" r="5" fill="#224B8F" stroke="#FAF9F6" stroke-width="2" data-cx="${px}" data-cy="${py + 28}" data-tx="${rx}" data-ty="128"/>`;
    }).join('');

    $('cluster-svg-wrap').innerHTML = `
      <svg id="cluster-topo-svg" viewBox="0 0 ${w} ${h}" width="100%" style="max-width:780px;display:block;margin:0 auto" role="img" aria-label="Primary and read replica cluster topology">
        ${lines}${packetLayer}
        <g>
          <rect x="${px - 108}" y="${py - 28}" width="216" height="56" rx="2" fill="#171B20"/>
          <text x="${px}" y="${py - 4}" text-anchor="middle" font-family="Bahnschrift, Segoe UI, sans-serif" font-size="13" font-weight="700" fill="#FFFFFF">PRIMARY / WRITER</text>
          <text x="${px}" y="${py + 14}" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="10.5" fill="#CBD5E1">v${primary.version} · ${primary.served_reads} ${primary.served_reads === 1 ? 'read' : 'reads'} · ${esc(cl.replication_mode)}</text>
        </g>
        ${repNodesSvg}
      </svg>`;

    $('cluster-table-wrap').innerHTML = `
      <div class="table-wrap"><table>
        <thead><tr><th>Node</th><th>Role</th><th>Status</th><th class="num">Version</th><th class="num">Lag</th><th class="num">Reads</th><th class="num">Avg Latency</th><th>Control</th></tr></thead>
        <tbody>${nodes.map((n) => {
          const pCls = n.status === 'healthy' ? 'pill-ok' : n.status === 'lagging' ? 'pill-warn' : 'pill-err';
          const ctrl = n.role === 'primary'
            ? '<span class="stat-note">always on</span>'
            : n.status === 'down'
              ? `<button class="btn btn-sm btn-primary" data-node="${esc(n.node_id)}" data-action="restart" type="button">Restart &amp; Catch Up</button>`
              : `<button class="btn btn-sm btn-danger" data-node="${esc(n.node_id)}" data-action="stop" type="button">Stop Node</button>`;
          return `<tr>
            <td class="mono"><strong>${esc(n.node_id)}</strong></td>
            <td>${esc(n.role)}</td>
            <td><span class="pill ${pCls}">${esc(n.status)}</span></td>
            <td class="num">v${n.version}</td>
            <td class="num">${n.lag_versions}</td>
            <td class="num">${n.served_reads}</td>
            <td class="num">${n.avg_latency_ms} ms</td>
            <td>${ctrl}</td>
          </tr>`;
        }).join('')}</tbody>
      </table></div>`;

    $('cluster-table-wrap').querySelectorAll('[data-node]').forEach((btn) => {
      btn.addEventListener('click', () => toggleReplicaNode(btn.dataset.node, btn.dataset.action));
    });
  }

  // ── Benchmarks View ──
  function barTone(kind) {
    if (kind === 'disk-sqlite') return 'baseline';
    if (kind === 'vectorized' || kind === 'hnsw' || kind === 'quantized_int8' || kind === 'binary_hamming' || kind === 'query-cache') return 'fast';
    return 'primary';
  }

  function renderBenchmark(b) {
    if (!b || !b.results || !$('bench-lat-chart')) return;
    $('btn-copy-md').disabled = false;
    $('bench-meta').textContent = `${b.config.num_vectors} vectors · ${b.config.dim}d · ${b.config.num_queries} queries · k=${b.config.k}`;

    const minLatLog = Math.log10(Math.min(...b.results.map((r) => Math.max(r.latency_p50_ms, 0.0001))) * 0.5);
    const maxLatLog = Math.log10(Math.max(...b.results.map((r) => r.latency_p50_ms), 0.01));
    const latSpan = Math.max(maxLatLog - minLatLog, 0.1);
    $('bench-lat-chart').className = 'chart-list';
    $('bench-lat-chart').innerHTML = b.results.map((r) => {
      const pct = Math.max(4, Math.min(100, ((Math.log10(Math.max(r.latency_p50_ms, 0.0001)) - minLatLog) / latSpan) * 100));
      return `<div class="chart-row"><span class="chart-label" title="${esc(r.engine)}">${esc(r.engine)}</span><div class="chart-track"><div class="chart-bar ${barTone(r.kind)}" style="width:${pct}%"></div></div><span class="chart-val">${r.latency_p50_ms} ms</span></div>`;
    }).join('');

    const minQpsLog = Math.log10(Math.max(10, Math.min(...b.results.map((r) => Math.max(r.throughput_qps, 1))) * 0.5));
    const maxQpsLog = Math.log10(Math.max(...b.results.map((r) => r.throughput_qps), 100));
    const qpsSpan = Math.max(maxQpsLog - minQpsLog, 0.1);
    $('bench-qps-chart').className = 'chart-list';
    $('bench-qps-chart').innerHTML = b.results.map((r) => {
      const pct = Math.max(4, Math.min(100, ((Math.log10(Math.max(r.throughput_qps, 1)) - minQpsLog) / qpsSpan) * 100));
      return `<div class="chart-row"><span class="chart-label" title="${esc(r.engine)}">${esc(r.engine)}</span><div class="chart-track"><div class="chart-bar ${barTone(r.kind)}" style="width:${pct}%"></div></div><span class="chart-val">${r.throughput_qps.toLocaleString()}</span></div>`;
    }).join('');

    const maxMem = Math.max(...b.results.map((r) => r.memory_kb), 1);
    $('bench-mem-chart').className = 'chart-list';
    $('bench-mem-chart').innerHTML = b.results.map((r) => {
      const pct = Math.max(2, (r.memory_kb / maxMem) * 100);
      return `<div class="chart-row"><span class="chart-label" title="${esc(r.engine)}">${esc(r.engine)}</span><div class="chart-track"><div class="chart-bar ${barTone(r.kind)}" style="width:${pct}%"></div></div><span class="chart-val">${r.memory_kb} KB</span></div>`;
    }).join('');

    const paretoWrap = $('bench-pareto-wrap');
    if (paretoWrap) {
      const W = 740, H = 264, padL = 58, padR = 30, padT = 24, padB = 42;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const xs = b.results.map((r) => Math.log10(Math.max(r.speedup_vs_sqlite_p50, 0.5)));
      const ys = b.results.map((r) => Math.log10(Math.max(r.memory_kb, 1)));
      const minX = Math.min(...xs) - 0.28, maxX = Math.max(...xs) + 0.36;
      const minY = Math.min(...ys) - 0.22, maxY = Math.max(...ys) + 0.22;
      const mapX = (v) => padL + ((Math.log10(Math.max(v, 0.5)) - minX) / Math.max(maxX - minX, 0.1)) * plotW;
      const mapY = (v) => padT + ((Math.log10(Math.max(v, 1)) - minY) / Math.max(maxY - minY, 0.1)) * plotH;
      const colorFor = (kind) => kind === 'disk-sqlite' ? '#6B7178' : barTone(kind) === 'fast' ? '#1D6A54' : '#224B8F';
      const shortName = (n) => n.replace('MemCloud ', '').replace(' Disk Baseline', '');
      const labelRules = {
        'disk-sqlite': { dx: 0, dy: -13, anchor: 'middle' },
        linear: { dx: -10, dy: -9, anchor: 'end' },
        kdtree: { dx: 11, dy: 14, anchor: 'start' },
        lsh: { dx: 11, dy: 4, anchor: 'start' },
        hnsw: { dx: 11, dy: -10, anchor: 'start' },
        vectorized: { dx: -12, dy: 4, anchor: 'end' },
        quantized_int8: { dx: -12, dy: -6, anchor: 'end' },
        binary_hamming: { dx: 0, dy: -13, anchor: 'middle' },
        'query-cache': { dx: -12, dy: 4, anchor: 'end' },
      };
      const placed = b.results.map((r) => {
        const cx = mapX(r.speedup_vs_sqlite_p50), cy = mapY(r.memory_kb);
        const rule = labelRules[r.kind] || { dx: 10, dy: 4, anchor: 'start' };
        return { r, cx, cy, lx: cx + rule.dx, ly: cy + rule.dy, anchor: rule.anchor };
      });
      for (let i = 0; i < placed.length; i++) {
        for (let j = i + 1; j < placed.length; j++) {
          const a = placed[i], p2 = placed[j];
          if (Math.abs(a.ly - p2.ly) < 14 && Math.abs(a.lx - p2.lx) < 92) {
            p2.ly = p2.ly >= a.ly ? a.ly + 16 : a.ly - 16;
          }
        }
      }
      const pts = placed.map(({ r, cx, cy, lx, ly, anchor }, idx) => {
        const rad = r.kind === 'quantized_int8' || r.kind === 'vectorized' || r.kind === 'hnsw' ? 8 : 6;
        return `<g class="pareto-dot" data-pidx="${idx}">
          <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${rad}" fill="${colorFor(r.kind)}" stroke="#FFFFFF" stroke-width="2"/>
          <text x="${lx.toFixed(1)}" y="${Math.max(padT + 13, Math.min(H - padB - 6, ly)).toFixed(1)}" text-anchor="${anchor}" font-size="11.5" font-weight="600" fill="#11161C">${esc(shortName(r.engine))}</text>
        </g>`;
      }).join('');

      paretoWrap.className = 'pareto-stage';
      paretoWrap.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;display:block;margin:0 auto" role="img" aria-label="Sweet spot chart comparing speed versus size">
          <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#FAF9F6" stroke="#C9CBC7"/>
          <rect x="${padL + plotW * 0.52}" y="${padT}" width="${plotW * 0.48}" height="${plotH * 0.52}" fill="#EDF5F2" opacity="0.9"/>
          <text x="${W - padR - 10}" y="${padT + 18}" text-anchor="end" font-size="10.5" font-weight="700" fill="#155342">OPTIMAL ZONE (FASTER + SMALLER)</text>
          <text x="${padL + plotW / 2}" y="${H - 12}" text-anchor="middle" font-size="11.5" fill="#434C56">Speedup vs SQLite Baseline (log scale → faster)</text>
          <text x="16" y="${padT + plotH / 2}" text-anchor="middle" font-size="11.5" fill="#434C56" transform="rotate(-90 16 ${padT + plotH / 2})">Size KB (log scale ↑ smaller)</text>
          ${pts}
        </svg>
        <div class="pareto-tooltip" id="pareto-tip">Hover any dot to inspect exact Recall@k, p50 latency, QPS, and storage footprint.</div>`;

      paretoWrap.querySelectorAll('[data-pidx]').forEach((el) => {
        el.addEventListener('mouseenter', () => {
          const r = b.results[Number(el.dataset.pidx)];
          $('pareto-tip').innerHTML = `<strong>${esc(r.engine)}</strong> · <strong>${r.speedup_vs_sqlite_p50}×</strong> faster (${r.latency_p50_ms} ms p50) · <strong>${r.throughput_qps.toLocaleString()} QPS</strong> · <strong>${r.memory_kb} KB</strong> · Recall@k <strong>${r.recall_at_k_pct}%</strong>`;
        });
      });
    }

    $('bench-table-wrap').className = '';
    $('bench-table-wrap').innerHTML = `
      <div class="table-wrap"><table>
        <thead><tr><th>Engine</th><th>Metric</th><th class="num">Build (ms)</th><th class="num">p50 (ms)</th><th class="num">p95 (ms)</th><th class="num">QPS</th><th class="num">Speedup</th><th class="num">Recall@k</th><th class="num">Footprint</th></tr></thead>
        <tbody>${b.results.map((r) => `<tr>
          <td><strong>${esc(r.engine)}</strong></td>
          <td class="mono">${esc(r.metric)}</td>
          <td class="num">${r.build_time_ms}</td>
          <td class="num">${r.latency_p50_ms}</td>
          <td class="num">${r.latency_p95_ms}</td>
          <td class="num">${r.throughput_qps.toLocaleString()}</td>
          <td class="num"><strong>${r.speedup_vs_sqlite_p50}×</strong></td>
          <td class="num">${r.recall_at_k_pct}%</td>
          <td class="num">${r.memory_kb} KB</td>
        </tr>`).join('')}</tbody>
      </table></div>`;
  }

  function renderRestartProof(res) {
    const chk = res.consistency_check || {};
    const ok = chk.checked ? chk.consistent === true : true;
    const wrap = $('restart-proof-wrap');
    if (!wrap) return;
    wrap.className = '';
    wrap.innerHTML = `
      <div class="proof-box ${ok ? '' : 'fail'}">
        <div class="proof-row"><strong>Status</strong><span>${ok ? 'Consistent read verified' : 'Mismatch detected'}</span></div>
        <div class="proof-row"><span>Recovered Version</span><span class="mono">v${res.recovered_version}</span></div>
        <div class="proof-row"><span>SHA-256 Verified</span><span>${res.checksum_verified ? 'Yes' : 'No'} <span class="mono">(${esc(res.checksum_sha256.slice(0, 12))}…)</span></span></div>
        <div class="proof-row"><span>State During Crash</span><span class="mono">${res.wiped_counts_during_crash.chunks} chunks in RAM</span></div>
        <div class="proof-row"><span>Restored State</span><span class="mono">${res.restored_counts.chunks} chunks · ${res.restored_counts.indices} indices</span></div>
        <div class="proof-row"><span>Recovery Time</span><span class="tabular"><strong>${res.recovery_time_ms} ms</strong></span></div>
        ${chk.checked ? `<div class="proof-row"><span>Top-k ID Match</span><span>${chk.consistent ? `EXACT (${chk.top_k_after.length} IDs identical)` : 'DIFF'}</span></div>` : ''}
      </div>`;
  }

  // ── Search Lab Radar ──
  function renderCosineRadar(items, metric) {
    const canvas = $('cosine-radar-canvas');
    if (!canvas || !canvas.getContext) return;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(220, rect.width || 360);
    const h = Math.max(220, rect.height || 268);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = '#F1F0EC';
    ctx.fillRect(0, 0, w, h);
    const cx = w / 2, cy = h / 2, maxR = Math.min(w, h) * 0.42;

    [0.25, 0.5, 0.75, 1.0].forEach((frac) => {
      ctx.beginPath();
      ctx.arc(cx, cy, maxR * frac, 0, Math.PI * 2);
      ctx.strokeStyle = frac === 1 ? '#B2B5B2' : '#D5D6D2';
      ctx.lineWidth = frac === 1 ? 1.2 : 1;
      ctx.stroke();
    });
    ctx.strokeStyle = '#D5D6D2';
    ctx.beginPath();
    ctx.moveTo(cx - maxR, cy); ctx.lineTo(cx + maxR, cy);
    ctx.moveTo(cx, cy - maxR); ctx.lineTo(cx, cy + maxR);
    ctx.stroke();

    ctx.fillStyle = '#224B8F';
    ctx.fillRect(cx - 5, cy - 5, 10, 10);
    ctx.fillStyle = '#14181E';
    ctx.font = '700 10px ui-monospace, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('QUERY', cx, cy + 19);

    if (!items || !items.length) return;
    const scores = items.map((i) => i.score);
    const maxS = Math.max(...scores, 0.001), minS = Math.min(...scores, 0);
    const span = Math.max(maxS - minS, 0.08);
    items.forEach((it, idx) => {
      const normSim = Math.max(0, Math.min(1, (it.score - minS) / span));
      const r = maxR * (0.24 + (1 - normSim) * 0.72);
      const ang = (idx / items.length) * Math.PI * 2 - Math.PI / 2;
      const px = cx + Math.cos(ang) * r, py = cy + Math.sin(ang) * r;
      ctx.strokeStyle = idx === 0 ? 'rgba(29,106,84,0.82)' : 'rgba(20,24,30,0.18)';
      ctx.lineWidth = idx === 0 ? 1.8 : 1;
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(px, py); ctx.stroke();
      ctx.fillStyle = idx === 0 ? '#1D6A54' : '#14181E';
      ctx.beginPath(); ctx.arc(px, py, idx === 0 ? 6 : 4.5, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#11161C';
      ctx.font = '700 10px ui-monospace, Menlo, monospace';
      ctx.textAlign = 'left';
      ctx.fillText(`#${idx + 1}`, px + 8, py + 3);
    });
    if ($('radar-readout')) {
      const top = items[0];
      $('radar-readout').innerHTML = `<strong>#1 Match:</strong> score <strong>${top.score.toFixed(4)}</strong> (${esc(metric)}) — "${esc((top.text || '').slice(0, 56))}…"`;
    }
  }

  // ── Core Action Handlers ──
  async function handleSeedDemo() {
    const btn = $('btn-seed-demo');
    btn.disabled = true;
    btn.textContent = 'Loading…';
    try {
      const res = await api('/memcloud/demo/seed', { method: 'POST', body: JSON.stringify({ num_vectors: 240, dim: 32 }) });
      toast(res.seeded ? 'Demo dataset loaded, indexed & replicated!' : res.message, 'ok');
      await refreshOverview(true);
      await refreshVersions();
    } catch (err) {
      toast(err.message, 'err');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Load Demo';
    }
  }

  async function handleRestart() {
    const btn = $('btn-run-restart-here');
    if (btn) btn.disabled = true;
    try {
      const res = await api('/memcloud/restart', { method: 'POST', body: JSON.stringify({}) });
      renderRestartProof(res);
      switchView('versions');
      toast(`Recovered v${res.recovered_version} in ${res.recovery_time_ms} ms`, 'ok');
      await refreshOverview(true);
      await refreshVersions();
    } catch (err) {
      toast(err.message, 'err');
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function handleQuery(e) {
    e.preventDefault();
    const libId = $('q-library').value;
    if (!libId) return toast('Load the demo dataset first', 'err');
    const btn = $('btn-run-query');
    btn.disabled = true;
    try {
      const lib = (state.overview?.libraries || []).find((l) => l.id === libId);
      const dim = lib?.embedding_dim || 32;
      let vector = state.lastVector;
      if (!vector || vector.length !== dim) {
        const emb = await api('/memcloud/embed-local', { method: 'POST', body: JSON.stringify({ text: $('q-text').value.trim() || 'cloud dataset', dim }) });
        vector = emb.embedding;
      }
      const filters = {};
      if ($('q-cat').value) filters.category = $('q-cat').value;
      if ($('q-region').value) filters.region = $('q-region').value;
      if ($('q-tier').value) filters.tier = $('q-tier').value;
      const where = [];
      const pf = $('q-pred-field')?.value, po = $('q-pred-op')?.value, pv = $('q-pred-val')?.value?.trim();
      if (pf && po && pv) where.push({ field: pf, op: po, value: po === 'in' ? pv.split(',').map((s) => s.trim()).filter(Boolean) : pv });

      const res = await api(`/libraries/${libId}/chunks/search`, {
        method: 'POST',
        body: JSON.stringify({ vector, k: Number($('q-k').value) || 6, metadata_filters: filters, where, filter_mode: $('q-filter-mode').value, routing: $('q-routing').value, use_cache: $('q-use-cache').checked }),
      });
      const qp = res.query_plan;
      $('qp-status').textContent = qp.cache_hit ? 'Cache Hit' : 'Executed';
      $('qp-status').className = `pill ${qp.cache_hit ? 'pill-ok' : 'pill-accent'}`;
      $('qp-wrap').className = 'kv-grid';
      $('qp-wrap').innerHTML = `
        <div class="kv-item"><span class="stat-label">Latency</span><span class="kv-val">${qp.execution_time_ms} ms</span></div>
        <div class="kv-item"><span class="stat-label">Served By</span><span class="kv-val mono">${esc(qp.served_by_node)}</span></div>
        <div class="kv-item"><span class="stat-label">Version</span><span class="kv-val">v${qp.data_version}</span></div>
        <div class="kv-item"><span class="stat-label">Algorithm</span><span class="kv-val mono">${esc(qp.algorithm)}</span></div>
        <div class="kv-item"><span class="stat-label">Backend</span><span class="kv-val mono" style="font-size:11px;white-space:nowrap">${esc(qp.backend || 'pure-python')}</span></div>
        <div class="kv-item"><span class="stat-label">Scanned</span><span class="kv-val">${qp.candidates_scanned}</span></div>
        <div class="kv-item"><span class="stat-label">Filter Mode</span><span class="kv-val mono" style="font-size:12px">${esc(qp.filter_mode)}</span></div>
        <div class="kv-item"><span class="stat-label">Posting Lists</span><span class="kv-val">${qp.posting_lists_touched ?? 0}</span></div>
        <div class="kv-item"><span class="stat-label">Filter Matched</span><span class="kv-val">${qp.filter_matched_count ?? 'all'}</span></div>`;

      const items = res.results || [];
      $('q-results-meta').textContent = `${items.length} result${items.length === 1 ? '' : 's'} · ${res.algorithm}/${res.metric}`;
      renderCosineRadar(items, res.metric);
      $('q-results-wrap').className = items.length ? '' : 'empty-state';
      $('q-results-wrap').innerHTML = items.length
        ? `<div class="table-wrap"><table>
            <thead><tr><th>#</th><th class="num">Score</th><th>Text</th><th>Metadata</th><th>Chunk ID</th></tr></thead>
            <tbody>${items.map((it, i) => `<tr>
              <td class="num">${i + 1}</td>
              <td class="num"><strong>${it.score.toFixed(4)}</strong></td>
              <td>${esc(it.text)}</td>
              <td class="mono">${Object.entries(it.metadata || {}).map(([k, v]) => `<span class="pill pill-neutral">${esc(k)}=${esc(v)}</span>`).join(' ')}</td>
              <td class="mono">${esc(it.chunk_id.slice(0, 8))}</td>
            </tr>`).join('')}</tbody>
          </table></div>`
        : 'No chunks matched the query and metadata filters.';
      refreshOverview(false);
    } catch (err) {
      toast(err.message, 'err');
    } finally {
      btn.disabled = false;
    }
  }

  // ── Bind All UI Events ──
  $('brand-home')?.addEventListener('click', (e) => { e.preventDefault(); switchView('overview'); });
  document.querySelectorAll('.nav-item').forEach((btn) => btn.addEventListener('click', () => switchView(btn.dataset.view)));
  document.querySelectorAll('.mode-tab').forEach((btn) => btn.addEventListener('click', () => setStageMode(btn.dataset.mode)));
  $('btn-dismiss-error')?.addEventListener('click', clearError);
  $('btn-seed-demo')?.addEventListener('click', handleSeedDemo);
  $('btn-run-restart-here')?.addEventListener('click', handleRestart);
  $('btn-close-insp')?.addEventListener('click', closeInspector);

  $('stage-explode')?.addEventListener('input', (e) => {
    state.engine3d?.setExplode(Number(e.target.value) / 100);
  });
  $('btn-auto-rotate')?.addEventListener('click', (e) => {
    const next = e.currentTarget.getAttribute('aria-pressed') !== 'true';
    e.currentTarget.setAttribute('aria-pressed', next ? 'true' : 'false');
    e.currentTarget.classList.toggle('active', next);
    state.engine3d?.setAutoRotate(next);
  });
  $('btn-reset-cam')?.addEventListener('click', () => state.engine3d?.resetCamera());

  $('btn-stage-action')?.addEventListener('click', async () => {
    if (state.stageMode === 'stack') { switchView('race'); setTimeout(() => $('btn-start-race')?.click(), 80); }
    else if (state.stageMode === 'compress') {
      const btn = $('btn-stage-action');
      btn.disabled = true; btn.textContent = 'Running…';
      try {
        const res = await api('/memcloud/benchmarks/run', { method: 'POST', body: JSON.stringify({ num_vectors: 500, dim: 32, num_queries: 40, k: 10 }) });
        state.lastBenchmark = res;
        state.engine3d?.updateBenchmark(res);
        updateStageTelemetry(res);
        renderBenchmark(res);
        toast(`Re-measured: SIMD ${res.highlights.simd_speedup_x}× · INT8 ${res.highlights.int8_smaller_than_sqlite_x}× smaller`, 'ok');
      } catch (err) { toast(err.message, 'err'); }
      finally { btn.disabled = false; btn.textContent = 'Re-run Benchmark'; }
    }
    else if (state.stageMode === 'vectors') run3DVectorSearch(null);
    else if (state.stageMode === 'cluster') run3DBurst();
    else if (state.stageMode === 'crash') run3DCrash();
  });

  $('btn-stage-secondary')?.addEventListener('click', async () => {
    if (state.stageMode === 'cluster') {
      try {
        for (const n of state.cluster?.nodes || []) {
          if (n.role !== 'primary' && n.status === 'down') {
            await api(`/memcloud/cluster/nodes/${n.node_id}/restart`, { method: 'POST' });
          }
        }
        const res = await api('/memcloud/cluster/sync', { method: 'POST' });
        state.cluster = res.topology;
        state.engine3d?.updateCluster(res.topology);
        renderCluster(res.topology);
        renderTopbar({ current_version: state.overview?.current_version ?? 0, cluster: res.topology });
        toast('All 3 replicas online and synced!', 'ok');
      } catch (err) { toast(err.message, 'err'); }
    } else if (state.stageMode === 'crash') {
      switchView('versions');
    }
  });

  $('query-form')?.addEventListener('submit', handleQuery);
  $('q-text')?.addEventListener('input', () => { state.lastVector = null; });
  $('q-library')?.addEventListener('change', (e) => { state.selectedLibId = e.target.value; state.lastVector = null; });
  $('btn-sample-query')?.addEventListener('click', async () => {
    const libId = $('q-library').value;
    if (!libId) return;
    try {
      const chunks = await api(`/libraries/${libId}/chunks`);
      if (!chunks.length) return toast('Library has no chunks yet', 'err');
      state.lastVector = chunks[0].embedding;
      $('q-text').value = `[vector from chunk: ${chunks[0].text.slice(0, 48)}…]`;
      toast('Loaded first chunk vector', 'ok');
    } catch (err) { toast(err.message, 'err'); }
  });
  $('btn-rebuild-index')?.addEventListener('click', async () => {
    const libId = $('q-library').value;
    if (!libId) return;
    try {
      const res = await api(`/libraries/${libId}/index`, { method: 'PUT', body: JSON.stringify({ algorithm: $('q-algo').value, metric: $('q-metric').value }) });
      toast(`Index rebuilt: ${res.algorithm}/${res.metric} (${res.chunk_count} chunks)`, 'ok');
      refreshOverview(false);
    } catch (err) { toast(err.message, 'err'); }
  });

  $('btn-apply-mem')?.addEventListener('click', async () => {
    try {
      const res = await api('/memcloud/memory/policy', { method: 'POST', body: JSON.stringify({ limit_bytes: Math.max(16, Number($('mem-limit-kb').value) || 65536) * 1024, policy: $('mem-policy-select').value }) });
      renderMemory(res); toast(`Updated policy: ${res.policy}, limit ${fmtBytes(res.bytes_limit)}`, 'ok'); refreshOverview(false);
    } catch (err) { toast(err.message, 'err'); }
  });
  $('btn-manual-evict')?.addEventListener('click', async () => {
    try {
      const res = await api('/memcloud/memory/evict', { method: 'POST' });
      const freed = (res.evicted || []).reduce((s, e) => s + e.bytes_freed, 0);
      renderMemory({ ...res.stats, query_cache: res.query_cache });
      toast(freed > 0 ? `Evicted ${res.evicted.length} cache entries (${fmtBytes(freed)})` : 'No cold cache entries to evict', 'ok');
      refreshOverview(false);
    } catch (err) { toast(err.message, 'err'); }
  });
  $('btn-spill-cold')?.addEventListener('click', async () => {
    try {
      const res = await api('/memcloud/memory/spill', { method: 'POST', body: JSON.stringify({ max_chunks: 100 }) });
      renderMemory({ ...res.stats, query_cache: res.query_cache });
      toast(res.spilled_count > 0 ? `Spilled ${res.spilled_count} cold vectors (${fmtBytes(res.bytes_freed)} freed)` : 'No hot vectors to spill', 'ok');
      refreshOverview(false);
    } catch (err) { toast(err.message, 'err'); }
  });
  $('btn-probe-live')?.addEventListener('click', async () => {
    try {
      const res = await api('/memcloud/cluster/live-probe');
      const wrap = $('live-probe-wrap');
      wrap.classList.remove('hidden');
      wrap.innerHTML = !res.configured
        ? `<strong>External multi-process cluster not configured:</strong> <span class="mono">${esc(res.message)}</span>`
        : `<strong>Live OS-Process Replicas:</strong> ${(res.nodes || []).map((n) => n.reachable ? `<span class="pill pill-ok mono">${esc(n.node_id)} PID ${n.pid} · v${n.current_version} · ${n.rtt_ms}ms</span>` : `<span class="pill pill-err mono">${esc(n.url)} unreachable</span>`).join(' ')}`;
    } catch (err) { toast(err.message, 'err'); }
  });

  // Live SSE Race
  let activeRaceES = null;
  $('btn-start-race')?.addEventListener('click', () => {
    if (activeRaceES) { activeRaceES.close(); activeRaceES = null; }
    const btn = $('btn-start-race');
    btn.disabled = true;
    $('race-status').textContent = 'Racing…'; $('race-status').className = 'pill pill-accent';
    $('race-summary').classList.add('hidden');
    ['sqlite', 'simd', 'int8', 'cache'].forEach((k) => { $(`race-bar-${k}`).style.width = '0%'; $(`race-ms-${k}`).textContent = '0.00 ms'; });
    ['simd', 'int8', 'cache'].forEach((k) => { const p = $(`race-spd-${k}`); if (p) { p.classList.add('hidden'); p.textContent = ''; } });

    const es = new EventSource(`/memcloud/race/stream?num_vectors=${$('race-vectors').value}&dim=32&num_queries=${$('race-queries').value}&k=10`);
    activeRaceES = es; let raceDone = false;
    es.addEventListener('start', (e) => {
      const d = JSON.parse(e.data);
      $('race-kb-sqlite').textContent = `${d.sizes_kb.sqlite} KB disk`;
      $('race-kb-simd').textContent = `${d.sizes_kb.simd} KB RAM`;
      $('race-kb-int8').textContent = `${d.sizes_kb.int8} KB RAM`;
    });
    es.addEventListener('tick', (e) => {
      const d = JSON.parse(e.data);
      const qPct = (d.query / d.total_queries) * 100;
      const sqlMs = Math.max(d.cumulative_ms.sqlite, 0.01);
      $('race-status').textContent = `Query ${d.query}/${d.total_queries}`;
      const logWidth = (ms) => Math.max(3, Math.min(100, (Math.log10(1 + ms * 2) / Math.log10(1 + sqlMs * 2)) * qPct));
      $('race-bar-sqlite').style.width = `${qPct}%`;
      $('race-bar-simd').style.width = `${logWidth(d.cumulative_ms.simd)}%`;
      $('race-bar-int8').style.width = `${logWidth(d.cumulative_ms.int8)}%`;
      $('race-bar-cache').style.width = `${logWidth(d.cumulative_ms.cache)}%`;
      $('race-ms-sqlite').textContent = `${d.cumulative_ms.sqlite.toFixed(2)} ms`;
      $('race-ms-simd').textContent = `${d.cumulative_ms.simd.toFixed(2)} ms`;
      $('race-ms-int8').textContent = `${d.cumulative_ms.int8.toFixed(2)} ms`;
      $('race-ms-cache').textContent = `${d.cumulative_ms.cache.toFixed(3)} ms`;
      [['race-spd-simd', d.cumulative_ms.simd], ['race-spd-int8', d.cumulative_ms.int8], ['race-spd-cache', d.cumulative_ms.cache]].forEach(([id, ms]) => {
        const el = $(id); if (!el || ms <= 0) return; el.textContent = `${(d.cumulative_ms.sqlite / ms).toFixed(1)}× faster`; el.classList.remove('hidden');
      });
    });
    es.addEventListener('done', (e) => {
      raceDone = true; const d = JSON.parse(e.data);
      setTimeout(() => { es.close(); activeRaceES = null; }, 0);
      btn.disabled = false; $('race-status').textContent = 'Finished'; $('race-status').className = 'pill pill-ok';
      const wrap = $('race-summary'); wrap.classList.remove('hidden');
      wrap.innerHTML = `<strong>Race Complete</strong> <span class="pill pill-ok">Float32 SIMD: ${d.speedup_simd_x}× faster · ${(d.sqlite_kb / d.simd_kb).toFixed(2)}× smaller</span> <span class="pill pill-ok">INT8 SQ8: ${d.speedup_int8_x}× faster · ${(d.sqlite_kb / d.int8_kb).toFixed(2)}× smaller</span>`;
      toast(`Race finished: SIMD ${d.speedup_simd_x}× faster`, 'ok');
    });
    es.onerror = () => { if (raceDone) return; es.close(); activeRaceES = null; btn.disabled = false; $('race-status').textContent = 'Error'; $('race-status').className = 'pill pill-err'; toast('Live race stream disconnected', 'err'); };
  });

  // MemSQL
  document.querySelectorAll('[data-sql]').forEach((chip) => chip.addEventListener('click', () => {
    document.querySelectorAll('[data-sql]').forEach((c) => { c.classList.remove('btn-primary'); c.classList.add('btn-ghost'); });
    chip.classList.remove('btn-ghost'); chip.classList.add('btn-primary'); $('memsql-input').value = chip.dataset.sql;
  }));
  $('memsql-form')?.addEventListener('submit', async (e) => {
    e.preventDefault(); const out = $('memsql-output');
    try {
      const res = await api('/memcloud/sql', { method: 'POST', body: JSON.stringify({ query: $('memsql-input').value }) });
      const p = res.plan || {};
      $('memsql-plan-line').textContent = `${p.operation || res.mode} · ${p.execution_time_ms ?? 0} ms · postings=${p.posting_lists_touched ?? 0} · v${p.data_version ?? 0}`;
      out.innerHTML = res.rows.length
        ? `<div class="table-wrap"><table ${res.columns.length <= 2 ? 'style="max-width:460px"' : ''}><thead><tr>${res.columns.map((c) => `<th>${esc(c)}</th>`).join('')}</tr></thead><tbody>${res.rows.map((r) => `<tr>${res.columns.map((c) => `<td>${esc(r[c] ?? '')}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`
        : '<div class="empty-state">Query returned 0 rows.</div>';
    } catch (err) { out.innerHTML = `<div class="proof-box fail"><strong>MemSQL Error:</strong> ${esc(err.message)}</div>`; }
  });

  // Tamper / Diff / Version / Cluster / Bench
  $('btn-tamper-demo')?.addEventListener('click', async () => {
    const v = state.versions?.current_version || state.overview?.current_version;
    if (!v) return toast('Commit a version first', 'err');
    try {
      const res = await api(`/memcloud/versions/${v}/tamper-demo`, { method: 'POST' });
      const wrap = $('tamper-result-wrap'); wrap.classList.remove('hidden');
      wrap.innerHTML = `<div class="proof-box fail"><div class="proof-row"><strong>Tamper Caught (HTTP ${res.http_status_on_reload})</strong><span>Original v${res.version} intact</span></div><div class="proof-row"><span>Expected SHA-256</span><span class="mono">${esc(res.expected_sha256.slice(0, 24))}…</span></div><div class="proof-row"><span>Actual SHA-256</span><span class="mono">${esc(res.actual_sha256.slice(0, 24))}…</span></div></div>`;
      toast(`Bitflip caught on v${res.version} copy (HTTP 409)`, 'ok');
    } catch (err) { toast(err.message, 'err'); }
  });
  $('btn-run-diff')?.addEventListener('click', async () => {
    try {
      const d = await api(`/memcloud/versions/diff?from_v=${Number($('diff-from').value) || 1}&to_v=${Number($('diff-to').value) || 2}`);
      $('diff-output').className = '';
      $('diff-output').innerHTML = `<div class="kv-grid"><div class="kv-item"><span class="stat-label">Chunks + / - / ~</span><span class="kv-val">+${d.chunks.added_count} / -${d.chunks.removed_count} / ~${d.chunks.modified_count}</span></div><div class="kv-item"><span class="stat-label">Documents + / - / ~</span><span class="kv-val">+${d.documents.added_count} / -${d.documents.removed_count} / ~${d.documents.modified_count}</span></div><div class="kv-item"><span class="stat-label">Libraries + / - / ~</span><span class="kv-val">+${d.libraries.added_count} / -${d.libraries.removed_count} / ~${d.libraries.modified_count}</span></div></div>`;
    } catch (err) { $('diff-output').className = ''; $('diff-output').innerHTML = `<div class="proof-box fail">${esc(err.message)}</div>`; }
  });
  $('version-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const v = await api('/memcloud/versions', { method: 'POST', body: JSON.stringify({ label: $('ver-label').value.trim() || undefined }) });
      $('ver-label').value = ''; toast(`Committed immutable v${v.version}`, 'ok'); await refreshOverview(false); await refreshVersions();
    } catch (err) { toast(err.message, 'err'); }
  });
  $('btn-apply-repl')?.addEventListener('click', async () => {
    try { const res = await api('/memcloud/cluster/config', { method: 'POST', body: JSON.stringify({ mode: $('cl-mode').value }) }); renderCluster(res); state.engine3d?.updateCluster(res); toast(`Mode set to ${res.replication_mode}`, 'ok'); }
    catch (err) { toast(err.message, 'err'); }
  });
  $('btn-sync-cluster')?.addEventListener('click', async () => {
    try { const res = await api('/memcloud/cluster/sync', { method: 'POST' }); renderCluster(res.topology); state.engine3d?.updateCluster(res.topology); toast(`Synced ${res.synced.length} replica(s)`, 'ok'); }
    catch (err) { toast(err.message, 'err'); }
  });
  $('btn-burst-reads')?.addEventListener('click', async () => {
    const libs = state.overview?.libraries || []; if (!libs.length) return toast('Load demo dataset first', 'err');
    const lib = libs[0];
    try {
      const emb = await api('/memcloud/embed-local', { method: 'POST', body: JSON.stringify({ text: 'cloud dataset shard read burst', dim: lib.embedding_dim || 32 }) });
      const res = await api('/memcloud/cluster/burst', { method: 'POST', body: JSON.stringify({ library_id: lib.id, vector: emb.embedding, k: 5, requests_count: 20, routing: 'round_robin' }) });
      renderCluster(res.topology); state.engine3d?.updateCluster(res.topology);
      const wrap = $('burst-result-wrap'); wrap.classList.remove('hidden');
      wrap.innerHTML = `<strong>20-read burst complete</strong> · Avg <strong class="tabular">${res.avg_latency_ms} ms</strong> ${Object.entries(res.distribution).map(([nid, cnt]) => `<span class="pill pill-accent mono">${esc(nid)}: ${cnt}</span>`).join(' ')}`;
      toast('Distributed 20-read burst completed', 'ok');
    } catch (err) { toast(err.message, 'err'); }
  });
  function renderAutoTune(res) {
    const summary = $('autotune-summary');
    const wrap = $('autotune-table-wrap');
    if (!summary || !wrap || !res) return;
    summary.classList.remove('hidden');
    if (res.qualified && res.selected) {
      const s = res.selected;
      summary.innerHTML = `<strong>Winner: ${esc(s.engine)}</strong> <span class="pill pill-ok">${esc(s.algorithm)} / ${esc(s.metric)}</span> <span class="pill pill-accent">p50 ${s.latency_p50_ms} ms</span> <span class="pill pill-accent">${s.throughput_qps.toLocaleString()} QPS</span> <span class="pill pill-neutral">${s.memory_kb} KB</span> <span class="pill pill-ok">Recall ${s.recall_at_k_pct}%</span>${res.applied_to_library ? ' <span class="pill pill-ok">Applied to library</span>' : ''}`;
    } else {
      const fb = res.closest_fallback;
      summary.innerHTML = `<strong>No candidate met all constraints</strong> <span>${esc(res.message)}</span>${fb ? ` <span class="pill pill-warn">Closest: ${esc(fb.engine)} (${fb.memory_kb} KB · ${fb.recall_at_k_pct}% recall)</span>` : ''}`;
    }

    const winnerAlgo = res.selected?.algorithm;
    wrap.className = '';
    wrap.innerHTML = `
      <div class="table-wrap"><table>
        <thead><tr><th>Engine</th><th>Algorithm</th><th>Metric</th><th>Backend</th><th class="num">p50 (ms)</th><th class="num">QPS</th><th class="num">Memory (KB)</th><th class="num">Recall@k</th><th>Status</th></tr></thead>
        <tbody>${(res.candidates || []).map((c) => {
          const isWinner = res.qualified && c.algorithm === winnerAlgo;
          const badge = isWinner
            ? '<span class="pill pill-ok">WINNER</span>'
            : c.qualifies
              ? '<span class="pill pill-accent">QUALIFIES</span>'
              : `<span class="pill pill-err" title="${esc(c.rejection_reason || '')}">REJECTED</span>`;
          return `<tr>
            <td><strong>${esc(c.engine)}</strong></td>
            <td class="mono">${esc(c.algorithm)}</td>
            <td class="mono">${esc(c.metric)}</td>
            <td class="mono">${esc(c.backend)}</td>
            <td class="num">${c.latency_p50_ms}</td>
            <td class="num">${c.throughput_qps.toLocaleString()}</td>
            <td class="num">${c.memory_kb} KB</td>
            <td class="num">${c.recall_at_k_pct}%</td>
            <td>${badge}${c.rejection_reason ? ` <span class="stat-note">${esc(c.rejection_reason)}</span>` : ''}</td>
          </tr>`;
        }).join('')}</tbody>
      </table></div>`;
  }

  $('autotune-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const btn = $('btn-run-autotune');
    btn.disabled = true;
    btn.textContent = 'Tuning…';
    try {
      const libId = $('at-library')?.value || null;
      const payload = {
        memory_limit_kb: Math.max(0.01, Number($('at-memory-kb').value) || 512),
        min_recall_pct: Math.max(0, Math.min(100, Number($('at-recall-pct').value) || 0)),
        metric: $('at-metric').value || 'cosine',
        library_id: libId || null,
        apply_to_library: Boolean($('at-apply')?.checked && libId),
      };
      const res = await api('/memcloud/autotune', { method: 'POST', body: JSON.stringify(payload) });
      renderAutoTune(res);
      toast(res.qualified && res.selected ? `Auto-Tuner selected ${res.selected.engine}` : 'Auto-Tuner found no qualifying index', res.qualified ? 'ok' : 'info');
      if (res.applied_to_library) await refreshOverview(false);
    } catch (err) {
      toast(err.message, 'err');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Run Auto-Tune';
    }
  });

  function saveApiKeyFromInput() {
    const val = ($('api-key-input')?.value || '').trim();
    try {
      if (val) localStorage.setItem(API_KEY_STORAGE, val);
      else localStorage.removeItem(API_KEY_STORAGE);
    } catch {
      // ignore storage restrictions
    }
    syncApiKeyControl();
    clearError();
    toast(val ? 'API key saved for protected actions' : 'API key cleared (open mode)', 'ok');
  }
  $('btn-api-key-save')?.addEventListener('click', saveApiKeyFromInput);
  $('api-key-input')?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      saveApiKeyFromInput();
    }
  });

  $('bench-form')?.addEventListener('submit', async (e) => {
    e.preventDefault(); const btn = $('btn-run-bench'); btn.disabled = true; btn.textContent = 'Running…';
    try {
      const res = await api('/memcloud/benchmarks/run', { method: 'POST', body: JSON.stringify({ num_vectors: Number($('b-vectors').value), dim: Number($('b-dim').value), num_queries: Number($('b-queries').value), k: Number($('b-k').value) || 10 }) });
      state.lastBenchmark = res; renderBenchmark(res); state.engine3d?.updateBenchmark(res); updateStageTelemetry(res);
      toast(`Benchmark complete: SIMD ${res.highlights.simd_speedup_x}× faster`, 'ok');
    } catch (err) { toast(err.message, 'err'); }
    finally { btn.disabled = false; btn.textContent = 'Run Benchmark'; }
  });
  $('btn-copy-md')?.addEventListener('click', async () => {
    const b = state.lastBenchmark; if (!b) return;
    const header = '| Engine | Metric | Build (ms) | p50 (ms) | p95 (ms) | QPS | Speedup vs SQLite | Recall@k | Footprint (KB) |\n|---|---|---:|---:|---:|---:|---:|---:|---:|';
    const rows = b.results.map((r) => `| ${r.engine} | ${r.metric} | ${r.build_time_ms} | ${r.latency_p50_ms} | ${r.latency_p95_ms} | ${r.throughput_qps} | ${r.speedup_vs_sqlite_p50}x | ${r.recall_at_k_pct}% | ${r.memory_kb} |`).join('\n');
    try { await navigator.clipboard.writeText(`${header}\n${rows}`); toast('Copied Markdown table', 'ok'); }
    catch { toast('Clipboard blocked', 'err'); }
  });

  // ── Command Palette (Ctrl+K / Cmd+K) & Shortcuts 1–7 ──
  const COMMANDS = [
    { label: '3D Engine · Stack', sub: '3D Mode', run: () => { switchView('overview'); setStageMode('stack'); } },
    { label: '3D Engine · Compress Monoliths', sub: '3D Mode', run: () => { switchView('overview'); setStageMode('compress'); } },
    { label: '3D Engine · Vector Embedding Space', sub: '3D Mode · PCA', run: () => { switchView('overview'); setStageMode('vectors'); } },
    { label: '3D Engine · Replica Failover Rack', sub: '3D Mode', run: () => { switchView('overview'); setStageMode('cluster'); } },
    { label: '3D Engine · Crash & Recovery', sub: '3D Mode', run: () => { switchView('overview'); setStageMode('crash'); } },
    { label: 'Live Race', sub: 'View · Key 2', run: () => switchView('race') },
    { label: 'Search Lab', sub: 'View · Key 3', run: () => switchView('query') },
    { label: 'Memory', sub: 'View · Key 4', run: () => switchView('memory') },
    { label: 'Recovery', sub: 'View · Key 5', run: () => switchView('versions') },
    { label: 'Cluster', sub: 'View · Key 6', run: () => switchView('cluster') },
    { label: 'Benchmarks', sub: 'View · Key 7', run: () => switchView('benchmarks') },
    { label: 'Load Demo Dataset', sub: 'Action', run: () => handleSeedDemo() },
    { label: 'Simulate 3D Crash', sub: 'Action', run: () => { switchView('overview'); setStageMode('crash'); run3DCrash(); } },
    { label: 'OpenAPI Docs', sub: '/docs', run: () => window.open('/docs', '_blank', 'noopener') },
  ];

  const palette = $('cmd-palette'), cmdInput = $('cmd-input'), cmdList = $('cmd-list');
  let cmdIdx = 0, filteredCmds = COMMANDS;
  function renderCmds() {
    if (!cmdList) return;
    cmdList.innerHTML = filteredCmds.length
      ? filteredCmds.map((c, i) => `<button class="cmd-item ${i === cmdIdx ? 'selected' : ''}" role="option" aria-selected="${i === cmdIdx}" data-cidx="${i}" type="button"><span>${esc(c.label)}</span><span class="cmd-item-sub">${esc(c.sub)}</span></button>`).join('')
      : '<div class="empty-state" style="margin:6px">No matching commands</div>';
    cmdList.querySelectorAll('[data-cidx]').forEach((el) => el.addEventListener('click', () => { const c = filteredCmds[Number(el.dataset.cidx)]; palette?.close(); c?.run(); }));
  }
  function openCmdPalette() {
    if (!palette?.showModal) return;
    cmdInput.value = ''; filteredCmds = COMMANDS; cmdIdx = 0; renderCmds(); palette.showModal();
    setTimeout(() => cmdInput.focus(), 10);
  }
  $('btn-open-cmd')?.addEventListener('click', openCmdPalette);
  palette?.addEventListener('click', (e) => { if (e.target === palette) palette.close(); });
  cmdInput?.addEventListener('input', () => {
    const q = cmdInput.value.trim().toLowerCase();
    filteredCmds = COMMANDS.filter((c) => c.label.toLowerCase().includes(q) || c.sub.toLowerCase().includes(q));
    cmdIdx = 0; renderCmds();
  });
  cmdInput?.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); cmdIdx = (cmdIdx + 1) % Math.max(filteredCmds.length, 1); renderCmds(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); cmdIdx = (cmdIdx - 1 + Math.max(filteredCmds.length, 1)) % Math.max(filteredCmds.length, 1); renderCmds(); }
    else if (e.key === 'Enter' && filteredCmds[cmdIdx]) { e.preventDefault(); palette.close(); filteredCmds[cmdIdx].run(); }
  });

  const VIEW_KEYS = ['overview', 'race', 'query', 'memory', 'versions', 'cluster', 'benchmarks'];
  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault(); palette?.open ? palette.close() : openCmdPalette(); return;
    }
    const tag = (document.activeElement?.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea' || tag === 'select' || palette?.open) return;
    const n = Number(e.key);
    if (n >= 1 && n <= 7 && !e.ctrlKey && !e.metaKey && !e.altKey) switchView(VIEW_KEYS[n - 1]);
  });

  // Boot
  syncApiKeyControl();
  init3DEngine();
  setStageMode('stack');
  refreshOverview(false);
})();
