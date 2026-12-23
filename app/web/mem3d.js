/* ══════════════════════════════════════════════════════════════
   MemCloud 3D Studio Engine — Collector's Hardware Edition
   Zero-dependency real-time interactive 3D studio maquette.
     - Medium-format warm limestone infinity-cove cyclorama + micro film grain
     - Real extruded 3D anodized turntable plinth with degree engravings
     - Blinn-Phong three-point softbox lighting & directional brushed sheen
     - Machined chamfer bands, recessed dual-ring corner socket fasteners
     - Optical sapphire glass with softbox reflection & subtle moving caustic
     - Spring-damped hover elevation & dynamic 3-layer AO contact shadows
     - True power-iteration 3D PCA embedding space & outer-rail CAD callouts
   ══════════════════════════════════════════════════════════════ */
(() => {
  'use strict';

  const TAU = Math.PI * 2;
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const norm3 = (v) => {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
  };
  const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross3 = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];

  function hexToRgb(hex) {
    const h = hex.replace('#', '');
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }

  function rgbStr(hex, shade, spec = 0, alpha = 1) {
    const [cr, cg, cb] = hexToRgb(hex);
    const r = clamp(Math.round(cr * shade + spec * 250), 0, 255);
    const g = clamp(Math.round(cg * shade + spec * 248), 0, 255);
    const b = clamp(Math.round(cb * shade + spec * 244), 0, 255);
    return alpha >= 0.999 ? `rgb(${r},${g},${b})` : `rgba(${r},${g},${b},${alpha})`;
  }

  function pointInPoly(px, py, pts) {
    let inside = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const xi = pts[i].x, yi = pts[i].y, xj = pts[j].x, yj = pts[j].y;
      const hit = ((yi > py) !== (yj > py)) && (px < ((xj - xi) * (py - yi)) / ((yj - yi) || 1e-6) + xi);
      if (hit) inside = !inside;
    }
    return inside;
  }

  // Deterministic 3D PCA projection via power iteration
  function computePCA3D(vectors) {
    const n = vectors.length;
    if (!n) return [];
    const dim = vectors[0].length;
    const mean = new Float64Array(dim);
    for (let i = 0; i < n; i++) for (let d = 0; d < dim; d++) mean[d] += vectors[i][d];
    for (let d = 0; d < dim; d++) mean[d] /= n;
    const centered = vectors.map((v) => {
      const row = new Float64Array(dim);
      for (let d = 0; d < dim; d++) row[d] = v[d] - mean[d];
      return row;
    });
    const basis = [];
    const work = centered.map((r) => Float64Array.from(r));
    for (let c = 0; c < 3; c++) {
      let vec = new Float64Array(dim);
      for (let d = 0; d < dim; d++) vec[d] = Math.sin((d + 1) * (c + 1.7) * 1.37) + 0.15;
      let len = Math.hypot(...vec) || 1;
      for (let d = 0; d < dim; d++) vec[d] /= len;
      for (let it = 0; it < 18; it++) {
        const next = new Float64Array(dim);
        for (let i = 0; i < n; i++) {
          const row = work[i]; let proj = 0;
          for (let d = 0; d < dim; d++) proj += row[d] * vec[d];
          for (let d = 0; d < dim; d++) next[d] += row[d] * proj;
        }
        for (let p = 0; p < basis.length; p++) {
          const b = basis[p]; let dot = 0;
          for (let d = 0; d < dim; d++) dot += next[d] * b[d];
          for (let d = 0; d < dim; d++) next[d] -= dot * b[d];
        }
        len = Math.hypot(...next) || 1;
        for (let d = 0; d < dim; d++) vec[d] = next[d] / len;
      }
      basis.push(vec);
      for (let i = 0; i < n; i++) {
        const row = work[i]; let proj = 0;
        for (let d = 0; d < dim; d++) proj += row[d] * vec[d];
        for (let d = 0; d < dim; d++) row[d] -= proj * vec[d];
      }
    }
    const raw = centered.map((row) => [
      basis[0].reduce((s, b, d) => s + row[d] * b, 0),
      basis[1].reduce((s, b, d) => s + row[d] * b, 0),
      basis[2].reduce((s, b, d) => s + row[d] * b, 0),
    ]);
    let maxAbs = 0.001;
    raw.forEach((p) => { maxAbs = Math.max(maxAbs, Math.abs(p[0]), Math.abs(p[1]), Math.abs(p[2])); });
    const scale = 190 / maxAbs;
    return raw.map((p) => [p[0] * scale, p[1] * scale * 0.72 + 126, p[2] * scale]);
  }

  // Build subtle tactile film-grain canvas pattern once (zero banding, zero network!)
  function createGrainPattern(ctx) {
    const gc = document.createElement('canvas');
    gc.width = 96; gc.height = 96;
    const gctx = gc.getContext('2d');
    const img = gctx.createImageData(96, 96);
    let seed = 1337;
    const rand = () => { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; };
    for (let i = 0; i < img.data.length; i += 4) {
      const v = rand() > 0.5 ? 255 : 20;
      img.data[i] = v; img.data[i + 1] = v; img.data[i + 2] = v;
      img.data[i + 3] = Math.round(rand() * 7); // whisper-soft analog grain
    }
    gctx.putImageData(img, 0, 0);
    return ctx.createPattern(gc, 'repeat');
  }

  // Curated museum / Leica anodized palette
  const PAL = {
    slate: '#26292F',      // Deep cast obsidian slate (SQLite disk)
    graphite: '#333840',   // Bead-blasted graphite (Python list)
    stone: '#6B6F74',      // Honed limestone-slate (SQLite monolith)
    cobalt: '#1F4685',     // Brushed titanium sapphire-blue (Float32 SIMD)
    sage: '#1C624E',       // Anodized verdigris / Leica green (INT8)
    carbon: '#16191E',     // Matte anodized carbon (1-Bit wafer / Primary)
    sapphire: '#A8BDD8',   // Optical smoked sapphire glass (Query Cache)
    amber: '#A85C23',      // Burnished bronze-amber (Syncing / lag)
    oxblood: '#942F28',    // Oxidized oxblood (Crash / offline)
    plinthTop: '#DEDDD8',  // Brushed architectural stone turntable
    plinthSide: '#B9B8B2', // Extruded brushed aluminum edge
  };

  const CAT_COLORS = {
    cloud: '#1F4685',
    storage: '#1C624E',
    'ml-infra': '#A85C23',
    security: '#942F28',
    analytics: '#4B4573',
    edge: '#29636C',
  };

  class MemCloud3DEngine {
    constructor(canvas, callbacks = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.grainPattern = createGrainPattern(this.ctx);
      this.cb = callbacks;
      this.reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

      this.mode = 'stack';
      this.explode = 0.60;
      this.autoRotate = !this.reduced;
      this.active = true;
      this.rafId = null;
      this.time = 0;
      this.lastTs = 0;

      this.cam = { yaw: -0.60, pitch: 0.42, dist: 690, tx: 0, ty: 94, tz: 0 };
      this.camTarget = { yaw: -0.60, pitch: 0.42, dist: 690, tx: 0, ty: 94, tz: 0 };
      this.fov = 760;

      this.keyLight = norm3([0.56, 0.88, 0.34]);
      this.fillLight = norm3([-0.74, 0.44, -0.44]);
      this.rimLight = norm3([-0.24, 0.62, -0.84]);

      this.drag = { active: false, moved: 0, sx: 0, sy: 0, syaw: 0, spitch: 0 };
      this.hoverKey = null;
      this.selectedKey = null;
      this.mouseX = -999;
      this.mouseY = -999;
      this.hitItems = [];

      this.hoverLift = {};   // smooth per-part spring hover lift
      this.nodeState = {};   // smooth per-replica height/tilt

      this.data = {
        overview: null, benchmark: null, cluster: null,
        vectors: [], pcaPoints: [], searchMatches: [], queryChunkId: null,
        burstPulse: 0, crashPhase: 'idle', crashT: 0, crashInfo: null, explodeAnim: 0.60,
      };

      this.resize = this.resize.bind(this);
      this.loop = this.loop.bind(this);
      this._bindEvents();
      this.resize();
      this.start();
    }

    _bindEvents() {
      const c = this.canvas;
      c.addEventListener('pointerdown', (e) => {
        e.preventDefault();
        window.getSelection?.()?.removeAllRanges?.();
        c.setPointerCapture?.(e.pointerId);
        this.drag.active = true; this.drag.moved = 0;
        this.drag.sx = e.clientX; this.drag.sy = e.clientY;
        this.drag.syaw = this.camTarget.yaw; this.drag.spitch = this.camTarget.pitch;
        c.style.cursor = 'grabbing';
      });
      c.addEventListener('pointermove', (e) => {
        const rect = c.getBoundingClientRect();
        this.mouseX = e.clientX - rect.left; this.mouseY = e.clientY - rect.top;
        if (this.drag.active) {
          const dx = e.clientX - this.drag.sx, dy = e.clientY - this.drag.sy;
          this.drag.moved = Math.hypot(dx, dy);
          this.camTarget.yaw = this.drag.syaw - dx * 0.0064;
          this.camTarget.pitch = clamp(this.drag.spitch + dy * 0.0052, 0.15, 1.32);
        }
      });
      const endDrag = (e) => {
        if (!this.drag.active) return;
        this.drag.active = false;
        c.style.cursor = this.hoverKey ? 'pointer' : 'grab';
        if (this.drag.moved < 6) {
          const rect = c.getBoundingClientRect();
          this.mouseX = e.clientX - rect.left; this.mouseY = e.clientY - rect.top;
          this._handlePick();
        }
      };
      c.addEventListener('pointerup', endDrag);
      c.addEventListener('pointercancel', endDrag);
      c.addEventListener('pointerleave', () => {
        this.mouseX = -999; this.mouseY = -999; this.hoverKey = null;
        if (this.cb.onHover) this.cb.onHover(null, 0, 0);
      });
      c.addEventListener('wheel', (e) => {
        e.preventDefault();
        this.camTarget.dist = clamp(this.camTarget.dist + e.deltaY * 0.55, 420, 1240);
      }, { passive: false });
      window.addEventListener('resize', this.resize);
      document.addEventListener('visibilitychange', () => {
        if (document.hidden) this.stop(); else if (this.active) this.start();
      });
    }

    resize() {
      const parent = this.canvas.parentElement;
      const w = Math.max(280, parent ? parent.clientWidth : window.innerWidth);
      const h = Math.max(360, parent ? parent.clientHeight : window.innerHeight - 50);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.w = w; this.h = h;
      this.canvas.width = Math.floor(w * dpr); this.canvas.height = Math.floor(h * dpr);
      this.canvas.style.width = `${w}px`; this.canvas.style.height = `${h}px`;
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.fov = Math.min(w, h) * 1.12;
      if (w < 640 && this.camTarget.dist < 880) { this.camTarget.dist = 920; this.cam.dist = 920; }
    }

    setActive(flag) { this.active = flag; if (flag) { this.resize(); this.start(); } else this.stop(); }
    setMode(mode) {
      this.mode = mode; this.selectedKey = null; this.hoverKey = null;
      const presets = {
        stack: { yaw: -0.60, pitch: 0.42, dist: this.w < 640 ? 920 : 690, ty: 94 },
        compress: { yaw: -0.34, pitch: 0.34, dist: this.w < 640 ? 980 : 785, ty: 94 },
        vectors: { yaw: -0.58, pitch: 0.42, dist: this.w < 640 ? 900 : 685, ty: 120 },
        cluster: { yaw: -0.45, pitch: 0.48, dist: this.w < 640 ? 980 : 755, ty: 72 },
        crash: { yaw: -0.58, pitch: 0.42, dist: this.w < 640 ? 940 : 725, ty: 90 },
      };
      const p = presets[mode] || presets.stack;
      Object.assign(this.camTarget, { yaw: p.yaw, pitch: p.pitch, dist: p.dist, ty: p.ty, tx: 0, tz: 0 });
      if (this.reduced) Object.assign(this.cam, this.camTarget);
      if (this.cb.onSelect) this.cb.onSelect(null);
    }
    resetCamera() { this.setMode(this.mode); }
    setExplode(val) { this.explode = clamp(val, 0, 1); }
    setAutoRotate(flag) { this.autoRotate = Boolean(flag) && !this.reduced; }
    updateOverview(ov) { this.data.overview = ov; if (ov?.latest_benchmark) this.data.benchmark = ov.latest_benchmark; if (ov?.cluster) this.data.cluster = ov.cluster; }
    updateBenchmark(bench) { this.data.benchmark = bench; }
    updateCluster(cl) { this.data.cluster = cl; }
    triggerBurst() { this.data.burstPulse = 3.2; }
    setVectors(chunks) { this.data.vectors = chunks || []; this.data.pcaPoints = computePCA3D(this.data.vectors.map((c) => c.embedding)); this.data.searchMatches = []; this.data.queryChunkId = null; }
    setSearchResults(queryChunkId, matches) { this.data.queryChunkId = queryChunkId; this.data.searchMatches = matches || []; }
    setCrashPhase(phase, info = null) { this.data.crashPhase = phase; this.data.crashT = 0; if (info) this.data.crashInfo = info; }
    start() { if (this.rafId || !this.active) return; this.lastTs = performance.now(); this.rafId = requestAnimationFrame(this.loop); }
    stop() { if (this.rafId) { cancelAnimationFrame(this.rafId); this.rafId = null; } }

    _getLift(key, target) {
      const cur = this.hoverLift[key] || 0;
      const next = lerp(cur, target, this.reduced ? 1 : 0.16);
      this.hoverLift[key] = next;
      return next;
    }

    _computeCameraBasis() {
      const { yaw, pitch, dist, tx, ty, tz } = this.cam;
      const cp = Math.cos(pitch);
      const pos = [tx + Math.sin(yaw) * cp * dist, ty + Math.sin(pitch) * dist, tz + Math.cos(yaw) * cp * dist];
      const forward = norm3(sub3([tx, ty, tz], pos));
      const right = norm3(cross3(forward, [0, 1, 0]));
      const up = cross3(right, forward);
      return { pos, forward, right, up };
    }

    project(pt, basis = this._basis) {
      const d = sub3(pt, basis.pos);
      const z = dot3(d, basis.forward);
      if (z < 20) return null;
      const x = dot3(d, basis.right), y = dot3(d, basis.up);
      const s = this.fov / z;
      return { x: this.w * 0.5 + x * s, y: this.h * 0.5 - y * s, z, scale: s };
    }

    // Real extruded circular museum turntable plinth at y = 0..-9
    _drawTurntablePlinth(radius = 278, thickness = 9) {
      const ctx = this.ctx;
      const segs = 72;
      const top = [], bot = [];
      for (let i = 0; i < segs; i++) {
        const a = (i / segs) * TAU;
        top.push(this.project([Math.cos(a) * radius, 0, Math.sin(a) * radius]));
        bot.push(this.project([Math.cos(a) * radius, -thickness, Math.sin(a) * radius]));
      }
      if (top.some((p) => !p) || bot.some((p) => !p)) return;

      // Ground drop shadow beneath plinth
      this._pushSoftShadowAt(-thickness - 1, 0, 0, radius * 1.03, radius * 1.03, 0.16);

      // Extruded metallic plinth side band (front half facing camera)
      for (let i = 0; i < segs; i++) {
        const j = (i + 1) % segs;
        const aMid = ((i + 0.5) / segs) * TAU;
        const wn = [Math.cos(aMid), 0, Math.sin(aMid)];
        const wc = [wn[0] * radius, -thickness * 0.5, wn[2] * radius];
        if (dot3(wn, sub3(this._basis.pos, wc)) <= 0) continue;
        const kDot = Math.max(0, dot3(wn, this.keyLight));
        const rDot = Math.max(0, dot3(wn, this.rimLight));
        const shade = 0.72 + 0.30 * kDot + 0.14 * rDot;
        ctx.beginPath();
        ctx.moveTo(top[i].x, top[i].y); ctx.lineTo(top[j].x, top[j].y);
        ctx.lineTo(bot[j].x, bot[j].y); ctx.lineTo(bot[i].x, bot[i].y);
        ctx.closePath();
        ctx.fillStyle = rgbStr(PAL.plinthSide, shade);
        ctx.fill();
      }

      // Top brushed stone turntable face
      ctx.beginPath();
      top.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
      ctx.closePath();
      const topGrad = ctx.createRadialGradient(
        this.w * 0.5 - 60, this.h * 0.55 - 30, 12,
        this.w * 0.5, this.h * 0.62, radius * 1.15
      );
      topGrad.addColorStop(0, '#EBEAE5');
      topGrad.addColorStop(0.68, '#DFDED9');
      topGrad.addColorStop(1, '#CECDC7');
      ctx.fillStyle = topGrad;
      ctx.fill();
      ctx.strokeStyle = 'rgba(255,255,255,0.68)';
      ctx.lineWidth = 1.1;
      ctx.stroke();

      // Inner concentric machined groove
      const innerR = radius * 0.89;
      ctx.beginPath();
      for (let i = 0; i <= segs; i++) {
        const a = (i / segs) * TAU;
        const p = this.project([Math.cos(a) * innerR, 0, Math.sin(a) * innerR]);
        if (!p) continue;
        if (i === 0) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y);
      }
      ctx.strokeStyle = 'rgba(20,24,30,0.10)';
      ctx.lineWidth = 0.85;
      ctx.stroke();

      // Calibrated lens-barrel tick marks
      ctx.strokeStyle = 'rgba(20,24,30,0.20)';
      ctx.lineWidth = 0.85;
      ctx.beginPath();
      for (let i = 0; i < 72; i++) {
        const a = (i / 72) * TAU;
        const major = i % 18 === 0, med = i % 6 === 0;
        const r0 = major ? radius - 18 : med ? radius - 12 : radius - 7;
        const p0 = this.project([Math.cos(a) * r0, 0, Math.sin(a) * r0]);
        const p1 = this.project([Math.cos(a) * (radius - 2), 0, Math.sin(a) * (radius - 2)]);
        if (p0 && p1) { ctx.moveTo(p0.x, p0.y); ctx.lineTo(p1.x, p1.y); }
      }
      ctx.stroke();

      // Whisper-crisp cardinal azimuth engravings
      ctx.font = '600 8.5px ui-monospace, Menlo, Consolas, monospace';
      ctx.fillStyle = 'rgba(20,24,30,0.38)';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      [['000°', 0], ['090°', Math.PI * 0.5], ['180°', Math.PI], ['270°', Math.PI * 1.5]].forEach(([lbl, a]) => {
        const p = this.project([Math.cos(a) * (radius + 18), 0, Math.sin(a) * (radius + 18)]);
        if (p) ctx.fillText(lbl, p.x, p.y);
      });
    }

    _pushSoftShadowAt(y, x, z, rx, rz, intensity = 0.14) {
      const ctx = this.ctx;
      [
        { scale: 1.24, alpha: intensity * 0.24 },
        { scale: 1.00, alpha: intensity * 0.42 },
        { scale: 0.72, alpha: intensity * 0.44 },
      ].forEach(({ scale, alpha }) => {
        const pts = [];
        for (let i = 0; i < 36; i++) {
          const a = (i / 36) * TAU;
          const p = this.project([x + Math.cos(a) * rx * scale, y, z + Math.sin(a) * rz * scale]);
          if (p) pts.push(p);
        }
        if (pts.length < 3) return;
        ctx.beginPath();
        pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
        ctx.closePath();
        ctx.fillStyle = `rgba(22, 24, 28, ${alpha})`;
        ctx.fill();
      });
    }

    _pushSoftShadow(x, z, rx, rz, intensity = 0.14) {
      this._pushSoftShadowAt(0.2, x, z, rx, rz, intensity);
    }

    // ── Collector-Grade Machined 3D Solid ──
    _pushBox(drawList, opts) {
      const {
        cx = 0, cy = 0, cz = 0, wx = 100, hy = 20, dz = 100,
        rotX = 0, rotZ = 0, rotY = 0,
        color = PAL.cobalt, alpha = 1, edgeColor = 'rgba(20,24,30,0.22)',
        pick = null, etchGrid = null, glassSheen = false,
        rivets = false, chamferBand = false, brushedLines = false,
        highlight = false, dimOther = false,
      } = opts;

      const hx = wx * 0.5, hh = hy * 0.5, hz = dz * 0.5;
      const raw = [
        [-hx, -hh, -hz], [hx, -hh, -hz], [hx, -hh, hz], [-hx, -hh, hz],
        [-hx,  hh, -hz], [hx,  hh, -hz], [hx,  hh, hz], [-hx,  hh, hz],
      ];
      const cxR = Math.cos(rotX), sxR = Math.sin(rotX);
      const czR = Math.cos(rotZ), szR = Math.sin(rotZ);
      const cyR = Math.cos(rotY), syR = Math.sin(rotY);
      const xform = (v) => {
        let [x, y, z] = v;
        if (rotZ) { const nx = x * czR - y * szR; y = x * szR + y * czR; x = nx; }
        if (rotX) { const ny = y * cxR - z * sxR; z = y * sxR + z * cxR; y = ny; }
        if (rotY) { const nx = x * cyR + z * syR; z = -x * syR + z * cyR; x = nx; }
        return [x + cx, y + cy, z + cz];
      };
      const verts = raw.map(xform);
      const pverts = verts.map((v) => this.project(v));
      if (pverts.some((p) => !p)) return;

      const faces = [
        { idx: [4, 7, 6, 5], top: true, side: false },
        { idx: [0, 1, 2, 3], top: false, side: false },
        { idx: [3, 2, 6, 7], top: false, side: true },
        { idx: [1, 0, 4, 5], top: false, side: true },
        { idx: [2, 1, 5, 6], top: false, side: true },
        { idx: [0, 3, 7, 4], top: false, side: true },
      ];

      faces.forEach((f) => {
        const pts = f.idx.map((i) => pverts[i]);
        const v0 = verts[f.idx[0]], v1 = verts[f.idx[1]], v2 = verts[f.idx[2]], v3 = verts[f.idx[3]];
        const wn = norm3(cross3(sub3(v1, v0), sub3(v2, v0)));
        const faceCenter = [
          (v0[0] + v1[0] + v2[0] + v3[0]) * 0.25,
          (v0[1] + v1[1] + v2[1] + v3[1]) * 0.25,
          (v0[2] + v1[2] + v2[2] + v3[2]) * 0.25,
        ];
        const toCamVec = sub3(this._basis.pos, faceCenter);
        if (alpha >= 0.99 && dot3(wn, toCamVec) <= 0) return;

        const viewDir = norm3(toCamVec);
        const halfVec = norm3(add3(this.keyLight, viewDir));
        const kDot = Math.max(0, dot3(wn, this.keyLight));
        const fDot = Math.max(0, dot3(wn, this.fillLight));
        const rDot = Math.max(0, dot3(wn, this.rimLight));
        const hemi = 0.5 + 0.5 * wn[1];
        const spec = Math.pow(Math.max(0, dot3(wn, halfVec)), glassSheen ? 26 : 16) * (glassSheen ? 0.48 : 0.20);
        const shade = (0.54 + 0.34 * kDot + 0.14 * fDot + 0.08 * rDot + 0.10 * hemi) * (dimOther ? 0.90 : 1);
        const avgZ = dot3(sub3(faceCenter, this._basis.pos), this._basis.forward);
        const rimBoost = (highlight ? 0.11 : 0) + spec;

        drawList.push({
          z: avgZ, pick, pts,
          draw: (ctx) => {
            ctx.beginPath();
            pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
            ctx.closePath();

            const grad = ctx.createLinearGradient(pts[0].x, pts[0].y, pts[2].x, pts[2].y);
            grad.addColorStop(0, rgbStr(color, shade + (f.top ? 0.09 : 0.05), rimBoost + (f.top ? 0.04 : 0), alpha));
            grad.addColorStop(1, rgbStr(color, shade - (f.top ? 0.06 : 0.11), rimBoost * 0.22, alpha));
            ctx.fillStyle = grad;
            ctx.fill();

            const bilerp = (u, v) => {
              const top = [lerp(v0[0], v1[0], u), lerp(v0[1], v1[1], u), lerp(v0[2], v1[2], u)];
              const bot = [lerp(v3[0], v2[0], u), lerp(v3[1], v2[1], u), lerp(v3[2], v2[2], u)];
              return [lerp(top[0], bot[0], v), lerp(top[1], bot[1], v), lerp(top[2], bot[2], v)];
            };

            // Brushed anodized micro-streaks across top surface
            if (f.top && brushedLines && !glassSheen) {
              ctx.strokeStyle = 'rgba(255,255,255,0.038)';
              ctx.lineWidth = 0.7;
              ctx.beginPath();
              for (let s = 1; s < 14; s++) {
                const v = s / 14;
                const a = this.project(bilerp(0.03, v));
                const b = this.project(bilerp(0.97, v));
                if (a && b) { ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); }
              }
              ctx.stroke();
            }

            // Machined side chamfer groove (like a Leica barrel / iPhone Pro frame!)
            if (f.side && chamferBand && hy >= 12) {
              const m0 = this.project(bilerp(0.01, 0.24));
              const m1 = this.project(bilerp(0.99, 0.24));
              if (m0 && m1) {
                ctx.strokeStyle = 'rgba(255,255,255,0.16)';
                ctx.lineWidth = 0.9;
                ctx.beginPath(); ctx.moveTo(m0.x, m0.y); ctx.lineTo(m1.x, m1.y); ctx.stroke();
              }
              const b0 = this.project(bilerp(0.01, 0.86));
              const b1 = this.project(bilerp(0.99, 0.86));
              if (b0 && b1) {
                ctx.strokeStyle = 'rgba(0,0,0,0.22)';
                ctx.lineWidth = 0.85;
                ctx.beginPath(); ctx.moveTo(b0.x, b0.y); ctx.lineTo(b1.x, b1.y); ctx.stroke();
              }
            }

            // Optical sapphire glass softbox reflection sweep
            if (f.top && glassSheen) {
              ctx.save();
              ctx.clip();
              const shift = this.reduced ? 0 : Math.sin(this.time * 0.55) * 0.08;
              const gx0 = lerp(pts[0].x, pts[1].x, 0.16 + shift);
              const gy0 = lerp(pts[0].y, pts[1].y, 0.16 + shift);
              const gx1 = lerp(pts[3].x, pts[2].x, 0.72 + shift);
              const gy1 = lerp(pts[3].y, pts[2].y, 0.72 + shift);
              const sg = ctx.createLinearGradient(gx0, gy0, gx1, gy1);
              sg.addColorStop(0, 'rgba(255,255,255,0)');
              sg.addColorStop(0.42, 'rgba(255,255,255,0.38)');
              sg.addColorStop(0.56, 'rgba(255,255,255,0.10)');
              sg.addColorStop(1, 'rgba(255,255,255,0)');
              ctx.fillStyle = sg;
              ctx.fillRect(0, 0, this.w, this.h);
              ctx.restore();
            }

            // Subtle inner bezel highlight line on top face
            if (f.top && !highlight) {
              ctx.strokeStyle = glassSheen ? 'rgba(255,255,255,0.82)' : 'rgba(255,255,255,0.38)';
              ctx.lineWidth = 1.05;
              ctx.stroke();
            } else {
              ctx.strokeStyle = highlight ? '#1F4685' : edgeColor;
              ctx.lineWidth = highlight ? 1.85 : 0.75;
              ctx.stroke();
            }

            // Etched precision memory-bank grooves
            if (f.top && etchGrid) {
              const { cols, rows, color: gc } = etchGrid;
              ctx.strokeStyle = gc;
              ctx.lineWidth = 0.72;
              ctx.beginPath();
              for (let c = 1; c < cols; c++) {
                const u = c / cols;
                const a = this.project(bilerp(u, 0.08)), b = this.project(bilerp(u, 0.92));
                if (a && b) { ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); }
              }
              for (let r = 1; r < rows; r++) {
                const v = r / rows;
                const a = this.project(bilerp(0.06, v)), b = this.project(bilerp(0.94, v));
                if (a && b) { ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); }
              }
              ctx.stroke();
            }

            // Recessed dual-ring machined socket fasteners
            if (f.top && rivets) {
              const pad = 0.075;
              [[pad, pad], [1 - pad, pad], [1 - pad, 1 - pad], [pad, 1 - pad]].forEach(([u, v]) => {
                const pr = this.project(bilerp(u, v));
                if (!pr) return;
                ctx.beginPath(); ctx.arc(pr.x, pr.y, 2.8, 0, TAU);
                ctx.fillStyle = glassSheen ? 'rgba(31,70,133,0.22)' : 'rgba(0,0,0,0.26)';
                ctx.fill();
                ctx.beginPath(); ctx.arc(pr.x, pr.y, 1.5, 0, TAU);
                ctx.fillStyle = glassSheen ? 'rgba(255,255,255,0.88)' : 'rgba(255,255,255,0.52)';
                ctx.fill();
              });
            }
          },
        });
      });
    }

    _drawStudioBackdrop() {
      const ctx = this.ctx;
      // Warm museum photography infinity cove
      const grad = ctx.createRadialGradient(
        this.w * 0.44, this.h * 0.30, 30,
        this.w * 0.50, this.h * 0.54, Math.max(this.w, this.h) * 0.80
      );
      grad.addColorStop(0, '#F1EFEA');
      grad.addColorStop(0.50, '#E6E5E0');
      grad.addColorStop(1, '#CBCAC4');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, this.w, this.h);

      // Subtle analog film grain (kills digital gradient flatness)
      if (this.grainPattern) {
        ctx.fillStyle = this.grainPattern;
        ctx.fillRect(0, 0, this.w, this.h);
      }

      // Physical extruded circular turntable plinth beneath all 3D assemblies
      this._drawTurntablePlinth(276, 8);
    }

    _drawLabelBadge(x, y, title, sub = null, titleColor = '#14181E', align = 'center') {
      const ctx = this.ctx;
      ctx.font = '600 11.5px "Bahnschrift", "Segoe UI", system-ui, sans-serif';
      const w1 = ctx.measureText(title).width;
      let w2 = 0;
      if (sub) { ctx.font = '600 9.5px ui-monospace, Menlo, Consolas, monospace'; w2 = ctx.measureText(sub).width; }
      const bw = Math.max(w1, w2) + 12, bh = sub ? 28 : 18;
      const bx = align === 'center' ? x - bw * 0.5 : align === 'left' ? x - 6 : x - bw + 6;
      ctx.fillStyle = 'rgba(235, 234, 229, 0.90)';
      ctx.fillRect(bx, y - bh * 0.5, bw, bh);
      ctx.textAlign = align; ctx.textBaseline = 'middle';
      ctx.font = '600 11.5px "Bahnschrift", "Segoe UI", system-ui, sans-serif';
      ctx.fillStyle = titleColor;
      ctx.fillText(title, x, sub ? y - 6 : y);
      if (sub) {
        ctx.font = '600 9.5px ui-monospace, Menlo, Consolas, monospace';
        ctx.fillStyle = '#525861';
        ctx.fillText(sub, x, y + 7);
      }
    }

    _drawCalloutList(callouts) {
      if (!callouts.length || this.w < 700) return;
      const ctx = this.ctx;
      const leftBound = Math.max(30, this.w * 0.5 - 278);
      const rightBound = Math.min(this.w - 30, this.w * 0.5 + 278);
      const lefts = [], rights = [];
      callouts.forEach((c) => {
        const p = this.project(c.anchor); if (!p) return;
        const item = { ...c, px: p.x, py: p.y };
        if (p.x < this.w * 0.5) lefts.push(item); else rights.push(item);
      });
      const spaceSide = (arr, isRight) => {
        arr.sort((a, b) => a.py - b.py);
        for (let i = 1; i < arr.length; i++) if (arr[i].py - arr[i - 1].py < 52) arr[i].py = arr[i - 1].py + 52;
        arr.forEach((it) => {
          const ex = isRight ? Math.max(it.px + 36, rightBound) : Math.min(it.px - 36, leftBound);
          const ey = clamp(it.py, 76, this.h - 114);
          ctx.strokeStyle = 'rgba(20,24,30,0.26)';
          ctx.lineWidth = 0.78;
          ctx.beginPath();
          ctx.moveTo(it.px, it.py);
          ctx.lineTo(ex + (isRight ? -10 : 10), ey);
          ctx.lineTo(ex, ey);
          ctx.stroke();

          ctx.fillStyle = it.accent || PAL.carbon;
          ctx.beginPath(); ctx.arc(it.px, it.py, 2.5, 0, TAU); ctx.fill();
          ctx.strokeStyle = '#FAF9F6'; ctx.lineWidth = 1; ctx.stroke();

          ctx.textAlign = isRight ? 'left' : 'right'; ctx.textBaseline = 'middle';
          const tx = ex + (isRight ? 10 : -10);
          if (it.code) {
            ctx.font = '600 8.5px ui-monospace, Menlo, Consolas, monospace';
            ctx.fillStyle = '#6B7078';
            ctx.fillText(it.code, tx, ey - 16);
          }
          ctx.font = '600 12.5px "Bahnschrift", "Segoe UI", system-ui, sans-serif';
          ctx.fillStyle = '#14181E';
          ctx.fillText(it.title, tx, ey - 3);
          if (it.metric) {
            ctx.font = '500 10.5px ui-monospace, Menlo, Consolas, monospace';
            ctx.fillStyle = '#525861';
            ctx.fillText(it.metric, tx, ey + 11);
          }
        });
      };
      spaceSide(lefts, false);
      spaceSide(rights, true);
    }

    // ── Scene 1: Exploded 3D Architecture Cutaway ──
    _buildStackScene(drawList, callouts) {
      const bm = this._getBenchMap();
      const ex = this.data.explodeAnim;
      const gap = lerp(22, 70, ex);
      const breathe = this.reduced ? 0 : Math.sin(this.time * 0.95) * 2.8;
      const disk = bm['disk-sqlite'], simd = bm['vectorized'], int8 = bm['quantized_int8'], cache = bm['query-cache'];

      const tiers = [
        { key: 'disk-sqlite', code: 'L0 · DISK', title: 'SQLite Baseline', metric: disk ? `${disk.memory_kb} KB · ${disk.latency_p50_ms} ms` : '276 KB baseline', role: 'Persisted JSON text on disk; parsed on every query.', color: PAL.slate, wx: 244, dz: 204, hy: 34, y: 26, alpha: 1, etchGrid: { cols: 4, rows: 3, color: 'rgba(255,255,255,0.09)' }, right: true },
        { key: 'vectorized', code: 'L1 · SIMD', title: 'Float32 Matrix', metric: simd ? `${simd.memory_kb} KB · ${simd.speedup_vs_sqlite_p50}× faster` : 'Exact RAM matrix', role: 'Contiguous 32-bit IEEE floats in RAM — 100% exact recall.', color: PAL.cobalt, wx: 214, dz: 178, hy: 16, y: 26 + gap + 18 + breathe * 0.4, alpha: 1, etchGrid: { cols: 8, rows: 4, color: 'rgba(255,255,255,0.18)' }, right: false },
        { key: 'quantized_int8', code: 'L2 · INT8', title: 'Compact Slab', metric: int8 ? `${int8.memory_kb} KB · ${int8.recall_at_k_pct}% exact` : '1 B/dim quantized', role: '4× tighter than float32 (~11× smaller than SQLite JSON).', color: PAL.sage, wx: 186, dz: 152, hy: 9, y: 26 + gap * 2 + 26 + breathe * 0.7, alpha: 1, etchGrid: { cols: 6, rows: 4, color: 'rgba(255,255,255,0.22)' }, right: true },
        { key: 'query-cache', code: 'L3 · CACHE', title: 'LRU Optical Glass', metric: cache ? `${cache.latency_p50_ms} ms · ${Math.round(cache.speedup_vs_sqlite_p50).toLocaleString()}×` : 'Instant repeat hit', role: 'Version-keyed query cache — auto-invalidates on write.', color: PAL.sapphire, wx: 152, dz: 124, hy: 6, y: 26 + gap * 3 + 30 + breathe, alpha: 0.46, edgeColor: 'rgba(31,70,133,0.44)', glassSheen: true, etchGrid: { cols: 3, rows: 2, color: 'rgba(31,70,133,0.20)' }, right: false },
      ];

      this._pushSoftShadow(0, 0, 142 + ex * 24, 118 + ex * 19, lerp(0.18, 0.11, ex));

      const anyHover = tiers.some((t) => t.key === this.hoverKey);
      tiers.forEach((t) => {
        const isSel = this.selectedKey === t.key || this.hoverKey === t.key;
        const lift = this._getLift(t.key, isSel ? 7 : 0);
        this._pushBox(drawList, {
          cx: 0, cy: t.y + lift, cz: 0, wx: t.wx, hy: t.hy, dz: t.dz,
          color: t.color, alpha: t.alpha, edgeColor: t.edgeColor || 'rgba(20,24,30,0.20)',
          etchGrid: t.etchGrid, glassSheen: Boolean(t.glassSheen), rivets: true,
          chamferBand: true, brushedLines: true, highlight: isSel, dimOther: anyHover && !isSel,
          pick: { key: t.key, kind: 'tier', title: t.title, metric: t.metric, role: t.role, row: bm[t.key] || null },
        });
        if (this.w >= 700) {
          const hx = t.wx * 0.5, hz = t.dz * 0.5;
          const corners = [[-hx, t.y + lift, -hz], [hx, t.y + lift, -hz], [hx, t.y + lift, hz], [-hx, t.y + lift, hz]];
          let chosen = corners[0], best = t.right ? -Infinity : Infinity;
          corners.forEach((c) => {
            const p = this.project(c); if (!p) return;
            if ((t.right && p.x > best) || (!t.right && p.x < best)) { best = p.x; chosen = c; }
          });
          callouts.push({ anchor: chosen, code: t.code, title: t.title, metric: t.metric, accent: t.glassSheen ? PAL.cobalt : t.color });
        }
      });

      // Tiny brushed steel standoff legs from turntable plinth up to L0 slab
      [[-104, -84], [104, -84], [104, 84], [-104, 84]].forEach(([px, pz]) => {
        const p0 = this.project([px, 0, pz]), p1 = this.project([px, 10, pz]);
        if (p0 && p1) drawList.push({ z: 8000, draw: (ctx) => { ctx.strokeStyle = 'rgba(20,24,30,0.34)'; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.moveTo(p0.x, p0.y); ctx.lineTo(p1.x, p1.y); ctx.stroke(); } });
      });

      // Dashed alignment guide pins through stack
      const topY = tiers[3].y, botY = tiers[0].y;
      [[-86, -70], [86, -70], [86, 70], [-86, 70]].forEach(([cx, cz]) => {
        const p0 = this.project([cx, botY + 15, cz]), p1 = this.project([cx, topY - 4, cz]);
        if (p0 && p1) drawList.push({ z: 9999, draw: (ctx) => { ctx.setLineDash([2, 4]); ctx.strokeStyle = 'rgba(20,24,30,0.16)'; ctx.lineWidth = 0.8; ctx.beginPath(); ctx.moveTo(p0.x, p0.y); ctx.lineTo(p1.x, p1.y); ctx.stroke(); ctx.setLineDash([]); } });
      });

      if (!this.reduced) {
        for (let i = 0; i < 4; i++) {
          const ph = (this.time * 0.36 + i / 4) % 1;
          const ang = i * 1.57 + this.time * 0.18;
          const pr = this.project([Math.cos(ang) * 38, lerp(botY + 18, topY + 6, ph), Math.sin(ang) * 30]);
          if (pr) drawList.push({ z: pr.z, draw: (ctx) => { ctx.beginPath(); ctx.arc(pr.x, pr.y, clamp(3.0 * pr.scale * 0.9, 2.0, 4.2), 0, TAU); ctx.fillStyle = ph > 0.68 ? PAL.sage : PAL.cobalt; ctx.fill(); } });
        }
      }
    }

    // ── Scene 2: Live 3D Storage Compression Monoliths ──
    _buildCompressScene(drawList) {
      const bm = this._getBenchMap();
      const specs = [
        { key: 'linear', label: 'Python List', color: PAL.graphite, fallbackKb: 578.8, note: '28 bytes/float pointer overhead' },
        { key: 'disk-sqlite', label: 'SQLite Disk', color: PAL.stone, fallbackKb: 276.0, note: 'JSON text persisted on disk' },
        { key: 'vectorized', label: 'Float32 SIMD', color: PAL.cobalt, fallbackKb: 85.94, note: 'Contiguous 4 B/dim · 100% exact' },
        { key: 'quantized_int8', label: 'INT8 SQ8', color: PAL.sage, fallbackKb: 25.39, note: '1 B/dim · ~99.25% exact' },
        { key: 'binary_hamming', label: '1-Bit Tiny', color: PAL.carbon, fallbackKb: 9.77, note: '8 dims/byte · coarse filter' },
      ];
      const maxKb = Math.max(...specs.map((s) => bm[s.key]?.memory_kb || s.fallbackKb), 1);
      const spacing = 96, startX = -((specs.length - 1) * spacing) * 0.5;
      specs.forEach((s, i) => {
        const row = bm[s.key], kb = row ? row.memory_kb : s.fallbackKb;
        const h = Math.max(9, (kb / maxKb) * 232), x = startX + i * spacing;
        const isSel = this.selectedKey === s.key || this.hoverKey === s.key;
        const lift = this._getLift(s.key, isSel ? 12 : 0);
        this._pushSoftShadow(x, 0, 35, 31, 0.16);
        this._pushBox(drawList, {
          cx: x, cy: h * 0.5 + lift, cz: 0, wx: 58, hy: h, dz: 58,
          color: s.color, etchGrid: { cols: 2, rows: 2, color: 'rgba(255,255,255,0.14)' },
          rivets: h >= 22, chamferBand: true, brushedLines: true, highlight: isSel,
          pick: { key: s.key, kind: 'monolith', title: s.label, metric: `${kb} KB`, role: s.note, row: row || null },
        });
        const base = this.project([x, 0, 48]), top = this.project([x, h + lift + 20, 0]);
        if (base) drawList.push({ z: -9998, draw: () => this._drawLabelBadge(base.x, base.y + 10, s.label) });
        if (top) drawList.push({ z: -9998, draw: (ctx) => { ctx.textAlign = 'center'; ctx.font = '600 10.5px ui-monospace, Menlo, Consolas, monospace'; ctx.fillStyle = s.key === 'quantized_int8' ? PAL.sage : s.key === 'vectorized' ? PAL.cobalt : '#363C45'; ctx.fillText(`${kb} KB`, top.x, top.y - 4); } });
      });
    }

    // ── Scene 3: Real 3D Vector Embedding Space (PCA) ──
    _buildVectorsScene(drawList) {
      const vecs = this.data.vectors, pts = this.data.pcaPoints;
      [{ a: [-204, 12, 0], b: [204, 12, 0], lbl: 'PC1' }, { a: [0, 12, -204], b: [0, 12, 204], lbl: 'PC2' }, { a: [0, 12, 0], b: [0, 248, 0], lbl: 'PC3' }].forEach((ax) => {
        const p0 = this.project(ax.a), p1 = this.project(ax.b);
        if (p0 && p1) {
          drawList.push({ z: 9990, draw: (ctx) => { ctx.strokeStyle = 'rgba(20,24,30,0.16)'; ctx.lineWidth = 0.85; ctx.beginPath(); ctx.moveTo(p0.x, p0.y); ctx.lineTo(p1.x, p1.y); ctx.stroke(); } });
          drawList.push({ z: -9995, draw: () => this._drawLabelBadge(p1.x + (ax.lbl === 'PC3' ? 0 : 14), p1.y - 8, ax.lbl, null, '#525861') });
        }
      });
      if (!vecs.length || !pts.length) {
        const c = this.project([0, 125, 0]);
        if (c) drawList.push({ z: -9990, draw: (ctx) => { ctx.font = '600 13px "Bahnschrift", "Segoe UI", sans-serif'; ctx.fillStyle = '#525861'; ctx.textAlign = 'center'; ctx.fillText('Loading vectors from library… click Load Demo if empty', c.x, c.y); } });
        return;
      }
      const matchMap = new Map();
      (this.data.searchMatches || []).forEach((m, idx) => matchMap.set(m.chunk_id, { score: m.score, rank: idx + 1 }));
      const hasQuery = Boolean(this.data.queryChunkId);
      const qIdx = hasQuery ? vecs.findIndex((c) => c.id === this.data.queryChunkId) : -1;
      const qP = qIdx >= 0 ? this.project(pts[qIdx]) : null;
      if (hasQuery && qP) {
        vecs.forEach((c, i) => {
          const m = matchMap.get(c.id); if (!m || c.id === this.data.queryChunkId) return;
          const tp = this.project(pts[i]);
          if (tp) drawList.push({ z: -40, draw: (ctx) => { ctx.strokeStyle = m.rank === 1 ? 'rgba(28,98,78,0.92)' : 'rgba(31,70,133,0.52)'; ctx.lineWidth = m.rank === 1 ? 2.1 : 1.2; ctx.beginPath(); ctx.moveTo(qP.x, qP.y); ctx.lineTo(tp.x, tp.y); ctx.stroke(); } });
        });
      }
      vecs.forEach((c, i) => {
        const wPos = pts[i], sp = this.project(wPos); if (!sp) return;
        const fp = this.project([wPos[0], 0, wPos[2]]);
        const cat = c.metadata?.category || 'cloud', baseCol = CAT_COLORS[cat] || '#525861';
        const isQuery = c.id === this.data.queryChunkId, m = matchMap.get(c.id), isHov = this.hoverKey === `vec:${c.id}`;
        const dimmed = hasQuery && !isQuery && !m;
        const r = clamp((isQuery ? 10 : m ? 7.2 : isHov ? 7 : 4.5) * (sp.scale * 0.92), 2.8, 12.5);
        if (fp && (!dimmed || isHov || isQuery)) drawList.push({ z: sp.z + 6, draw: (ctx) => { ctx.strokeStyle = isQuery ? 'rgba(31,70,133,0.40)' : m ? 'rgba(28,98,78,0.28)' : 'rgba(20,24,30,0.08)'; ctx.lineWidth = isQuery ? 1.2 : 0.65; ctx.beginPath(); ctx.moveTo(sp.x, sp.y); ctx.lineTo(fp.x, fp.y); ctx.stroke(); } });
        drawList.push({
          z: sp.z,
          pick: { key: `vec:${c.id}`, kind: 'vector', chunkId: c.id, title: `${cat} · ${(c.text || '').slice(0, 36)}`, metric: m ? `Rank #${m.rank} · score ${m.score.toFixed(4)}` : (c.metadata?.region || 'click to query'), role: c.text || '', cx: sp.x, cy: sp.y, cr: Math.max(r + 5, 10) },
          draw: (ctx) => {
            if (isQuery) {
              ctx.save(); ctx.translate(sp.x, sp.y); ctx.rotate(this.reduced ? Math.PI / 4 : this.time * 1.1);
              ctx.fillStyle = PAL.cobalt; ctx.strokeStyle = '#FAF9F6'; ctx.lineWidth = 2;
              ctx.fillRect(-r * 0.82, -r * 0.82, r * 1.64, r * 1.64); ctx.strokeRect(-r * 0.82, -r * 0.82, r * 1.64, r * 1.64);
              ctx.restore(); return;
            }
            ctx.globalAlpha = dimmed ? 0.18 : 1;
            const g = ctx.createRadialGradient(sp.x - r * 0.35, sp.y - r * 0.35, r * 0.08, sp.x, sp.y, r);
            g.addColorStop(0, rgbStr(baseCol, 1.38, 0.18)); g.addColorStop(1, rgbStr(baseCol, 0.68));
            ctx.beginPath(); ctx.arc(sp.x, sp.y, r, 0, TAU); ctx.fillStyle = g; ctx.fill();
            if (m || isHov) { ctx.strokeStyle = m?.rank === 1 ? PAL.sage : PAL.carbon; ctx.lineWidth = m?.rank === 1 ? 2.1 : 1.3; ctx.stroke(); }
            ctx.globalAlpha = 1;
          },
        });
      });
    }

    // ── Scene 4: Live 3D Replica Failover Rack ──
    _buildClusterScene(drawList) {
      const cl = this.data.cluster;
      const nodes = cl?.nodes || [
        { node_id: 'primary', role: 'primary', status: 'healthy', version: 0, served_reads: 0 },
        { node_id: 'replica-1', role: 'replica', status: 'healthy', version: 0, served_reads: 0 },
        { node_id: 'replica-2', role: 'replica', status: 'healthy', version: 0, served_reads: 0 },
        { node_id: 'replica-3', role: 'replica', status: 'healthy', version: 0, served_reads: 0 },
      ];
      const primary = nodes[0], replicas = nodes.slice(1);
      this._pushSoftShadow(0, -10, 62, 56, 0.20);
      this._pushBox(drawList, {
        cx: 0, cy: 74, cz: -10, wx: 84, hy: 138, dz: 84,
        color: PAL.carbon, etchGrid: { cols: 2, rows: 3, color: 'rgba(255,255,255,0.12)' },
        rivets: true, chamferBand: true, brushedLines: true, highlight: this.hoverKey === 'primary',
        pick: { key: 'primary', kind: 'node', node: primary, title: 'Primary Writer', metric: `v${primary.version} · ${cl?.replication_mode || 'sync'}`, role: `${primary.served_reads} reads served` },
      });
      const priTop = this.project([0, 168, -10]);
      if (priTop) drawList.push({ z: -9999, draw: () => this._drawLabelBadge(priTop.x, priTop.y - 4, `PRIMARY · v${primary.version}`, `${cl?.replication_mode || 'sync'} mode`) });

      const radius = 194;
      replicas.forEach((r, i) => {
        const ang = (i / Math.max(replicas.length, 1)) * TAU + Math.PI * 0.5;
        const rx = Math.cos(ang) * radius, rz = Math.sin(ang) * radius * 0.88;
        const isDown = r.status === 'down', isLag = r.status === 'lagging';
        if (!this.nodeState[r.node_id]) this.nodeState[r.node_id] = { h: 98, tilt: 0 };
        const st = this.nodeState[r.node_id];
        st.h = lerp(st.h, isDown ? 32 : 98, 0.14);
        st.tilt = lerp(st.tilt, isDown ? 0.16 : 0, 0.14);
        const col = isDown ? PAL.oxblood : isLag ? PAL.amber : PAL.sage;
        const isSel = this.hoverKey === r.node_id || this.selectedKey === r.node_id;
        const lift = this._getLift(r.node_id, isSel && !isDown ? 6 : 0);

        this._pushSoftShadow(rx, rz, 40, 36, isDown ? 0.08 : 0.16);
        this._pushBox(drawList, {
          cx: rx, cy: st.h * 0.5 + 4 + lift, cz: rz, wx: 56, hy: st.h, dz: 56, rotZ: st.tilt,
          color: col, etchGrid: { cols: 2, rows: 2, color: 'rgba(255,255,255,0.20)' },
          rivets: true, chamferBand: true, brushedLines: true, highlight: isSel,
          pick: { key: r.node_id, kind: 'replica', node: r, title: r.node_id, metric: `${r.status} · ${r.served_reads} reads`, role: isDown ? 'Click to recover & rejoin cluster' : 'Click to simulate crash & failover' },
        });
        const p0 = [0, 128, -10], p2 = [rx, st.h + 4 + lift, rz];
        const pm = [rx * 0.5, Math.max(128, st.h + 4) + 54, (rz - 10) * 0.5];
        const arcPts = [];
        for (let s = 0; s <= 22; s++) {
          const t = s / 22, u = 1 - t;
          arcPts.push(this.project([u * u * p0[0] + 2 * u * t * pm[0] + t * t * p2[0], u * u * p0[1] + 2 * u * t * pm[1] + t * t * p2[1], u * u * p0[2] + 2 * u * t * pm[2] + t * t * p2[2]]));
        }
        drawList.push({ z: -50, draw: (ctx) => { ctx.beginPath(); let s0 = false; arcPts.forEach((ap) => { if (!ap) return; if (!s0) { ctx.moveTo(ap.x, ap.y); s0 = true; } else ctx.lineTo(ap.x, ap.y); }); ctx.strokeStyle = isDown ? 'rgba(148,47,40,0.50)' : isLag ? 'rgba(168,92,35,0.68)' : 'rgba(31,70,133,0.56)'; ctx.lineWidth = isDown ? 1.4 : 1.9; if (isDown) ctx.setLineDash([4, 5]); ctx.stroke(); ctx.setLineDash([]); } });
        if (!isDown && !this.reduced) {
          const cnt = this.data.burstPulse > 0 ? 4 : 1, speed = this.data.burstPulse > 0 ? 1.55 : 0.44;
          for (let k = 0; k < cnt; k++) {
            const t = (this.time * speed + i * 0.33 + k / cnt) % 1, u = 1 - t;
            const sp = this.project([u * u * p0[0] + 2 * u * t * pm[0] + t * t * p2[0], u * u * p0[1] + 2 * u * t * pm[1] + t * t * p2[1], u * u * p0[2] + 2 * u * t * pm[2] + t * t * p2[2]]);
            if (sp) drawList.push({ z: -60, draw: (ctx) => { ctx.beginPath(); ctx.arc(sp.x, sp.y, this.data.burstPulse > 0 ? 4.8 : 4.0, 0, TAU); ctx.fillStyle = isLag ? PAL.amber : PAL.cobalt; ctx.fill(); ctx.strokeStyle = '#FAF9F6'; ctx.lineWidth = 1.4; ctx.stroke(); } });
          }
        }
        const lblP = this.project([rx, -4, rz + 32]);
        if (lblP) drawList.push({ z: -9999, draw: () => this._drawLabelBadge(lblP.x, lblP.y + 18, r.node_id, isDown ? 'OFFLINE' : `${r.served_reads} reads · v${r.version}`, isDown ? PAL.oxblood : '#14181E') });
      });
    }

    // ── Scene 5: Live 3D Crash & Recovery ──
    _buildCrashScene(drawList) {
      const ph = this.data.crashPhase, t = clamp(this.data.crashT, 0, 1);
      const easeOut = (p) => 1 - Math.pow(1 - p, 3);
      const slabs = [
        { cx: 0, cy: 26, cz: 0, wx: 224, hy: 26, dz: 184, color: PAL.slate, dropX: -54, dropZ: 34, dropTilt: -0.22 },
        { cx: 0, cy: 76, cz: 0, wx: 198, hy: 14, dz: 162, color: PAL.cobalt, dropX: 62, dropZ: -26, dropTilt: 0.28 },
        { cx: 0, cy: 120, cz: 0, wx: 170, hy: 10, dz: 138, color: PAL.sage, dropX: -38, dropZ: -44, dropTilt: 0.19 },
        { cx: 0, cy: 160, cz: 0, wx: 142, hy: 7, dz: 112, color: PAL.sapphire, dropX: 46, dropZ: 42, dropTilt: -0.26, glassSheen: true },
      ];
      this._pushSoftShadow(0, 0, 148, 124, ph === 'drop' ? 0.08 : 0.16);
      slabs.forEach((s) => {
        let y = s.cy, x = s.cx, z = s.cz, rz = 0, col = s.color, alpha = s.glassSheen ? 0.50 : 1;
        if (ph === 'drop') { const e = easeOut(t); x = lerp(0, s.dropX, e); z = lerp(0, s.dropZ, e); y = lerp(s.cy, 12, e); rz = lerp(0, s.dropTilt, e); col = PAL.oxblood; alpha = 0.92; }
        else if (ph === 'verify') { x = s.dropX; z = s.dropZ; y = 12; rz = s.dropTilt; col = '#6D7277'; alpha = 0.36; }
        else if (ph === 'restore') { const e = easeOut(t); x = lerp(s.dropX, 0, e); z = lerp(s.dropZ, 0, e); y = lerp(12, s.cy, e); rz = lerp(s.dropTilt, 0, e); if (t > 0.72) col = s.color === PAL.slate ? PAL.sage : s.color; }
        this._pushBox(drawList, { cx: x, cy: y, cz: z, wx: s.wx, hy: s.hy, dz: s.dz, rotZ: rz, color: col, alpha, glassSheen: Boolean(s.glassSheen), rivets: true, chamferBand: true, brushedLines: true });
      });
      if (ph === 'verify' || ph === 'restore') {
        const sc = ph === 'verify' ? 1 : 1 - t * 0.7, vy = ph === 'verify' ? 118 : lerp(118, 185, t);
        this._pushBox(drawList, { cx: 0, cy: vy, cz: 0, wx: 52 * sc, hy: 52 * sc, dz: 52 * sc, rotY: this.time * 1.4, rotX: this.time * 0.9, color: PAL.sage, alpha: ph === 'verify' ? 0.85 : 0.85 * (1 - t), edgeColor: '#FAF9F6' });
        const ringPts = [];
        for (let i = 0; i <= 48; i++) {
          const a = (i / 48) * TAU;
          const p = this.project([Math.cos(a) * 62 * sc, vy + Math.sin(a * 2 + this.time * 2.5) * 14, Math.sin(a) * 62 * sc]);
          if (p) ringPts.push(p);
        }
        drawList.push({ z: -9990, draw: (ctx) => { ctx.beginPath(); ringPts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y))); ctx.strokeStyle = `rgba(28,98,78,${ph === 'verify' ? 0.85 : (1 - t) * 0.85})`; ctx.lineWidth = 1.7; ctx.stroke(); } });
      }
    }

    _getBenchMap() { const m = {}; (this.data.benchmark?.results || []).forEach((r) => { m[r.kind] = r; }); return m; }
    _handlePick() { const h = this._pickAt(this.mouseX, this.mouseY); if (h) { this.selectedKey = h.key; this.cb.onSelect?.(h); } else { this.selectedKey = null; this.cb.onSelect?.(null); } }
    _pickAt(mx, my) {
      if (mx < 0 || my < 0) return null;
      for (let i = this.hitItems.length - 1; i >= 0; i--) {
        const it = this.hitItems[i]; if (!it.pick) continue;
        if (it.pick.kind === 'vector') { if (Math.hypot(mx - it.pick.cx, my - it.pick.cy) <= it.pick.cr) return it.pick; }
        else if (it.pts && pointInPoly(mx, my, it.pts)) return it.pick;
      }
      return null;
    }

    loop(now) {
      if (!this.active) { this.rafId = null; return; }
      const dt = Math.min(0.05, Math.max(0.001, (now - this.lastTs) / 1000));
      this.lastTs = now; this.time += dt;
      if (this.data.burstPulse > 0) this.data.burstPulse = Math.max(0, this.data.burstPulse - dt);
      if (this.data.crashPhase !== 'idle' && this.data.crashT < 1) this.data.crashT = Math.min(1, this.data.crashT + dt * 1.45);
      this.data.explodeAnim = lerp(this.data.explodeAnim, this.explode, this.reduced ? 1 : 0.14);
      if (this.autoRotate && !this.drag.active) this.camTarget.yaw += dt * (this.mode === 'vectors' ? 0.14 : 0.09);

      const damp = this.reduced ? 1 : 0.12;
      this.cam.yaw = lerp(this.cam.yaw, this.camTarget.yaw, damp);
      this.cam.pitch = lerp(this.cam.pitch, this.camTarget.pitch, damp);
      this.cam.dist = lerp(this.cam.dist, this.camTarget.dist, damp);
      this.cam.tx = lerp(this.cam.tx, this.camTarget.tx, damp);
      this.cam.ty = lerp(this.cam.ty, this.camTarget.ty, damp);
      this.cam.tz = lerp(this.cam.tz, this.camTarget.tz, damp);

      this._basis = this._computeCameraBasis();
      this._drawStudioBackdrop();

      const drawList = [], callouts = [];
      if (this.mode === 'stack') this._buildStackScene(drawList, callouts);
      else if (this.mode === 'compress') this._buildCompressScene(drawList);
      else if (this.mode === 'vectors') this._buildVectorsScene(drawList);
      else if (this.mode === 'cluster') this._buildClusterScene(drawList);
      else if (this.mode === 'crash') this._buildCrashScene(drawList);

      drawList.sort((a, b) => b.z - a.z);
      drawList.forEach((d) => d.draw(this.ctx));
      this.hitItems = drawList.filter((d) => d.pick);
      this._drawCalloutList(callouts);

      if (!this.drag.active) {
        const hit = this._pickAt(this.mouseX, this.mouseY);
        const nextKey = hit ? hit.key : null;
        if (nextKey !== this.hoverKey) { this.hoverKey = nextKey; this.canvas.style.cursor = nextKey ? 'pointer' : 'grab'; }
        this.cb.onHover?.(hit, this.mouseX, this.mouseY);
      }
      this.rafId = requestAnimationFrame(this.loop);
    }
  }

  window.MemCloud3D = MemCloud3DEngine;
  window.MEMCLOUD_CAT_COLORS = CAT_COLORS;
})();
