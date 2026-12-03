// Draw & Learn without a server: the trained CNN runs in the player's browser.
//
// Used only by the public GitHub Pages version (make_static.py copies this file to docs/).
// It answers the game's /api/... requests here instead of over the network, with the same
// steps as game_server.py:
//   render_bitmap()  = dal_common.render_bitmap  (256x256 drawing, cv2 line 13, area-shrink to 26x26, pad to 28x28)
//   forward()        = the QuickDraw CNN (conv 5x5 -> pool -> conv 5x5 -> pool -> 3 dense layers)
//   judge()          = game_server.judge, with the thresholds exported to words.json
// The weights (model.bin, float32) and word lists come from make_static.py.
// It also keeps the live HPC panel's numbers (/api/stats, stats.html), and runs inside the
// classroom simulator's Web Workers (hpc_worker.js), where there is no page and no fetch to answer.
(() => {
  'use strict';
  const G = typeof window !== 'undefined' ? window : self;      // a page, or a Web Worker
  const PAGE = typeof document !== 'undefined';

  // ------------------------------------------------------------------ loading
  let M = null, W = null;                      // model layers, word lists
  const ready = (async () => {
    const [meta, words, bin] = await Promise.all([
      fetch('model.json').then(r => { if (!r.ok) throw new Error('model.json ' + r.status); return r.json(); }),
      fetch('words.json').then(r => { if (!r.ok) throw new Error('words.json ' + r.status); return r.json(); }),
      fetch('model.bin').then(r => { if (!r.ok) throw new Error('model.bin ' + r.status); return r.arrayBuffer(); }),
    ]);
    const all = new Float32Array(bin);
    const layer = name => {
      const l = meta.layers[name], n = l.shape.reduce((a, b) => a * b, 1);
      return all.subarray(l.offset, l.offset + n);
    };
    M = { name: meta.model, categories: meta.categories,
          conv1: layer('conv1'), conv2: layer('conv2'),
          fc1w: layer('fc1.weight'), fc1b: layer('fc1.bias'),
          fc2w: layer('fc2.weight'), fc2b: layer('fc2.bias'),
          fc3w: layer('fc3.weight'), fc3b: layer('fc3.bias') };
    const index = new Map(M.categories.map((w, i) => [w, i]));
    const decoys = words.decoys.filter(w => index.has(w));
    W = { easy: words.easy.filter(w => index.has(w)), hints: words.hints, decoys, rules: words.rules,
          easyIdx: words.easy.concat(decoys).filter(w => index.has(w)).map(w => index.get(w)),
          targetsAll: M.categories.filter(w => !decoys.includes(w)) };
  })();
  ready.catch(e => console.error('Draw & Learn: could not load the model', e));

  // ------------------------------------------------------------------ drawing -> 28x28
  // numpy's np.round: halves go to the even neighbour.
  function roundHalfEven(v) {
    const f = Math.floor(v), d = v - f;
    if (d > 0.5) return f + 1;
    if (d < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
  }

  // OpenCV draws an anti-aliased line of thickness 13 about 2 px wider than the canvas does: 15.25 px here
  // gives the same amount of ink (measured on 275 Quick, Draw! test drawings, mean pixel difference 0.6/255).
  const SIZE = 256, OUT = 26, THICK = 15.25;
  let canvas = null, ctx = null;

  // points: [[x, y, endOfStroke], ...] -> Float32Array(28*28) in 0..1, or null if empty.
  function renderBitmap(points, thick = THICK) {
    const n = points.length;
    if (!n) return null;
    let minX = Infinity, minY = Infinity;
    for (const p of points) { if (p[0] < minX) minX = p[0]; if (p[1] < minY) minY = p[1]; }
    let maxX = 0, maxY = 0;
    for (const p of points) { maxX = Math.max(maxX, p[0] - minX); maxY = Math.max(maxY, p[1] - minY); }
    const k = (SIZE - 1) / Math.max(maxX, maxY, 1);
    const offX = ((SIZE - 1) - maxX * k) / 2, offY = ((SIZE - 1) - maxY * k) / 2;
    const pts = points.map(p => [roundHalfEven((p[0] - minX) * k + offX), roundHalfEven((p[1] - minY) * k + offY)]);

    if (!canvas) {
      canvas = PAGE ? document.createElement('canvas') : new OffscreenCanvas(SIZE, SIZE);
      canvas.width = canvas.height = SIZE;
      ctx = canvas.getContext('2d', { willReadFrequently: true });
    }
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, SIZE, SIZE);
    ctx.strokeStyle = ctx.fillStyle = '#fff';
    ctx.lineWidth = thick; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    // OpenCV puts pixel centres on whole numbers, the canvas on halves: shift by 0.5.
    const dot = q => { ctx.beginPath(); ctx.arc(q[0] + 0.5, q[1] + 0.5, thick / 2, 0, 2 * Math.PI); ctx.fill(); };
    let start = 0;
    for (let i = 0; i < n; i++) {
      if (points[i][2]) {
        if (i === start) dot(pts[i]);
        else {
          ctx.beginPath();
          ctx.moveTo(pts[start][0] + 0.5, pts[start][1] + 0.5);
          for (let j = start + 1; j <= i; j++) ctx.lineTo(pts[j][0] + 0.5, pts[j][1] + 0.5);
          ctx.stroke();
        }
        start = i + 1;
      }
    }
    if (start < n) {                            // the stroke still being drawn
      if (start === n - 1) dot(pts[start]);
      else {
        ctx.beginPath();
        ctx.moveTo(pts[start][0] + 0.5, pts[start][1] + 0.5);
        for (let j = start + 1; j < n; j++) ctx.lineTo(pts[j][0] + 0.5, pts[j][1] + 0.5);
        ctx.stroke();
      }
    }
    const rgba = ctx.getImageData(0, 0, SIZE, SIZE).data;
    const src = new Float64Array(SIZE * SIZE);
    for (let i = 0; i < SIZE * SIZE; i++) src[i] = rgba[i * 4];
    return shrinkArea(src);
  }

  // cv2.resize(..., (26, 26), INTER_AREA): each output pixel is the area-weighted mean of the
  // input pixels it covers (fractional pixels at the edges), rounded like OpenCV. Then pad to 28x28.
  const AREA = (() => {
    const scale = SIZE / OUT, tab = [];
    for (let d = 0; d < OUT; d++) {
      const f1 = d * scale, f2 = f1 + scale, s1 = Math.ceil(f1), s2 = Math.floor(f2), w = [];
      if (s1 - f1 > 1e-3) w.push([s1 - 1, (s1 - f1) / scale]);
      for (let s = s1; s < s2; s++) w.push([s, 1 / scale]);
      if (f2 - s2 > 1e-3 && s2 < SIZE) w.push([s2, Math.min(f2 - s2, 1) / scale]);
      tab.push(w);
    }
    return tab;
  })();

  function shrinkArea(src) {
    const out = new Float32Array(28 * 28);
    const rows = new Float64Array(OUT * SIZE);     // shrink x first, then y
    for (let y = 0; y < SIZE; y++)
      for (let dx = 0; dx < OUT; dx++) {
        let s = 0;
        for (const [x, a] of AREA[dx]) s += src[y * SIZE + x] * a;
        rows[y * OUT + dx] = s;
      }
    for (let dy = 0; dy < OUT; dy++)
      for (let dx = 0; dx < OUT; dx++) {
        let s = 0;
        for (const [y, a] of AREA[dy]) s += rows[y * OUT + dx] * a;
        out[(dy + 1) * 28 + dx + 1] = Math.min(255, Math.max(0, roundHalfEven(s))) / 255;
      }
    return out;
  }

  // ------------------------------------------------------------------ the CNN
  // Conv2d(no bias, 5x5) + ReLU + MaxPool(2): input [cin, h, h] -> [cout, (h-4)/2, (h-4)/2]
  function convReluPool(x, cin, h, w, cout) {
    const o = h - 4, p = o / 2, out = new Float32Array(cout * p * p), conv = new Float32Array(o * o);
    for (let c = 0; c < cout; c++) {
      conv.fill(0);
      for (let ci = 0; ci < cin; ci++) {
        const xo = ci * h * h, wo = (c * cin + ci) * 25;
        for (let ky = 0; ky < 5; ky++)
          for (let kx = 0; kx < 5; kx++) {
            const k = w[wo + ky * 5 + kx];
            if (k === 0) continue;
            for (let y = 0; y < o; y++) {
              const xr = xo + (y + ky) * h + kx, cr = y * o;
              for (let xx = 0; xx < o; xx++) conv[cr + xx] += k * x[xr + xx];
            }
          }
      }
      for (let y = 0; y < p; y++)
        for (let xx = 0; xx < p; xx++) {
          const i = 2 * y * o + 2 * xx;
          const m = Math.max(conv[i], conv[i + 1], conv[i + o], conv[i + o + 1]);
          out[c * p * p + y * p + xx] = m > 0 ? m : 0;     // ReLU then max-pool = max-pool then ReLU
        }
    }
    return out;
  }

  function dense(x, w, b, nOut, relu) {
    const nIn = x.length, out = new Float32Array(nOut);
    for (let i = 0; i < nOut; i++) {
      let s = b[i];
      const r = i * nIn;
      for (let j = 0; j < nIn; j++) s += w[r + j] * x[j];
      out[i] = relu && s < 0 ? 0 : s;
    }
    return out;
  }

  function forward(img) {
    const a = convReluPool(img, 1, 28, M.conv1, 32);       // 32 x 12 x 12
    const b = convReluPool(a, 32, 12, M.conv2, 64);        // 64 x 4 x 4 = 1024 (C, H, W order, like torch)
    const c = dense(b, M.fc1w, M.fc1b, 512, true);
    const d = dense(c, M.fc2w, M.fc2b, 128, true);
    return dense(d, M.fc3w, M.fc3b, M.categories.length, false);
  }

  // Recognizer.rank: allowed words with probabilities (softmax over the allowed words only), best first.
  function rank(points, mode) {
    const t0 = performance.now();
    const img = renderBitmap(points);
    const t1 = performance.now();
    if (!img) return { ranked: [], render_ms: 0, cnn_ms: 0 };
    const logits = forward(img);
    const idx = mode === 'easy' ? W.easyIdx : M.categories.map((_, i) => i);
    let top = -Infinity;
    for (const i of idx) top = Math.max(top, logits[i]);
    let sum = 0;
    const ex = idx.map(i => { const e = Math.exp(logits[i] - top); sum += e; return e; });
    const ranked = idx.map((i, j) => [M.categories[i], ex[j] / sum]).sort((p, q) => q[1] - p[1]);
    return { ranked, render_ms: t1 - t0, cnn_ms: performance.now() - t1, img };
  }

  function judge(ranked, target) {
    const R = W.rules, words = ranked.map(r => r[0]);
    if (!ranked.length) return ['wrong', null, 0];
    if (W.decoys.includes(ranked[0][0]) && ranked[0][1] >= R.SCRIBBLE_P)
      return ['scribble', words.includes(target) ? words.indexOf(target) : null, 0];
    if (!words.includes(target)) return ['wrong', null, 0];
    const r = words.indexOf(target), p = ranked[r][1];
    if (r === 0 && p >= R.MIN_P) return ['correct', r, p];
    if (r === 1 && p >= R.MIN_P) return ['close', r, p];
    if (r < 3 && p >= R.ALMOST_P) return ['almost', r, p];
    return ['wrong', r, p];
  }

  // ------------------------------------------------------------------ the /api answers
  const r3 = v => Math.round(v * 1000) / 1000, r2 = v => Math.round(v * 100) / 100;
  const top3 = ranked => ranked.slice(0, 3).map(([word, p]) => ({ word, p: r3(p) }));

  function readPoints(body) {
    const pts = (body && Array.isArray(body.points) ? body.points : []).slice(0, 5000);
    return pts.map(p => [Math.round(+p[0] || 0), Math.round(+p[1] || 0), p[2] ? 1 : 0]);
  }

  // The best scores on this device (the shared class leaderboard needs the server).
  const BOARD_KEY = 'dal-board';
  function loadScores() {
    try { const s = JSON.parse(localStorage.getItem(BOARD_KEY) || '[]'); return Array.isArray(s) ? s : []; }
    catch (e) { return []; }
  }
  function addScore(name, score) {
    name = String(name ?? '').replace(/[\u0000-\u001f\u007f-\u009f]/g, '').trim().slice(0, 20) || 'Player';
    score = Math.max(0, Math.min(Math.trunc(+score) || 0, 100000));
    const scores = loadScores();
    scores.push({ name, score, time: Math.floor(Date.now() / 1000) });
    scores.sort((a, b) => b.score - a.score);
    scores.length = Math.min(scores.length, 200);
    try { localStorage.setItem(BOARD_KEY, JSON.stringify(scores)); } catch (e) {}
    return { rank: scores.findIndex(s => s.name === name && s.score === score) + 1, scores: scores.slice(0, 10) };
  }

  // ------------------------------------------------------------------ the live HPC panel (/api/stats)
  // game_server.Stats for a page with no server: the guesses made in this browser, from the game
  // (in any tab: they reach the panel's tab over a BroadcastChannel) and from the simulated class
  // (classroom.js). Same numbers and shape as the server's /api/stats, so stats.html is unchanged.
  const Hpc = (() => {
    const WINDOW = 10, HISTORY = 60;                 // seconds: headline numbers, charts
    let events = [];                                 // {t, player, wait, render, cnn, rtt}
    const players = new Map();                       // player -> last seen (s)
    let total = 0;
    const started = Date.now() / 1000;
    const chan = PAGE && 'BroadcastChannel' in G ? new BroadcastChannel('dal-hpc') : null;

    function trim(now) {
      let k = 0;
      while (k < events.length && events[k].t < now - HISTORY) k++;
      if (k) events = events.slice(k);
      for (const [p, t] of players) if (t < now - WINDOW) players.delete(p);
    }
    function add(e) {
      events.push(e);
      if (e.player) players.set(e.player, e.t);
      total++;
    }
    // rtt: the full round trip the player saw (the game sends the previous one with each request).
    function record(player, wait, render, cnn, rtt, share = true) {
      const e = { t: Date.now() / 1000, player: player ? String(player).slice(0, 40) : '',
                  wait: +wait || 0, render: +render || 0, cnn: +cnn || 0,
                  rtt: rtt > 0 && rtt < 60000 ? +rtt : null };
      add(e);
      if (share && chan) chan.postMessage(e);
    }
    if (chan) chan.onmessage = m => { if (m.data && typeof m.data.t === 'number') add(m.data); };

    // numpy.percentile (linear interpolation), rounded to 0.1 like the server.
    function pct(v, q) {
      if (!v.length) return null;
      const a = Float64Array.from(v).sort(), i = (a.length - 1) * q / 100, lo = Math.floor(i);
      const x = lo + 1 < a.length ? a[lo] + (a[lo + 1] - a[lo]) * (i - lo) : a[lo];
      return Math.round(x * 10) / 10;
    }
    function snapshot() {
      const now = Date.now() / 1000;
      trim(now);
      const recent = events.filter(e => e.t >= now - WINDOW);
      const rtt = recent.filter(e => e.rtt != null).map(e => e.rtt);
      const buckets = Array.from({ length: HISTORY }, () => ({ n: 0, rtt: [] }));
      for (const e of events) {                      // second k ago -> bucket HISTORY - k (oldest first)
        const k = Math.ceil(now - e.t), b = buckets[HISTORY - k];
        if (!b) continue;
        b.n++;
        if (e.rtt != null) b.rtt.push(e.rtt);
      }
      const mean = f => recent.length ? Math.round(100 * recent.reduce((s, e) => s + e[f], 0) / recent.length) / 100 : null;
      const cores = (G.navigator && navigator.hardwareConcurrency) || '?';
      return {
        players: players.size, total, uptime_s: Math.round(now - started),
        gps: Math.round(10 * recent.length / WINDOW) / 10,
        rtt_p50: pct(rtt, 50), rtt_p95: pct(rtt, 95),
        within_200: rtt.length ? Math.round(1000 * rtt.filter(r => r <= 200).length / rtt.length) / 10 : null,
        server_p95: pct(recent.map(e => e.wait + e.render + e.cnn), 95),
        wait_ms: mean('wait'), render_ms: mean('render'), cnn_ms: mean('cnn'),
        series: buckets.map((b, i) => ({ t: i - HISTORY + 1, gps: b.n, rtt_p95: pct(b.rtt, 95) })),
        window_s: WINDOW,
        info: { model: M ? M.name : 'loading…', device: `this browser (${cores} CPU threads)`,
                server: 'no server: the AI runs on each player’s device' },
      };
    }
    return { record, snapshot };
  })();

  async function api(path, query, body) {
    if (path === '/api/leaderboard') return { scores: loadScores().slice(0, 10) };
    if (path === '/api/score') return addScore(body.name, body.score);
    if (path === '/api/stats') return Hpc.snapshot();
    await ready;
    if (path === '/api/words') {
      const mode = query.get('mode') === 'all' ? 'all' : 'easy';
      const pool = mode === 'all' ? W.targetsAll : W.easy;
      return { mode, decoys: W.decoys, words: pool.map(word => ({ word, hint: W.hints[word] || '' })) };
    }
    if (path === '/api/guess' || path === '/api/judge') {
      const mode = body.mode === 'easy' ? 'easy' : 'all';
      const { ranked, render_ms, cnn_ms } = rank(readPoints(body), mode);
      Hpc.record(body.player, 0, render_ms, cnn_ms, body.rtt_ms);   // no queue: this device serves only itself
      if (path === '/api/guess') return { guesses: top3(ranked), render_ms: r2(render_ms), cnn_ms: r2(cnn_ms) };
      const [verdict, rk, p] = judge(ranked, body.target);
      return { verdict, rank: rk, p: r3(p), render_ms: r2(render_ms), cnn_ms: r2(cnn_ms),
               guesses: top3(ranked), close_points: W.rules.CLOSE_POINTS };
    }
    return null;
  }

  // For tests (docs/parity check) and the classroom simulator: the same steps without the game around them.
  G.DrawLearnEngine = { ready, renderBitmap, rank, judge: (ranked, target) => judge(ranked, target),
                        record: Hpc.record };
  if (!PAGE) return;                           // a Web Worker: nothing to answer

  const netFetch = window.fetch.bind(window);
  window.fetch = async (input, init) => {
    const url = typeof input === 'string' ? input : (input && input.url) || '';
    if (!url.startsWith('/api/')) return netFetch(input, init);
    const u = new URL(url, location.href);
    let body = {};
    try { body = init && init.body ? JSON.parse(init.body) : {}; } catch (e) { body = {}; }
    const out = await api(u.pathname, u.searchParams, body);
    if (out === null) return new Response('{"error": "not found"}', { status: 404, headers: { 'Content-Type': 'application/json' } });
    return new Response(JSON.stringify(out), { headers: { 'Content-Type': 'application/json' } });
  };
})();
