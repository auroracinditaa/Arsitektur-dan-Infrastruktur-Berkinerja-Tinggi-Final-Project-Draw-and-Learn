// The classroom simulator in the browser, for the online HPC panel (docs/stats.html).
//
// Online there is no game server, so the panel would only ever show one player: you. This puts a
// whole virtual class on this device instead, with the same rules as game_load.py and
// classroom_bench.py: each child replays a real Quick, Draw! test drawing stroke by stroke
// (300 px/s, 0.25 s between strokes, 1 s between drawings) and asks for a guess every 200 ms,
// waiting for each answer before the next. The guesses run in Web Workers (hpc_worker.js), each a
// CPU core running the same recognition steps as the game:
//   1 worker  = like B0, one guess at a time: with a big class the guesses queue up
//   N workers = like A1, worker processes on all cores
// Every answered guess goes to the live panel above (engine.js keeps its numbers) and into the
// results table, so "1 worker vs all" is the B0-vs-A1 experiment on whatever device opens the page.
(() => {
  'use strict';
  const E = window.DrawLearnEngine;
  if (!E) return;

  const INTERVAL = 200, SPEED = 300, PEN_UP = 0.25, PAUSE = 1000;   // ms, px/s, s, ms
  const WARMUP = 5, MEASURE = 20;                                   // seconds per run
  const DEADLINE = 200;
  const cores = navigator.hardwareConcurrency || 4;
  const maxWorkers = Math.max(1, Math.min(cores - 1, 16));          // leave one core for the page
  const choices = [...new Set([1, 2, 4, 8, 16].filter(w => w <= maxWorkers).concat(maxWorkers))].sort((a, b) => a - b);

  // ------------------------------------------------------------------ page
  const css = `
    .sim h2 { font: 600 19px Fredoka, sans-serif; margin: 0 0 4px; }
    .sim { margin-bottom: 12px; }
    .sim-row { display: flex; flex-wrap: wrap; gap: 10px; align-items: end; margin: 12px 0 8px; }
    .sim-row label { display: flex; flex-direction: column; gap: 4px; font-weight: 600; font-size: 14px; color: var(--text-secondary); }
    .sim-row select, .sim-row button { font: 600 15px Nunito, system-ui, sans-serif; border-radius: 10px; padding: 8px 12px;
      border: 1px solid var(--border); background: var(--page); color: var(--text-primary); }
    .sim-row button { cursor: pointer; }
    .sim-row button.go { background: var(--series-1); border-color: var(--series-1); color: #fff; }
    .sim-row button:disabled { opacity: .45; cursor: default; }
    .sim table { margin-top: 8px; }
    .sim .ok { color: var(--good-text); font-weight: 800; } .sim .no { color: var(--critical); font-weight: 800; }
    .back { color: var(--text-secondary); font-weight: 600; text-decoration: none; }
    .back:hover { text-decoration: underline; }`;
  document.head.insertAdjacentHTML('beforeend', `<style>${css}</style>`);
  document.querySelector('header h1').insertAdjacentHTML('beforebegin',
    '<a class="back" href="./" style="flex-basis:100%">← Back to the game</a>');
  const opts = (vals, sel, f) => vals.map(v => `<option value="${v}"${v === sel ? ' selected' : ''}>${f(v)}</option>`).join('');
  document.querySelector('section.tiles').insertAdjacentHTML('beforebegin', `
    <section class="card sim" id="sim">
      <h2>Simulate a class on this device</h2>
      <div class="sub">Virtual children replay real Quick, Draw! drawings stroke by stroke and each asks for a guess
        every 200 ms, like the classroom benchmark. The guesses run on this device's CPU cores:
        <b>1 worker</b> answers one guess at a time (like <b>B0</b>), more workers answer in parallel (like <b>A1</b>).
        Each run: ${WARMUP} s warm-up, then ${MEASURE} s measured. Keep this tab in front while it runs.</div>
      <div class="sim-row">
        <label>Class size<select id="sim-n">${opts([10, 30, 60, 100, 150, 200], 60, v => `${v} children`)}</select></label>
        <label>CPU workers<select id="sim-w">${opts(choices, maxWorkers, v => `${v} worker${v > 1 ? 's' : ''}`)}</select></label>
        <button class="go" id="sim-run" type="button">Run</button>
        <button id="sim-compare" type="button">Compare 1 worker vs ${maxWorkers}</button>
        <button id="sim-stop" type="button" disabled>Stop</button>
      </div>
      <div class="sub" id="sim-status">Loading the AI and the drawings…</div>
      <div style="overflow:auto"><table>
        <thead><tr><th>Run</th><th>Workers</th><th>Class size</th><th>Guesses/s</th><th>Median (ms)</th>
          <th>p95 (ms)</th><th>Within 200 ms</th><th>Meets the deadline?</th></tr></thead>
        <tbody id="sim-results"><tr><td colspan="8" class="sub">No runs yet.</td></tr></tbody>
      </table></div>
    </section>`);
  const $ = id => document.getElementById(id);
  const status = t => { $('sim-status').textContent = t; };

  // ------------------------------------------------------------------ drawings and workers
  let pool = null;
  const loaded = fetch('replay_drawings.json').then(r => {
    if (!r.ok) throw new Error('replay_drawings.json ' + r.status);
    return r.json();
  }).then(d => {
    pool = d.drawings.map(x => ({ word: x.word, points: x.points, times: revealTimes(x.points) }));
  });

  // dal_common.reveal_times: when each point appears, drawing at SPEED px/s with PEN_UP s between strokes.
  function revealTimes(pts) {
    const t = [0];
    for (let i = 1; i < pts.length; i++) {
      const dt = pts[i - 1][2] ? PEN_UP : Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) / SPEED;
      t.push(t[i - 1] + dt);
    }
    return t;
  }

  const workers = [];                          // {w, busy: job | null}
  const queue = [];                            // guesses waiting for a free worker
  let active = 0, nextId = 1;
  function startWorkers(n) {
    while (workers.length < n) {
      const slot = { w: new Worker('hpc_worker.js'), busy: null };
      slot.ready = new Promise((ok, fail) => {
        slot.w.onmessage = ({ data }) => {
          if (data.type === 'ready') ok();
          else if (data.type === 'error') fail(new Error(data.error));
          else if (data.type === 'done') { const job = slot.busy; slot.busy = null; job.done(data); pump(); }
        };
        slot.w.onerror = e => fail(e);
      });
      workers.push(slot);
    }
    return Promise.all(workers.slice(0, n).map(s => s.ready));
  }
  function pump() {
    for (let i = 0; i < active && queue.length; i++) {
      const slot = workers[i];
      if (slot.busy) continue;
      const job = queue.shift();
      slot.busy = job;
      slot.w.postMessage({ id: job.id, points: job.points, mode: 'all' });
    }
  }
  const ask = points => new Promise(done => { queue.push({ id: nextId++, points, done }); pump(); });
  const idle = () => !queue.length && workers.every(s => !s.busy);
  const sleep = ms => new Promise(r => setTimeout(r, ms));

  // Same seeded random numbers on every run, so 1 worker and N workers get the same class.
  function rng(seed) {
    return () => {
      seed |= 0; seed = seed + 0x6D2B79F5 | 0;
      let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }

  // ------------------------------------------------------------------ one virtual child
  async function child(id, run) {
    const rand = rng(7000 + id);
    await sleep(rand() * INTERVAL);
    let rtt = null;
    while (run.on) {
      const d = pool[Math.floor(rand() * pool.length)];
      const t0 = performance.now();
      while (run.on) {
        const elapsed = (performance.now() - t0) / 1000;
        let n = 0;
        while (n < d.times.length && d.times[n] <= elapsed) n++;
        const t = performance.now();
        const res = await ask(d.points.slice(0, Math.max(n, 1)));
        rtt = performance.now() - t;
        // waiting = the queue for a free worker + handing the guess to it and back
        E.record(`virtual-${id}`, Math.max(0, rtt - res.render_ms - res.cnn_ms), res.render_ms, res.cnn_ms, rtt, false);
        if (run.measuring) run.rtts.push(rtt);
        if (n >= d.points.length) break;
        await sleep(Math.max(0, INTERVAL - (performance.now() - t)));
      }
      await sleep(PAUSE);
    }
  }

  // ------------------------------------------------------------------ runs
  let run = null, runs = 0;
  const results = [];

  function pct(v, q) {
    const a = Float64Array.from(v).sort(), i = (a.length - 1) * q / 100, lo = Math.floor(i);
    return lo + 1 < a.length ? a[lo] + (a[lo + 1] - a[lo]) * (i - lo) : a[lo];
  }

  async function simulate(children, nWorkers) {
    status(`Starting ${nWorkers} worker${nWorkers > 1 ? 's' : ''}…`);
    await Promise.all([loaded, startWorkers(nWorkers)]);
    active = nWorkers;
    run = { on: true, measuring: false, rtts: [], stopped: false };
    const me = run;
    for (let i = 0; i < children; i++) child(i, me);
    const label = `${children} children on ${nWorkers} worker${nWorkers > 1 ? 's' : ''}`;
    for (let s = 0; s < WARMUP + MEASURE && !me.stopped; s++) {
      if (s === WARMUP) me.measuring = true;
      status(s < WARMUP ? `${label}: warming up (${WARMUP - s} s)…` : `${label}: measuring (${WARMUP + MEASURE - s} s left)…`);
      await sleep(1000);
    }
    me.measuring = false;
    me.on = false;
    status(`${label}: finishing the last guesses…`);
    while (!idle()) await sleep(50);
    if (me.stopped || !me.rtts.length) return null;
    const r = { n: ++runs, workers: nWorkers, children, gps: me.rtts.length / MEASURE,
                p50: pct(me.rtts, 50), p95: pct(me.rtts, 95),
                within: 100 * me.rtts.filter(x => x <= DEADLINE).length / me.rtts.length };
    results.push(r);
    showResults();
    return r;
  }

  function showResults() {
    $('sim-results').innerHTML = results.slice().reverse().map(r => {
      const ok = r.p95 <= DEADLINE;
      return `<tr><td>${r.n}</td><td>${r.workers}${r.workers === 1 ? ' (like B0)' : ' (like A1)'}</td><td>${r.children}</td>
        <td>${r.gps.toFixed(0)} <span class="sub">of ${r.children * 1000 / INTERVAL} asked</span></td>
        <td>${r.p50.toFixed(1)}</td><td>${r.p95.toFixed(1)}</td><td>${r.within.toFixed(1)}%</td>
        <td class="${ok ? 'ok' : 'no'}">${ok ? '✓ yes' : '! no'}</td></tr>`;
    }).join('');
  }

  function busy(on) {
    $('sim-run').disabled = $('sim-compare').disabled = $('sim-n').disabled = $('sim-w').disabled = on;
    $('sim-stop').disabled = !on;
  }

  async function go(plan) {
    busy(true);
    try {
      const done = [];
      for (const [children, w] of plan) {
        const r = await simulate(children, w);
        if (!r) break;
        done.push(r);
        if (plan.length > 1) await sleep(2000);
      }
      if (done.length === 2) {
        const [a, b] = done;
        status(`Done. ${b.workers} workers: p95 ${b.p95.toFixed(0)} ms vs ${a.p95.toFixed(0)} ms on 1 worker, ` +
               `${b.gps.toFixed(0)} vs ${a.gps.toFixed(0)} guesses/s.`);
      } else if (done.length) status('Done. Try a bigger class, or compare 1 worker with all of them.');
      else status('Stopped.');
    } catch (e) {
      console.error(e);
      status('The simulator could not start in this browser (it needs Web Workers with OffscreenCanvas).');
    }
    busy(false);
  }

  $('sim-run').onclick = () => go([[+$('sim-n').value, +$('sim-w').value]]);
  $('sim-compare').onclick = () => go([[+$('sim-n').value, 1], [+$('sim-n').value, maxWorkers]]);
  $('sim-stop').onclick = () => { if (run) { run.stopped = true; run.on = false; } };

  if (typeof OffscreenCanvas === 'undefined' || typeof Worker === 'undefined') {
    busy(true); $('sim-stop').disabled = true;
    status('This browser cannot run the simulator (it needs Web Workers with OffscreenCanvas). The panel still shows your own games.');
    return;
  }
  Promise.all([E.ready, loaded]).then(
    () => status(`Ready: ${pool.length} drawings to replay, up to ${maxWorkers} workers (this device has ${cores} CPU threads). ` +
                 'Playing the game in another tab also shows up here.'),
    e => { console.error(e); status('Could not load the AI or the drawings. Reload the page.'); busy(true); $('sim-stop').disabled = true; });
})();
