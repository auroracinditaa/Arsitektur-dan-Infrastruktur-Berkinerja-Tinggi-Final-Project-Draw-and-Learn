// One CPU worker of the online classroom simulator (classroom.js): it recognises drawings with
// the same engine.js steps as the game, off the page's main thread, one guess at a time.
// More workers = more guesses at the same time, like config A1 (worker processes) on the server.
importScripts('engine.js');

const E = self.DrawLearnEngine;
E.ready.then(() => self.postMessage({ type: 'ready' }),
             e => self.postMessage({ type: 'error', error: String(e) }));

self.onmessage = async ({ data }) => {
  await E.ready;
  const { ranked, render_ms, cnn_ms } = E.rank(data.points, data.mode || 'all');
  self.postMessage({ type: 'done', id: data.id, render_ms, cnn_ms, top: ranked.length ? ranked[0][0] : null });
};
