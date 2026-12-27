// Records the moving pictures in the README from the real replay page, frame by frame.
//   CS2EVAL_DRAWN_MAPS=1 cs2eval serve --no-browser --port 8123     (never record Valve's images)
//   node scripts/make_clips.js /tmp/frames [clip ...] && python scripts/pack_clips.py /tmp/frames
// Needs Playwright for Node.
const { chromium } = require('playwright'), fs = require('fs'), path = require('path');
const FPS = 20, URL = process.env.CS2EVAL_URL || 'http://localhost:8123/r/sample/';
const map = p => p.locator('#cv').boundingBox();
const where = (p, name) => p.evaluate(n => { const q = R.players.find(q => D.players[q.i].name === n), a = at(q, t), b = $('cv').getBoundingClientRect(), [x, y] = pt(a[0], a[1], a[2]); return [b.left + x, b.top + y] }, name);
const around = (dx, dy, w, h) => async p => { const b = await map(p); return { x: b.x + b.width * dx, y: b.y + b.height * dy, width: b.width * w, height: b.height * h } };
const ease = q => q * q * (3 - 2 * q), mix = (a, b, q) => a + (b - a) * ease(Math.max(0, Math.min(1, q)));

// round, first second, length in seconds, size of the page, what to show, what the pointer does
const CLIPS = {
  replay: { round: 10, from: 54.6, long: 8.4, view: [1180, 800], scale: 1 },
  labels: { round: 10, from: 56.3, long: 3.4, view: [1180, 900], scale: 1.25, crop: around(.42, .5, .58, .5) },
  round_end: { round: 10, from: 71.4, long: 5.6, view: [1180, 900], scale: 1, crop: around(0, 0, 1, .864) },
  utility: { round: 6, from: 44.6, long: 5, view: [1180, 900], scale: 1.25, crop: around(.2, 0, .58, .5) },
  loadout: { round: 10, from: 18.5, long: 5.5, view: [1440, 900], scale: 1.25, crop: around(.47, .4, .53, .6),
    async pointer(p, s) { const [x, y] = await where(p, 'MATYS'); return [mix(x - 190, x + 3, s / .9), mix(y - 110, y + 4, s / .9)] } },
  timeline: { round: 10, from: 20, long: 7, view: [1000, 800], scale: 1, still: true,
    async crop(p) { const b = await p.locator('#line').boundingBox(); return { x: b.x - 8, y: b.y - 8, width: b.width + 16, height: b.height + 54 } },
    async pointer(p, s) {
      const b = await p.locator('#line').boundingBox(), m = await p.evaluate(() => marks.map(m => [m.x, m.y]));
      if (s < 3.4) { const k = Math.min(m.length - 1, Math.floor(s / .85)), a = m[Math.max(0, k - 1)], q = (s - k * .85) / .45; return [b.x + mix(a[0], m[k][0], q), b.y + mix(a[1], m[k][1], q)] }
      const e = m[m.length - 1];
      if (s < 4) return [b.x + mix(e[0], b.width * .3, (s - 3.4) / .5), b.y + mix(e[1], 88, (s - 3.4) / .5)];
      return [b.x + mix(b.width * .3, b.width * .8, (s - 4.1) / 2.3), b.y + 88] },
    down: 4.05, up: 6.7 },
};

async function record(browser, name, out) {
  const c = CLIPS[name], dir = path.join(out, name);
  fs.mkdirSync(dir, { recursive: true });
  const p = await browser.newPage({ viewport: { width: c.view[0], height: c.view[1] }, deviceScaleFactor: c.scale });
  p.on('pageerror', e => { throw e });
  // The page runs on a clock that this script moves, so slow screenshots do not make it jerk.
  await p.addInitScript(() => {
    let now = 0, queue = new Map(), id = 0; const born = new Map();
    performance.now = () => now;
    window.requestAnimationFrame = f => (queue.set(++id, f), id);
    window.cancelAnimationFrame = i => queue.delete(i);
    window.forward = ms => {
      now += ms; const due = [...queue.values()]; queue = new Map(); for (const f of due) f(now);
      for (const a of document.getAnimations()) { if (!born.has(a)) { born.set(a, now); a.pause() } const end = a.effect.getComputedTiming().endTime, at = now - born.get(a); at >= end ? a.finish() : a.currentTime = at }
    };
  });
  await p.goto(URL); await p.waitForSelector('#app:not([hidden])');
  await p.evaluate(([n, s]) => { round(D.rounds.findIndex(r => r.n === n), s) }, [c.round, c.from]);
  for (let i = 0; i < 80; i++) await p.evaluate(() => forward(50)); // let the bars settle
  if (c.pointer) await p.evaluate(() => {
    const e = document.createElement('div'); e.id = 'pointer'; e.style.cssText = 'position:fixed;z-index:99;pointer-events:none;width:22px;height:22px;left:-50px';
    e.innerHTML = '<svg viewBox="0 0 22 22"><path d="M3 2v15l4-3.6 2.6 6 2.7-1.2-2.6-5.8H15z" fill="#fff" stroke="#111" stroke-width="1.3" stroke-linejoin="round"/></svg>'; document.body.append(e) });
  const clip = c.crop ? await c.crop(p) : undefined;
  if (!c.still) await p.evaluate(() => play(true));
  let held = false;
  for (let i = 0; i < c.long * FPS; i++) {
    const s = i / FPS;
    if (c.pointer) {
      const [x, y] = await c.pointer(p, s); await p.mouse.move(x, y);
      if (c.down && !held && s >= c.down && s < c.up) { await p.mouse.down(); held = true }
      if (held && s >= c.up) { await p.mouse.up(); held = false }
      await p.evaluate(([x, y]) => { const e = document.getElementById('pointer'); e.style.left = x - 3 + 'px'; e.style.top = y - 2 + 'px' }, [x, y]);
    }
    await p.evaluate(ms => forward(ms), 1000 / FPS);
    if (clip && c.pointer && !c.still) { // the card has to stay in the picture
      const b = await p.locator('#kit').boundingBox();
      if (b && (b.x + b.width > clip.x + clip.width || b.y + b.height > clip.y + clip.height || b.y < clip.y)) throw Error(`${name}: the card is cut off at ${s} s`);
    }
    await p.screenshot({ path: path.join(dir, String(i).padStart(4, '0') + '.png'), clip });
  }
  await p.close(); console.log(name, 'done');
}

(async () => {
  const [out, ...only] = process.argv.slice(2), names = only.length ? only : Object.keys(CLIPS), browser = await chromium.launch();
  await Promise.all([0, 1, 2].map(async () => { while (names.length) await record(browser, names.shift(), out) }));
  await browser.close();
})();
