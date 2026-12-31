// Films the looping clip in the README from the live page.
// Needs Chrome and ffmpeg, and: npm install --no-save playwright-core
// Run from the viewer folder: node src/film.mjs            films the whole loop to clip.mp4
//                             node src/film.mjs 0,60,120   saves only those frames, to look at first
import { chromium } from 'playwright-core';
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import { spawn } from 'node:child_process';

const FPS = 20, SECONDS = 10, N = FPS * SECONDS, FAN = 5175 / 800 * 6;   // fan speed at take-off, slowed 800 times, in degrees a second
const ease = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const there = (a, b, c, d, t) => ease(a, b, t) * (1 - ease(c, d, t));   // rises from a to b, falls from c to d

function frame(t) {
  const open = there(1.2, 3.3, 8.2, 9.8, t), power = there(1.4, 4, 8, 9.6, t), drift = ease(3, 8.6, t);
  return {
    lever: .15 + .85 * power, az: .92 - .6 * open - .26 * drift * open, el: .2 + .07 * open, d: 5.55 - .05 * open, ty: -.03, shift: .035,
    names: there(4.2, 4.7, 7.5, 8, t), state: { fan: .2 + .8 * power, core: .6 + .4 * power, heat: power, cut: open, air: ease(.15, .7, open) },
  };
}
// The fan has 24 blades, so stopping on a multiple of 15 degrees makes the loop seamless.
let turned = 0; for (let i = 0; i < N; i++) turned += frame(i / FPS).state.fan * FAN / FPS;
const trim = Math.round(turned / 15) * 15 / turned;

const types = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.woff2': 'font/woff2' };
const server = http.createServer((q, r) => {
  const f = path.join('.', decodeURIComponent(q.url.split('?')[0]).replace(/\/$/, '/index.html'));
  fs.readFile(f, (e, b) => { if (e) { r.writeHead(404); return r.end(); } r.writeHead(200, { 'content-type': types[path.extname(f)] || 'application/octet-stream', 'content-length': b.length }); r.end(b); });
}).listen(0);
const browser = await chromium.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome', args: ['--ignore-gpu-blocklist', '--enable-unsafe-swiftshader', ...(process.env.CHROME_ARGS || '').split(' ').filter(Boolean)] });
const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 4 / 3 });
await page.goto(`http://localhost:${server.address().port}/?clip`); await page.waitForSelector('body.ready');
const draw = (i) => page.evaluate(([o, dt, k]) => window.film(o, dt, k), [frame(i / FPS), 1 / FPS, trim]);

if (process.argv[2]) {
  for (const i of process.argv[2].split(',').map(Number)) { await draw(i); await page.screenshot({ path: `frame_${i}.jpg`, type: 'jpeg', quality: 92 }); }
} else {
  const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'mjpeg', '-i', '-', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', 'clip.mp4'], { stdio: ['pipe', 'inherit', 'inherit'] });
  const done = new Promise((r) => ff.on('close', r));
  for (let i = 0; i < N; i++) { await draw(i); if (!ff.stdin.write(await page.screenshot({ type: 'jpeg', quality: 94 }))) await new Promise((r) => ff.stdin.once('drain', r)); }
  ff.stdin.end(); if (await done) throw new Error('ffmpeg failed');
}
await browser.close(); server.close();
