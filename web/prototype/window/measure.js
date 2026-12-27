// Frames a second, the longest gaps between frames (ms) and the page's share of a processor core,
// through one solve with the camera's picture moving. Run by main.swift; also takes the shipping page.
while (!document.querySelector('.solve-row')) await sleep(100);
await sleep(2500);
const key = (type) => document.dispatchEvent(new KeyboardEvent(type, { key: ' ', code: 'Space', bubbles: true, cancelable: true }));
let last = 0, gaps = [];
const frame = (t) => {
  if (last) gaps.push(t - last);
  last = t;
  requestAnimationFrame(frame);
};
requestAnimationFrame(frame);
const during = async (ms, act = () => {}) => {
  gaps = [];
  const used = await cpu(), began = performance.now();
  act();
  await sleep(ms);
  const s = (performance.now() - began) / 1000, sorted = [...gaps].sort((a, b) => a - b);
  return { fps: +(gaps.length / s).toFixed(1), p99: Math.round(sorted[Math.floor(sorted.length * 0.99)]), worst: Math.round(sorted.at(-1)),
    core: `${Math.round((100 * (await cpu() - used)) / s)}%` };
};
const out = { page: location.href, glass: document.documentElement.dataset.glass || 'none' };
out.idle = await during(3000);
key('keydown');
await sleep(450);
out.start = await during(700, () => key('keyup'));
out.running = await during(7000);
out.stop = await during(700, () => key('keydown'));
key('keyup');
await log(out);
