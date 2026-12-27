// The UI prototype (docs/design/ui-refresh.md): its own page beside the shipping one, on the mock's
// data. `npm run prototype` serves it; `npm run prototype:build` and `prototype:preview` serve the
// built files under the engine's own Content-Security-Policy.

import type { IncomingMessage, ServerResponse } from 'node:http';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import react from '@vitejs/plugin-react';
import { defineConfig, type Connect, type Plugin } from 'vite';

const here = dirname(fileURLToPath(import.meta.url));
const src = resolve(here, '../src');

// As src/mlcube/web/server.py sends it: no inline script or style may be needed.
const CSP = "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/** The page's own logic (actions, keys, store) runs unchanged from src/; where it opens a dialog, a
 * toast or Settings, it gets the prototype's. */
const SWAPPED = ['dialogs', 'settings'];
const swap: Plugin = {
  name: 'prototype-components',
  enforce: 'pre',
  resolveId(source, importer) {
    if (!importer?.startsWith(src)) return null;
    const name = SWAPPED.find((n) => source === `./components/${n}` || source === `./${n}`);
    return name ? resolve(here, `${name}.tsx`) : null;
  },
};

/** A camera like the engine's: one MJPEG stream at 30 fps. The page draws the frames once
 * (desk.ts) and posts them here, so no footage is kept in the repository. */
function camera(): Plugin {
  const frames: Buffer[] = [];
  const middleware: Connect.NextHandleFunction = (req: IncomingMessage, res: ServerResponse, next) => {
    const url = new URL(req.url || '/', 'http://localhost');
    if (url.pathname === '/camera/frames') {
      if (req.method === 'GET') return void res.end(String(frames.length));
      const parts: Buffer[] = [];
      req.on('data', (part) => parts.push(part));
      req.on('end', () => {
        frames[Number(url.searchParams.get('n'))] = Buffer.concat(parts);
        res.end('ok');
      });
      return;
    }
    if (url.pathname !== '/camera.mjpg') return next();
    res.writeHead(200, { 'Content-Type': 'multipart/x-mixed-replace; boundary=frame', 'Cache-Control': 'no-store' });
    const began = performance.now();
    const timer = setInterval(() => {
      const jpeg = frames[Math.floor((performance.now() - began) / (1000 / 30)) % (frames.length || 1)];
      if (!jpeg || res.writableNeedDrain) return;
      res.write(`--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ${jpeg.length}\r\n\r\n`);
      res.write(jpeg);
      res.write('\r\n');
    }, 1000 / 30);
    res.on('close', () => clearInterval(timer));
  };
  return {
    name: 'prototype-camera',
    configureServer: (server) => void server.middlewares.use(middleware),
    configurePreviewServer: (server) => void server.middlewares.use(middleware),
  };
}

export default defineConfig({
  root: here,
  plugins: [swap, react(), camera()],
  build: { outDir: 'dist', assetsDir: '', target: 'safari17', assetsInlineLimit: 0 },
  server: { host: '127.0.0.1', port: 5210, strictPort: true, fs: { allow: [resolve(here, '..')] } },
  preview: { host: '127.0.0.1', port: 5211, strictPort: true, headers: { 'Content-Security-Policy': CSP } },
});
