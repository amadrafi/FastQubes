import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

// The Python server (src/mlcube/web/server.py) serves dist/index.html at / and the rest of dist/
// under /static/. `npm run dev` works on fake data (?mock) or on a running timer: it passes the
// API on, as if the page came from the timer itself (the server turns other sites away).
const TIMER = process.env.TIMER || 'http://127.0.0.1:8765';
const toTimer = { target: TIMER, changeOrigin: true, headers: { origin: TIMER } };

export default defineConfig({
  plugins: [react()],
  base: '/static/',
  build: { outDir: 'dist', assetsDir: '', target: 'safari17', assetsInlineLimit: 0, chunkSizeWarningLimit: 700 }, // it comes from this Mac
  server: {
    host: '127.0.0.1',
    proxy: { '/api': toTimer, '/video': toTimer, '/camera.mjpg': toTimer },
  },
});
