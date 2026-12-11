import { defineConfig } from 'vite';

// The live lab page and its simulation worker. The demo server serves the output at /lab/.
export default defineConfig({
  base: './',
  publicDir: false,
  worker: { format: 'es' },
  build: {
    outDir: 'public/three-cue/lab',
    emptyOutDir: true,
    license: { fileName: 'THIRD_PARTY_LICENSES.md' },
    target: 'es2022',
    rollupOptions: { input: 'lab.html' },
  },
});
