import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  publicDir: false,
  worker: { format: 'es' },
  build: {
    outDir: 'public/three-cue/arena-renderer',
    emptyOutDir: true,
    license: { fileName: 'THIRD_PARTY_LICENSES.md' },
    minify: true,
    rollupOptions: {
      preserveEntrySignatures: 'strict',
      input: 'src/three-cue-arena.js',
      output: { entryFileNames: 'arena.js' },
    },
  },
});
