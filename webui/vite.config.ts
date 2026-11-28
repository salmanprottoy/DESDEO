import tailwindcss from '@tailwindcss/vite';
import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vite';
import path from 'path';

export default defineConfig({
  plugins: [tailwindcss(), sveltekit()],
  resolve: {
    alias: {
      $custom: path.resolve('./src/lib/components/custom'),
      // ...other aliases
    }
  },
  server: {
    proxy: {
      '/api': {
        // Same variable as src/hooks.server.ts, so the API can run on another port (e.g. in a Roihu job).
        target: process.env.API_BASE_URL || 'http://127.0.0.1:8000',
        changeOrigin: true,
        secure: false,
        rewrite: (path) => path.replace(/^\/api/, '')
      }
    }
  }
});