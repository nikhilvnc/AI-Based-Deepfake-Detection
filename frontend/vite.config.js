import { defineConfig } from 'vite';
export default defineConfig({
  define: { 'import.meta.env.VITE_HOSTED': JSON.stringify(process.env.VERCEL === '1') },
  server: { proxy: { '/api': 'http://127.0.0.1:8000' } }
});
