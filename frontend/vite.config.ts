import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  return {
    plugins: [react()],
    server: {
      allowedHosts: env.DASHBOARD_PREVIEW_HOST ? [env.DASHBOARD_PREVIEW_HOST] : [],
      proxy: { '/api': env.DASHBOARD_API_PROXY || 'http://127.0.0.1:8000' },
    },
  };
});
