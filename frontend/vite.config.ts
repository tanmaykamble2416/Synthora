import { fileURLToPath, URL } from "node:url";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig, loadEnv } from "vite";

// The backend has no CORS middleware, so the browser must talk to ONE origin.
// In development Vite forwards /api/* to FastAPI; the browser never sees port 8000.
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const target = env.SYNTHORA_API_TARGET ?? "http://127.0.0.1:8000";
  return {
    plugins: [react(), tailwindcss()],
    resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
    server: {
      port: 5173,
      strictPort: true,
      proxy: {
        // Long timeouts: synchronous extraction, embedding and RAG generation can take minutes.
        "/api": { target, changeOrigin: false, timeout: 600_000, proxyTimeout: 600_000 },
      },
    },
    preview: { port: 4173, proxy: { "/api": { target, timeout: 600_000, proxyTimeout: 600_000 } } },
  };
});
