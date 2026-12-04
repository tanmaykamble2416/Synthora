// Separate from vite.config.ts: vitest 2.x bundles its own Vite 5 types, which clash with Vite 6's
// plugin types if both configs are merged. Unit tests need only the "@" alias.
import { fileURLToPath, URL } from "node:url";
import { defineConfig } from "vitest/config";

export default defineConfig({
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  test: { environment: "node", include: ["src/**/*.test.ts"] },
});
