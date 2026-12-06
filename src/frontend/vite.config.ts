/// <reference types="vitest/config" />
import { fileURLToPath } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Frontend tests live in <repo>/tests/frontend (the brief mandates root-level src/ and tests/). Bare imports made
// by those test files are resolved from this package's node_modules, and Vite may serve files from the repo root.
const repoRoot = fileURLToPath(new URL("../..", import.meta.url));
const nodeModules = fileURLToPath(new URL("./node_modules/", import.meta.url));
const TEST_DEPS = ["@testing-library/react", "@testing-library/user-event", "@tanstack/react-query", "react-dom", "react"];

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    fs: { allow: [repoRoot] },
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
  test: {
    environment: "jsdom",
    dir: "../../tests/frontend",
    setupFiles: ["./src/test-setup.ts"],
    alias: TEST_DEPS.map((d) => ({ find: new RegExp(`^${d}(/.*)?$`), replacement: `${nodeModules}${d}$1` })),
  },
});
