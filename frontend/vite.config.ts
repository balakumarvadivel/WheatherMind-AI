import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const target = process.env.VITE_API_PROXY || "http://127.0.0.1:8002";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5175,
    host: true,
    proxy: {
      "/api": { target, changeOrigin: true },
      "/reports": { target, changeOrigin: true },
    },
  },
  preview: {
    proxy: {
      "/api": { target, changeOrigin: true },
      "/reports": { target, changeOrigin: true },
    },
  },
});
