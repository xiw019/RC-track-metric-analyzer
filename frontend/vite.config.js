import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ command, mode }) => ({
  plugins: command === "serve" ? [react()] : [],
  server: {
    host: "127.0.0.1",
    cors: false,
    proxy: {
      "/api": {
        target: mode === "studio" ? "http://127.0.0.1:8790" : "http://127.0.0.1:8000",
        changeOrigin: false,
      },
    },
  },
}));
