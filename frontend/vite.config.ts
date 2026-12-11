import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { resolve } from "node:path";

// Separate entry pages, so the customer bundle never contains console or coaching code.
export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      input: {
        chat: resolve(__dirname, "chat.html"),
        console: resolve(__dirname, "console.html"),
        coach: resolve(__dirname, "coach.html"),
      },
    },
  },
  server: {
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8000", "/ws": { target: "ws://127.0.0.1:8000", ws: true } },
  },
});
