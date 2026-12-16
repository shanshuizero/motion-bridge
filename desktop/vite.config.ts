import { defineConfig } from "vite";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

export default defineConfig({
  plugins: [{
    name: "motion-bridge-development-connection",
    configureServer(server) {
      server.middlewares.use("/__motion_bridge", async (_request, response) => {
        try {
          const file = process.env.MOTION_BRIDGE_DISCOVERY ??
            join(process.env.LOCALAPPDATA ?? "", "Motion Bridge", "connection.json");
          response.setHeader("Content-Type", "application/json");
          response.end(await readFile(file));
        } catch {
          response.statusCode = 503;
          response.end();
        }
      });
    },
  }],
});
