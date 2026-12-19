export {};

// Runs the Vite dev server (:5173) and the Rust server (:8080) together.
// Ctrl-C (and SIGTERM/SIGHUP from a process manager) kills both; when either
// child exits first, the other is killed too so no orphan is left behind.
const vite = Bun.spawn(["vite", "--port", "5173", "packages/web-ui"], {
  stdio: ["inherit", "inherit", "inherit"],
});

const server = Bun.spawn(
  ["cargo", "watch", "-x", "run --locked -p honkbox-server -- serve --dev"],
  {
    stdio: ["inherit", "inherit", "inherit"],
  },
);

function shutdown(): void {
  try {
    vite.kill();
  } catch {
    // Already gone.
  }

  try {
    server.kill();
  } catch {
    // Already gone.
  }
}

process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
process.on("SIGHUP", shutdown);
process.on("exit", shutdown);
// Race, not all: a dead child must not leave its sibling (and this wrapper)
// running forever.
await Promise.race([vite.exited, server.exited]);
shutdown();
