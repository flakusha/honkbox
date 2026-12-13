// Removes the ~/.local/bin/honkbox link or Windows copy created by install.ts.
// --purge also deletes the install prefix; runtime state is never touched.
//
// Usage: bun scripts/uninstall.ts [--prefix DIR] [--bindir DIR] [--dry-run] [--purge]

import { merge, object } from "@optique/core/constructs";
import { message } from "@optique/core/message";
import { option } from "@optique/core/primitives";
import { layoutFromArgs, layoutOptions, uninstallFiles } from "./install";
import { runCli } from "./lib/cli";

export async function main(): Promise<void> {
  const args = runCli(
    merge(
      layoutOptions,
      object({
        purge: option("--purge", {
          description: message`Also remove the install prefix (never runtime state).`,
        }),
      }),
    ),
    { programName: "bun scripts/uninstall.ts" },
  );

  const { layout, dryRun } = layoutFromArgs(args, process.env);
  const purge = args.purge;
  uninstallFiles(layout, { dryRun, purge });
  if (!dryRun) {
    console.log(`uninstalled ${layout.link}`);
  }
}

if (import.meta.main) {
  await main().catch((err: unknown) => {
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(1);
  });
}
