#!/usr/bin/env bun
// Gate: every server integration harness that includes routes.rs must also
// include job_journal.rs; routes.rs references crate::job_journal directly.
// Exit 0 = all harnesses complete, 1 = missing/duplicate declaration or none found.

import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

const TESTS_DIR = "crates/server/tests";
const ROUTES = "#[path = \"../src/routes.rs\"]";
const JOURNAL = "#[path = \"../src/job_journal.rs\"]";

const sources = readdirSync(TESTS_DIR, { withFileTypes: true })
  .filter((entry) => entry.isFile() && entry.name.endsWith(".rs"))
  .map((entry) => join(TESTS_DIR, entry.name));

const failures: string[] = [];
let checked = 0;
for (const path of sources) {
  const text = readFileSync(path, "utf8");
  if (!text.includes(ROUTES)) continue;
  checked += 1;
  const count = text.split(JOURNAL).length - 1;
  if (count !== 1) {
    failures.push(`${path}: expected one ${JOURNAL}, found ${count}`);
  }
}

if (checked === 0 || failures.length > 0) {
  if (checked === 0) console.error(`${TESTS_DIR}: no routes.rs harnesses found`);
  for (const failure of failures) console.error(failure);
  process.exit(1);
}

console.log(`${checked} server harnesses declare ${JOURNAL}`);
