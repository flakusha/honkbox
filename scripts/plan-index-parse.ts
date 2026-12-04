import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";

export type CanonicalStatus =
  | "proposed"
  | "in-progress"
  | "done"
  | "blocked"
  | "postponed"
  | "other";

const REPO_PATH_PREFIXES = [
  "crates/",
  "packages/",
  "scripts/",
  "vendor_patches/",
  "docs/",
  ".githooks/",
] as const;

const HEADER_KEYS: Record<string, true> = {
  status: true,
  priority: true,
  epic: true,
  owner: true,
  acceptance: true,
  verification: true,
  links: true,
  resources: true,
  research: true,
  dependencies: true,
};

export interface PlanDoc {
  id: string;
  file: string;
  relPath: string;
  title: string;
  kind: "epic" | "TASK" | "FEAT" | "BUG";
  statusRaw: string;
  status: CanonicalStatus;
  priority: string;
  epic: string;
  owner: string;
  paths: string[];
  ticketRefs: string[];
  epicRefs: string[];
}

export interface PlanSnapshot {
  epics: PlanDoc[];
  tickets: PlanDoc[];
  inputDigest: string;
}

export interface PlanValidationIssue {
  file: string;
  message: string;
}

export function asciiCompare(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

export function canonicalizeStatus(raw: string): CanonicalStatus {
  const norm = raw.trim().toLowerCase().replace(/_/g, " ");
  if (/^(done|closed|complete|completed|landed|implemented)\b/.test(norm)) return "done";
  if (/^(in[- ]progress|active|wip)\b/.test(norm)) return "in-progress";
  if (/^blocked\b/.test(norm)) return "blocked";
  if (/^(postponed|deferred|wontfix|parked)\b/.test(norm)) return "postponed";
  if (/^(proposed|open|not started|planned|draft)\b/.test(norm)) return "proposed";
  return "other";
}

export function parsePlainHeaders(markdown: string): Record<string, string> {
  const headers: Record<string, string> = {};
  const lines = markdown.replace(/\r\n/g, "\n").split("\n");
  let activeKey: string | null = null;
  for (const line of lines) {
    if (line.startsWith("## ")) break;
    if (line.startsWith("# ")) continue;
    const trimmed = line.trim();
    if (trimmed.length === 0) {
      activeKey = null;
      continue;
    }

    const match = /^(?:\*\*([A-Za-z][A-Za-z -]{1,24}):\*\*|([A-Za-z][A-Za-z -]{1,24}):)\s*(.*)$/
      .exec(
        trimmed,
      );

    if (match) {
      const key = (match[1] ?? match[2] ?? "").trim().toLowerCase();
      if (Object.hasOwn(HEADER_KEYS, key)) {
        headers[key] = (match[3] ?? "").trim();
        activeKey = key;
        continue;
      }
    }

    if (activeKey !== null) {
      headers[activeKey] = headers[activeKey] ? `${headers[activeKey]} ${trimmed}` : trimmed;
    }
  }

  return headers;
}

export function extractRepoPaths(markdown: string): string[] {
  const found = new Set<string>();
  for (const match of markdown.matchAll(/`([^`\n]+)`/g)) {
    const token = (match[1] ?? "").trim();
    const withoutRange = token.split(/[:#]/)[0]?.replace(/^\.\//, "") ?? "";
    if (!withoutRange || /[\s*{}[\]<>]/.test(withoutRange)) continue;
    if (REPO_PATH_PREFIXES.some((prefix) => withoutRange.startsWith(prefix))) {
      found.add(withoutRange);
    }
  }

  return [...found].sort(asciiCompare);
}

function extractRefs(markdown: string, pattern: RegExp): string[] {
  const found = new Set<string>();
  for (const match of markdown.matchAll(pattern)) {
    const name = match[1];
    if (name) found.add(name);
  }

  return [...found].sort(asciiCompare);
}

function parseTitle(markdown: string, fallback: string): string {
  for (const line of markdown.replace(/\r\n/g, "\n").split("\n")) {
    if (line.startsWith("# ")) return line.slice(2).trim();
  }

  return fallback;
}

function normalizeEpicId(raw: string | undefined): string {
  if (!raw) return "none";
  const cleaned = raw.trim().replace(/^`|`$/g, "").replace(/\.md$/, "");
  const firstToken = cleaned.split(/[\s,(;]+/)[0] ?? "";
  return firstToken.length > 0 ? firstToken : "none";
}

function ticketKindFromFile(file: string): "TASK" | "FEAT" | "BUG" | null {
  if (file.startsWith("TASK-")) return "TASK";
  if (file.startsWith("FEAT-")) return "FEAT";
  if (file.startsWith("BUG-")) return "BUG";
  return null;
}

export function readPlanSnapshot(repoRoot: string): PlanSnapshot {
  const root = resolve(repoRoot);
  const epicsDir = join(root, ".plan", "epics");
  const ticketsDir = join(root, ".plan", "tickets");
  const hasher = createHash("sha256");

  const epicFiles = existsSync(epicsDir)
    ? readdirSync(epicsDir)
      .filter((f) => f.startsWith("epic-") && f.endsWith(".md"))
      .sort(asciiCompare)
    : [];

  const ticketFiles = existsSync(ticketsDir)
    ? readdirSync(ticketsDir)
      .filter((f) => f.endsWith(".md") && ticketKindFromFile(f) !== null)
      .sort(asciiCompare)
    : [];

  const epics: PlanDoc[] = epicFiles.map((file) => {
    const relPath = `.plan/epics/${file}`;
    const body = readFileSync(join(epicsDir, file), "utf8");
    hasher.update(`${relPath}\0${body}\0`);
    const headers = parsePlainHeaders(body);
    const id = file.slice(0, -3);
    const statusRaw = headers["status"] ?? "proposed";
    return {
      id,
      file,
      relPath,
      title: parseTitle(body, id),
      kind: "epic",
      statusRaw,
      status: canonicalizeStatus(statusRaw),
      priority: headers["priority"] ?? "P3",
      epic: id,
      owner: headers["owner"] ?? "unassigned",
      paths: extractRepoPaths(body),
      ticketRefs: extractRefs(body, /\b((?:TASK|FEAT|BUG)-[a-z0-9-]+)\.md\b/g),
      epicRefs: extractRefs(body, /\b(epic-[a-z0-9-]+)\.md\b/g).filter((e) => e !== id),
    };
  });

  const tickets: PlanDoc[] = ticketFiles.map((file) => {
    const relPath = `.plan/tickets/${file}`;
    const body = readFileSync(join(ticketsDir, file), "utf8");
    hasher.update(`${relPath}\0${body}\0`);
    const headers = parsePlainHeaders(body);
    const id = file.slice(0, -3);
    const statusRaw = headers["status"] ?? "proposed";
    const kind = ticketKindFromFile(file) ?? "TASK";
    return {
      id,
      file,
      relPath,
      title: parseTitle(body, id),
      kind,
      statusRaw,
      status: canonicalizeStatus(statusRaw),
      priority: headers["priority"] ?? "P3",
      epic: normalizeEpicId(headers["epic"]),
      owner: headers["owner"] ?? "unassigned",
      paths: extractRepoPaths(body),
      ticketRefs: extractRefs(body, /\b((?:TASK|FEAT|BUG)-[a-z0-9-]+)\.md\b/g).filter(
        (t) => t !== id,
      ),
      epicRefs: extractRefs(body, /\b(epic-[a-z0-9-]+)\.md\b/g),
    };
  });

  return { epics, tickets, inputDigest: hasher.digest("hex") };
}

export function validateSnapshot(snapshot: PlanSnapshot): PlanValidationIssue[] {
  const issues: PlanValidationIssue[] = [];
  const epicIds = new Set(snapshot.epics.map((e) => e.id));
  for (const epic of snapshot.epics) {
    if (epic.status === "other") {
      issues.push({
        file: epic.relPath,
        message: `unrecognized canonical status from ${JSON.stringify(epic.statusRaw)}`,
      });
    }
  }

  for (const ticket of snapshot.tickets) {
    if (ticket.status === "other") {
      issues.push({
        file: ticket.relPath,
        message: `unrecognized canonical status from ${JSON.stringify(ticket.statusRaw)}`,
      });
    }

    if (ticket.epic !== "none" && !epicIds.has(ticket.epic)) {
      issues.push({
        file: ticket.relPath,
        message: `epic ${JSON.stringify(ticket.epic)} does not match any .plan/epics/epic-*.md`,
      });
    }
  }

  return issues;
}
