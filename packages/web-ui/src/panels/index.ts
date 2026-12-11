import { panel as apps } from "./apps";
import { panel as blocks } from "./blocks";
import { panel as externalTools } from "./external-tools";
import { panel as jobRecords } from "./job-records";
import { panel as metrics } from "./metrics";
import { panel as modelFit } from "./model-fit";
import { panel as queue } from "./queue";
import { panel as recognize } from "./recognize";
import { panel as running } from "./running";
import { panel as scenarios } from "./scenarios";
import type { Panel } from "./types";

export const PANELS: Panel[] = [
  metrics,
  queue,
  running,
  apps,
  externalTools,
  blocks,
  scenarios,
  modelFit,
  jobRecords,
  recognize,
];
