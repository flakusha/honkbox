import { el } from "../chat";
import type { BlockDescriptor, BlockDescriptorList } from "../gen/api-types";
import { httpJson } from "../util";
import { panelParts, row, showError } from "./common";
import type { Panel } from "./types";

/** One line per registered command block: identity, verification and availability. */
export function blockLines(blocks: BlockDescriptor[]): string[] {
  return blocks.map((block) => {
    const available = block.availability == null
      ? ""
      : block.availability.available
      ? " · available"
      : ` · unavailable (${
        block.availability.missing_requirements?.join(", ") ?? "requirements missing"
      })`;

    return `${block.id ?? "?"}@${block.version ?? "?"} · ${block.title ?? "?"} · ${
      block.verification?.state ?? "unknown"
    }${available}`;
  });
}

export const panel: Panel = {
  id: "blocks",
  label: "Command blocks",
  mount(host: HTMLElement): void {
    const parts = panelParts(host, "Command blocks");
    void httpJson<BlockDescriptorList>("/v1/blocks")
      .then((list) => {
        const lines = blockLines(list.blocks);
        parts.status.textContent = `${lines.length} blocks · schema v${list.schema_version}`;
        if (lines.length === 0) {
          parts.body.append(el("p", "no command blocks registered"));
          return;
        }

        for (const line of lines) parts.body.append(row(line));
      })
      .catch((err: unknown) => showError(parts, err));
  },
};
