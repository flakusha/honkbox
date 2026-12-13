import { el } from "../chat";
import type { Capabilities, RecKind, RecognizeResult } from "../gen/api-types";
import { errMessage, httpJson, jsonInit } from "../util";
import { panelParts, row } from "./common";
import type { Panel } from "./types";

/** Why a recognition kind may not fire, or "" when the build serves it. */
export function recognitionRefusal(caps: Capabilities, kind: RecKind): string {
  const feature = caps.recognition;
  if (feature == null) return "server advertises no recognition surface";

  if (kind === "barcode") {
    return feature.barcode ? "" : "server advertises no barcode backend";
  }

  if (kind === "ocr") {
    return feature.ocr.available ? "" : "server advertises no OCR engine";
  }

  return feature.face ? "" : "server advertises no face detection";
}

/** Result lines: one per page, with the regions the engine localized. */
export function resultLines(result: RecognizeResult): string[] {
  if (result.pages.length === 0) return ["no pages recognized"];

  return result.pages.map((page, index) => {
    const text = page.text === "" ? "(no text)" : page.text;
    return `page ${index + 1}: ${text} · ${page.regions.length} regions`;
  });
}

export const panel: Panel = {
  id: "recognize",
  label: "Recognition",
  mount(host: HTMLElement): void {
    const parts = panelParts(host, "Recognition");
    const file = document.createElement("input");
    file.type = "file";
    file.accept = "image/*";

    const kind = document.createElement("select");
    kind.setAttribute("aria-label", "recognition kind");
    for (const option of ["barcode", "ocr", "face"]) {
      kind.append(new Option(option, option));
    }

    const button = el("button", "Recognize");
    const out = el("div");
    host.append(file, kind, button, parts.status, parts.error, out);
    parts.status.textContent = "pick an image, then press Recognize";

    button.addEventListener("click", () => {
      const picked = file.files?.[0];
      if (picked === undefined) {
        parts.error.textContent = "no image picked";
        return;
      }

      button.disabled = true;
      parts.error.textContent = "";
      parts.status.textContent = "reading image…";
      const reader = new FileReader();
      reader.onerror = () => {
        button.disabled = false;
        parts.status.textContent = "unavailable";
        parts.error.textContent = "the image could not be read";
      };

      reader.onload = () => {
        const image = typeof reader.result === "string" ? reader.result : "";
        void httpJson<Capabilities>("/v1/capabilities")
          .then((caps) => {
            const refusal = recognitionRefusal(caps, kind.value as RecKind);
            if (refusal !== "") throw new Error(refusal);

            parts.status.textContent = "recognizing…";
            return httpJson<RecognizeResult>(
              "/v1/recognize",
              jsonInit("POST", { kind: kind.value, image }),
            );
          })
          .then((result) => {
            out.innerHTML = "";
            parts.status.textContent = `served by ${result.engine.id}`;
            for (const line of resultLines(result)) out.append(row(line));
          })
          .catch((err: unknown) => {
            out.innerHTML = "";
            parts.status.textContent = "unavailable";
            parts.error.textContent = errMessage(err);
          })
          .finally(() => {
            button.disabled = false;
          });
      };

      reader.readAsDataURL(picked);
    });
  },
};
