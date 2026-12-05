# Tesseract OCR engine

<!-- markdownlint-disable MD013 -->

`POST /v1/ocr/ingest` with `engine: "tesseract"` recognizes an image page with
an operator-provisioned `Tesseract` executable: 100+ languages, word boxes and
per-word confidence. The engine never links into honkbox and honkbox never
installs it or downloads its traineddata. Every page is one supervised external
process, torn down as a whole process group on every exit path. Without the
`engine` field the route keeps the in-process `ocrs` backend described in
[`media-capabilities.md`](media-capabilities.md).

The request carries no command-line arguments, no filesystem path and no
traineddata location: honkbox builds the argv, the per-job working directory and
the thread cap itself.

## Provisioning and capability discovery

Configure the executable in `<data_dir>/honkbox.toml`:

```toml
[tools]
tesseract_path = "/usr/bin/tesseract"
tessdata_dir = "/usr/share/tesseract-ocr/5/tessdata"
timeout_secs = 5
```

`tesseract_path` is file-only and defaults to unset, which resolves `tesseract`
on `PATH`. `tessdata_dir` is the first directory searched for
`<language>.traineddata`; the search then falls back to Tesseract's own
`TESSDATA_PREFIX` and then to conventional system locations. `timeout_secs` is
the shared external-tool probe timeout (default 5 seconds). After changing a
path, restart honkbox. `POST /v1/external-tools/reload` re-probes the configured
tools without starting an engine.

Discovery runs only `tesseract --version` and `tesseract --list-langs`; it never
recognizes a page. A successful probe records the exact reported version, the
`ocr` capability and one `lang:<code>` detail per installed language. A binary
that proves no version, or no text-reading traineddata, reports
`probe failed: …`.

| Surface | Meaning |
| --- | --- |
| `GET /v1/external-tools/tesseract` | The probed tool record, version included. |
| `GET /v1/external-tools/tesseract?capability=ocr` | 200 only when the probe proved the capability; otherwise 501. |
| `GET /v1/capabilities` → `external_tools.tools` | The same Tesseract probe record among all discovered tools. |

`GET /v1/capabilities` → `recognition.ocr` describes the in-process backend
only. It stays `false` without `ocrs` weights while the Tesseract engine is
available.

## Request

| Field | Meaning |
| --- | --- |
| `data_uri` | An inline image (`data:image/png;base64,…`), under the same input cap as every OCR ingest. |
| `mode` | The usual OCR ingest mode. An image page comes back with word boxes and confidence in every mode. |
| `engine` | `"tesseract"` selects this engine. |
| `language` | A `+`-joined list of Tesseract language codes (`eng`, `chi_sim+eng`), at most 8. Default `eng`. |

A PDF with `engine: "tesseract"` keeps its text-layer behavior: a text layer is
extracted, never recognized, whatever engine the request named.

### Refusals before admission

| Status | Code | Cause |
| --- | --- | --- |
| 400 | `ocr_tesseract_language_invalid` | `language` is not a `+`-joined list of Tesseract codes (a BCP-47 tag such as `en`, a path separator, more than 8 codes). |
| 501 | `ocr_engine_unavailable` | No probed Tesseract: not installed, or the probe failed. The message names `tesseract` and carries the probe reason. |
| 501 | `ocr_engine_unsupported` | `engine` names an engine this build does not serve. |
| 501 | `ocr_tesseract_language_unavailable` | A requested language has no installed traineddata. The message lists the missing codes. |
| 501 | `ocr_tesseract_host_unsupported` | The host is not Unix: there is no process-group supervision. |

A refusal creates no job and takes no admission lease.

## Process boundary and limits

honkbox decodes the input with the image-ops decoder (bounded against
decompression bombs), writes it as a grayscale PNG into a per-job directory
under the OS temp dir and runs exactly:

```text
tesseract page.png stdout -l <languages> --psm 3 tsv
```

| Bound | Value | How it is enforced |
| --- | --- | --- |
| Wall clock | 120 seconds per page | The process group is killed when the deadline passes. |
| Resident memory | 2 GiB | The group leader's RSS (procfs); the group is killed when exceeded. |
| Threads | `min(4, cores)` | `OMP_THREAD_LIMIT` / `OMP_NUM_THREADS` in the child's environment, never argv. |
| Captured output | 8 MiB each | The TSV result and stderr; a truncated TSV is a failure, not a result. |

The TSV stream is the result: level-5 rows become regions with a pixel bbox,
the word and its confidence (`0.0..=1.0`). The page file never outlives the
run, on success, failure, timeout and cancel alike.

## Outcomes, cancel and the log

After admission, an engine failure — a non-zero exit, the deadline, the memory
cap, output that is not Tesseract TSV, or a page that cannot be decoded — is a
terminal job outcome, not a lost job. The result is committed with no pages and
`engine_note` carrying the reason. `POST /v1/jobs/{id}/cancel` kills the whole
process group (the engine's helpers included), releases the OCR lease and
commits `cancelled: true`.

Every outcome writes `tesseract.log` next to `ocr_result.json` in the job
bundle. Its first line records the engine version, the languages, the
traineddata identity and the run limits; the later lines carry the page argv,
how the process ended and the tail of its stderr.

## Cache identity

A Tesseract result replays from the OCR cache only for the same source bytes,
engine version and sha256 identity of the requested languages' traineddata. A
replaced `*.traineddata` file is a new identity and re-executes honestly. When
the traineddata cannot be located the identity is unknown and nothing is read
from or written to the cache.

## Licenses

honkbox links none of the engine, so nothing enters `Cargo.lock` or `NOTICE`
(`TASK-ocr-tesseract-cli-engine`):

- Tesseract, the engine — Apache-2.0.
- Leptonica, its image dependency — BSD-2-clause-style, not GPL.
- `tessdata_fast`, the traineddata — Apache-2.0.

The operator provisions the binary and the traineddata. honkbox records the
probed version and the traineddata digest and never downloads either.
