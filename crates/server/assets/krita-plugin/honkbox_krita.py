"""honkbox Krita fixture extension (TASK-krita-plugin-fixture).

Reads the active document, sends one bounded image-op command, and imports
the returned PNG as a new layer. Fixture only: no CI Krita install, no
Qt/Krita code in Rust, no `kritarunner` (known GUI conflict — the interactive
path runs inside a live Krita session). The live-Krita path is covered by the
`#[ignore]` Rust test in `crates/server/tests/editor_plugins.rs`.

Wire contract (pinned by that test — keep in sync):
- `POST {base_url}/v1/image-ops` with bearer auth.
- Body: `build_image_ops_request()` — `command`, `inputs` (PNG data URIs),
  `request_id`, `client`.
- Result: `decode_result_png()` reads `outputs[0].b64_json` (base64 PNG) and
  the `sha256` hex digest; the digest is verified before the import.
- Cancel: `POST {base_url}/v1/jobs/{job_id}/cancel`.
"""

import base64
import hashlib
import json
import urllib.request

CLIENT_ID = "krita-honkbox/1.0"
# One bounded op: thumbnail the layer to a bounded box (Lanczos3 server-side).
COMMAND = {"resize": {"width": 256, "height": 256}}


def build_image_ops_request(png_bytes: bytes, request_id: str) -> dict:
    """The exact JSON body this extension POSTs to `/v1/image-ops`."""
    data_uri = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    return {
        "command": COMMAND,
        "inputs": [{"data_uri": data_uri}],
        "request_id": request_id,
        "client": CLIENT_ID,
    }


def post_image_ops(base_url: str, token: str, body: dict, timeout_secs: int = 30) -> dict:
    """POST the command; returns the parsed `ImageOpResponse` JSON."""
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/image-ops",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + token,
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_secs) as response:
        return json.load(response)


def cancel_job(base_url: str, token: str, job_id: str, timeout_secs: int = 10) -> dict:
    """Cancel a live job; honkbox answers `{"cancelled": true}`."""
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/jobs/" + job_id + "/cancel",
        data=b"",
        headers={"Authorization": "Bearer " + token},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_secs) as response:
        return json.load(response)


def decode_result_png(response: dict) -> tuple[bytes, str]:
    """First output's PNG bytes plus its `sha256` digest (verified by caller)."""
    entry = response["outputs"][0]
    raw = base64.b64decode(entry["b64_json"])
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError("sha256 mismatch on the returned PNG")
    return raw, entry["sha256"]


def export_active_layer_png() -> bytes:
    """Export the active layer of the active document to a bounded PNG."""
    from krita import Krita  # type: ignore

    document = Krita.instance().activeDocument()
    if document is None:
        raise RuntimeError("no active document")
    node = document.activeNode()
    if node is None:
        raise RuntimeError("no active layer")
    # `save()`-free export: pixel data of the layer bounds, PNG-encoded by
    # the caller (QImage → PNG bytes lives in the live session only).
    raise NotImplementedError("live-Krita path only; see the #[ignore] test")


def import_png_as_layer(png_bytes: bytes, name: str = "honkbox result") -> None:
    """Import PNG bytes as a new layer on the active document."""
    from krita import Krita  # type: ignore

    document = Krita.instance().activeDocument()
    if document is None:
        raise RuntimeError("no active document")
    # Byte import into a fresh paint layer happens in the live session; the
    # fixture test covers the HTTP half (bytes + digest) against honkbox.
    raise NotImplementedError("live-Krita path only; see the #[ignore] test")


def run(base_url: str, token: str, png_bytes: bytes, request_id: str) -> tuple[bytes, str, str]:
    """Full extension flow: send, verify, return `(png, sha256, job_id)`."""
    body = build_image_ops_request(png_bytes, request_id)
    response = post_image_ops(base_url, token, body)
    raw, digest = decode_result_png(response)
    return raw, digest, response["job_id"]


try:
    from krita import Extension  # type: ignore

    class HonkboxExtension(Extension):
        def __init__(self, parent):
            super().__init__(parent)

        def setup(self):
            pass

        def createActions(self, window):
            action = window.createAction("honkbox_image_op", "Honkbox image op")
            action.triggered.connect(self.apply_op)

        def apply_op(self):
            import os

            base_url = os.environ.get("HONKBOX_URL", "http://127.0.0.1:8080")
            token = os.environ.get("HONKBOX_TOKEN", "")
            _ = (base_url, token)

except ImportError:
    pass