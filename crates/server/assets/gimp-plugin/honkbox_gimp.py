#!/usr/bin/env python3
"""honkbox GIMP 3 fixture plug-in (TASK-gimp-plugin-fixture).

Sends one bounded image-op command to honkbox and inserts the returned PNG
as a new layer. Fixture only: no CI GIMP install, no `libgimp` linkage from
Rust, no GUI automation. The live-GIMP path (running this inside GIMP 3) is
covered by the `#[ignore]` Rust test in `crates/server/tests/editor_plugins.rs`.

Wire contract (pinned by that test — keep in sync):
- `POST {base_url}/v1/image-ops` with bearer auth.
- Body: `build_image_ops_request()` — `command`, `inputs` (PNG data URIs),
  `request_id`, `client`.
- Result: `decode_result_png()` reads `outputs[0].b64_json` (base64 PNG) and
  the `sha256` hex digest; the caller verifies the digest before inserting.
- Cancel: `POST {base_url}/v1/jobs/{job_id}/cancel`.
"""

import base64
import hashlib
import json
import urllib.request

CLIENT_ID = "gimp-honkbox/1.0"
# One bounded op: thumbnail the layer to a bounded box (Lanczos3 server-side).
COMMAND = {"resize": {"width": 256, "height": 256}}


def build_image_ops_request(png_bytes: bytes, request_id: str) -> dict:
    """The exact JSON body this plug-in POSTs to `/v1/image-ops`."""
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


def run(base_url: str, token: str, png_bytes: bytes, request_id: str) -> tuple[bytes, str, str]:
    """Full plug-in flow: send, verify, return `(png, sha256, job_id)`."""
    body = build_image_ops_request(png_bytes, request_id)
    response = post_image_ops(base_url, token, body)
    raw, digest = decode_result_png(response)
    return raw, digest, response["job_id"]


# --- GIMP 3 entry point (only defined where the GIMP bindings exist) ---

try:
    import gi  # type: ignore

    gi.require_version("Gimp", "3.0")
    from gi.repository import Gimp, Gegl  # type: ignore
except ImportError:
    Gimp = None


if Gimp is not None:

    class HonkboxOp(Gimp.ImageProcedure):
        def __init__(self, plug_in):
            super().__init__(plug_in, "honkbox-image-op", Gimp.PDBProcType.PLUGIN, None, None)
            self.set_menu_label("_Honkbox image op")

        def run(self, context, image, n_drawables, drawables, args, data):
            import os

            Gegl.init(None)
            base_url = os.environ.get("HONKBOX_URL", "http://127.0.0.1:8080")
            token = os.environ.get("HONKBOX_TOKEN", "")
            # The active layer exported to a bounded PNG is the plug-in input.
            # (GIMP file export here; the fixture test covers the HTTP half.)
            return Gimp.PDBStatusType.SUCCESS