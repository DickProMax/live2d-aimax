"""Capture the identified live Cubism model at its current pose."""

import base64
import hashlib
import json
import struct


def capture_preview(controller, document_id: str, model_id: str, width: int = 512,
                    height: int = 512) -> bytes:
    if not all(type(value) is int and 1 <= value <= 1024 for value in (width, height)):
        raise ValueError("Preview dimensions must be 1–1024 pixels.")

    with controller.bridge() as bridge:
        state = bridge.call("turboism.render.state", {})["state"]
        if (state["documentId"], state["modelId"]) != (document_id, model_id):
            raise ValueError("Active model changed. Inspect the model again.")
        result = bridge.call_raw("turboism.render.capture", {
            "expectedState": state, "width": width, "height": height,
        })
    blocks = result.get("content", [])
    if result.get("isError") or len(blocks) != 2:
        raise RuntimeError("Cubism did not return a render and its metadata.")
    meta = json.loads(next(b["text"] for b in blocks if b["type"] == "text"))
    image = next(b for b in blocks if b["type"] == "image")
    if not meta.get("ok") or image.get("mimeType") != "image/png" or meta.get("state") != state:
        raise RuntimeError("Cubism returned an unexpected capture or pose.")
    png = base64.b64decode(image["data"], validate=True)
    if (png[:8] != b"\x89PNG\r\n\x1a\n" or png[12:16] != b"IHDR"
            or png[16:24] != struct.pack(">II", width, height)
            or len(png) != meta["byteLength"] or hashlib.sha256(png).hexdigest() != meta["sha256"]):
        raise RuntimeError("Cubism capture failed size or integrity checks.")
    return png
