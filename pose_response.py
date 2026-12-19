from __future__ import annotations

import argparse
import functools
import json
import ntpath
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_PNG_SIGNATURE = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
_APNG_CHUNKS = frozenset({b"acTL", b"fcTL", b"fdAT"})
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_REQUIRED_CHECK_FIELDS = (
    "id",
    "a",
    "b",
    "box",
    "threshold",
    "min_changed",
    "max_changed",
)


class ValidationError(ValueError):
    """Raised when CLI arguments, manifest fields, paths, or images are invalid."""


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ValidationError(message)


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} must be an integer")
    return value


def _validate_threshold(value: Any) -> int:
    threshold = _require_int(value, "threshold")
    if not (0 <= threshold <= 255):
        raise ValidationError("threshold must be in 0..255")
    return threshold


def _parse_box(value: Any) -> tuple[int, int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValidationError("box must be a 4-element integer list [x0, y0, x1, y1]")
    x0 = _require_int(value[0], "box[0]")
    y0 = _require_int(value[1], "box[1]")
    x1 = _require_int(value[2], "box[2]")
    y1 = _require_int(value[3], "box[3]")
    if x0 < 0 or y0 < 0 or x0 >= x1 or y0 >= y1:
        raise ValidationError("box must be a nonempty half-open integer box with 0 <= x0 < x1 and 0 <= y0 < y1")
    return x0, y0, x1, y1


def resolve_safe_path(raw_path: object, base_dir: Path) -> Path:
    if not isinstance(raw_path, str) or not raw_path:
        raise ValidationError("Image path must be a non-empty string")
    if chr(0) in raw_path:
        raise ValidationError("Image path contains null byte")
    if raw_path.startswith(("/", "\\")) or raw_path.endswith(("/", "\\")):
        raise ValidationError(f"Invalid image path: {raw_path!r}")
    if _DRIVE_RE.match(raw_path) or ntpath.splitdrive(raw_path)[0]:
        raise ValidationError(f"Absolute or drive-qualified path not allowed: {raw_path!r}")
    if "\\" in raw_path and os.name != "nt":
        raise ValidationError(f"Windows-style path separator not allowed: {raw_path!r}")

    parts = raw_path.replace("\\", "/").split("/")
    stack: list[str] = []
    for part in parts:
        if part in ("", "."):
            continue
        if part == "..":
            if not stack:
                raise ValidationError(f"Path escapes manifest directory: {raw_path!r}")
            stack.pop()
        else:
            stack.append(part)
    if not stack:
        raise ValidationError(f"Invalid image path: {raw_path!r}")

    try:
        base_resolved = base_dir.resolve(strict=True)
    except OSError as exc:
        raise ValidationError(f"Invalid base directory: {exc}") from exc

    cur = base_resolved
    for part in parts:
        if part in ("", "."):
            continue
        if part == "..":
            if not cur.is_dir():
                raise ValidationError(f"Path component is not a directory: {raw_path!r}")
            cur = cur.parent
            if not cur.is_relative_to(base_resolved):
                raise ValidationError(f"Path escapes manifest directory: {raw_path!r}")
            continue
        cur = cur / part
        if cur.is_symlink():
            raise ValidationError(f"Symlink path not allowed: {raw_path!r}")

    try:
        resolved = cur.resolve(strict=True)
    except OSError as exc:
        raise ValidationError(f"Image file not found: {raw_path!r}") from exc

    if not resolved.is_relative_to(base_resolved):
        raise ValidationError(f"Path escapes manifest directory: {raw_path!r}")
    if not resolved.is_file():
        raise ValidationError(f"Image path is not a regular file: {raw_path!r}")
    return resolved


def _validate_png_chunks(path: Path) -> tuple[int, int]:
    try:
        file_size = path.stat().st_size
        with path.open("rb") as fh:
            if fh.read(8) != _PNG_SIGNATURE:
                raise ValidationError(f"Not a PNG file: {path.name}")
            pos = 8
            width = 0
            height = 0
            saw_ihdr = False
            saw_idat = False
            saw_iend = False

            while pos < file_size:
                header = fh.read(8)
                if len(header) != 8:
                    raise ValidationError(f"Truncated PNG chunk header: {path.name}")
                length, ctype = struct.unpack(">I4s", header)
                pos += 8
                if length > file_size - pos - 4:
                    raise ValidationError(f"Truncated PNG chunk {ctype!r}: {path.name}")

                if not saw_ihdr:
                    if ctype != b"IHDR" or length != 13:
                        raise ValidationError(f"Invalid PNG IHDR chunk: {path.name}")
                    ihdr = fh.read(13)
                    fh.read(4)
                    pos += 17
                    width, height, bit_depth, color_type = struct.unpack(">IIBB", ihdr[:10])
                    if width <= 0 or height <= 0:
                        raise ValidationError(f"Invalid PNG dimensions: {path.name}")
                    if bit_depth != 8 or color_type != 6:
                        raise ValidationError(
                            f"PNG must be 8-bit RGBA (bit_depth={bit_depth}, color_type={color_type}): {path.name}"
                        )
                    saw_ihdr = True
                else:
                    if ctype in _APNG_CHUNKS:
                        raise ValidationError(f"Animated PNG is not supported: {path.name}")
                    if ctype == b"IDAT":
                        saw_idat = True
                    if ctype == b"IEND":
                        if length != 0:
                            raise ValidationError(f"Invalid PNG IEND chunk: {path.name}")
                        fh.seek(4, os.SEEK_CUR)
                        pos += 4
                        saw_iend = True
                        break
                    fh.seek(length + 4, os.SEEK_CUR)
                    pos += length + 4
    except ValidationError:
        raise
    except OSError as exc:
        raise ValidationError(f"Failed to read PNG {path.name}: {exc}") from exc

    if not (saw_ihdr and saw_idat and saw_iend):
        raise ValidationError(f"Incomplete PNG file: {path.name}")
    return width, height


def load_rgba_png(path: Path) -> np.ndarray:
    width, height = _validate_png_chunks(path)
    try:
        with Image.open(path) as img:
            if img.format != "PNG":
                raise ValidationError(f"Expected PNG format: {path.name}")
            if img.mode != "RGBA":
                raise ValidationError(f"Expected 8-bit RGBA PNG (got mode {img.mode!r}): {path.name}")
            if getattr(img, "is_animated", False) or getattr(img, "n_frames", 1) != 1:
                raise ValidationError(f"Animated PNG is not supported: {path.name}")
            img.verify()
        with Image.open(path) as img:
            img.load()
            arr = np.array(img, dtype=np.uint8, copy=True)
    except ValidationError:
        raise
    except (OSError, SyntaxError, ValueError, EOFError, Image.DecompressionBombError) as exc:
        raise ValidationError(f"Invalid PNG image {path.name}: {exc}") from exc

    if arr.shape != (height, width, 4):
        raise ValidationError(f"Unexpected decoded image shape for {path.name}")
    return arr


def compare_roi(
    img_a: np.ndarray,
    img_b: np.ndarray,
    box: tuple[int, int, int, int] | list[int],
    threshold: int,
) -> tuple[int, list[int] | None]:
    if not (isinstance(img_a, np.ndarray) and isinstance(img_b, np.ndarray)):
        raise ValidationError("Images must be numpy arrays")
    if img_a.ndim != 3 or img_a.shape[2] != 4 or img_a.dtype != np.uint8:
        raise ValidationError("Image 'a' must be an 8-bit RGBA array")
    if img_b.ndim != 3 or img_b.shape[2] != 4 or img_b.dtype != np.uint8:
        raise ValidationError("Image 'b' must be an 8-bit RGBA array")
    if img_a.shape != img_b.shape:
        raise ValidationError(
            f"Image dimensions do not match: {img_a.shape[1]}x{img_a.shape[0]} vs {img_b.shape[1]}x{img_b.shape[0]}"
        )

    height, width = img_a.shape[0], img_a.shape[1]
    if height <= 0 or width <= 0:
        raise ValidationError("Image dimensions must be positive")

    x0, y0, x1, y1 = _parse_box(box)
    if x1 > width or y1 > height:
        raise ValidationError(f"box {[x0, y0, x1, y1]} exceeds image bounds {width}x{height}")
    thr = _validate_threshold(threshold)

    roi_a = img_a[y0:y1, x0:x1].astype(np.int32)
    roi_b = img_b[y0:y1, x0:x1].astype(np.int32)

    alpha_a = roi_a[:, :, 3]
    alpha_b = roi_b[:, :, 3]
    alpha_diff = np.abs(alpha_a - alpha_b)

    rgb_a = roi_a[:, :, :3] * alpha_a[:, :, np.newaxis]
    rgb_b = roi_b[:, :, :3] * alpha_b[:, :, np.newaxis]
    rgb_diff = np.abs(rgb_a - rgb_b)

    changed = (alpha_diff > thr) | np.any(rgb_diff > thr * 255, axis=2)

    ys, xs = np.nonzero(changed)
    count = int(ys.size)
    if count == 0:
        return 0, None

    bbox = [
        int(xs.min()) + x0,
        int(ys.min()) + y0,
        int(xs.max()) + x0 + 1,
        int(ys.max()) + y0 + 1,
    ]
    return count, bbox


def evaluate_manifest(manifest: object, base_dir: Path) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise ValidationError("Manifest root must be a JSON object")
    if "checks" not in manifest:
        raise ValidationError("Manifest missing required field 'checks'")
    checks = manifest["checks"]
    if not isinstance(checks, list) or not checks:
        raise ValidationError("Manifest 'checks' must be a non-empty list")

    seen_ids: set[str] = set()
    load_cached = functools.lru_cache(maxsize=2)(load_rgba_png)
    results: list[dict[str, Any]] = []

    for idx, entry in enumerate(checks):
        if not isinstance(entry, dict):
            raise ValidationError(f"Check at index {idx} must be an object")
        missing = [field for field in _REQUIRED_CHECK_FIELDS if field not in entry]
        if missing:
            raise ValidationError(f"Check at index {idx} missing fields: {', '.join(missing)}")

        check_id = entry["id"]
        if not isinstance(check_id, str) or not check_id.strip():
            raise ValidationError(f"Check at index {idx} has empty or invalid id")
        if check_id in seen_ids:
            raise ValidationError(f"Duplicate check id: {check_id!r}")
        seen_ids.add(check_id)

        box = _parse_box(entry["box"])
        threshold = _validate_threshold(entry["threshold"])
        min_changed = _require_int(entry["min_changed"], "min_changed")
        max_changed = _require_int(entry["max_changed"], "max_changed")

        roi_area = (box[2] - box[0]) * (box[3] - box[1])
        if min_changed < 0 or max_changed < 0:
            raise ValidationError(f"Check {check_id!r}: min_changed and max_changed must be >= 0")
        if min_changed > max_changed:
            raise ValidationError(f"Check {check_id!r}: min_changed exceeds max_changed")
        if max_changed > roi_area:
            raise ValidationError(f"Check {check_id!r}: max_changed ({max_changed}) exceeds ROI area ({roi_area})")

        path_a = resolve_safe_path(entry["a"], base_dir)
        path_b = resolve_safe_path(entry["b"], base_dir)

        count, bbox = compare_roi(load_cached(path_a), load_cached(path_b), box, threshold)
        passed = min_changed <= count <= max_changed
        results.append(
            {
                "id": check_id,
                "count": count,
                "bbox": bbox,
                "pass": passed,
            }
        )

    return {"pass": all(item["pass"] for item in results), "checks": results}


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"Invalid JSON constant: {value}")


def run_manifest_file(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise ValidationError(f"Manifest file not found: {manifest_path}")
    try:
        text = manifest_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValidationError(f"Failed to read manifest: {exc}") from exc
    try:
        manifest = json.loads(text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValidationError(f"Invalid JSON manifest: {exc}") from exc
    return evaluate_manifest(manifest, manifest_path.resolve().parent)


def main(argv: list[str] | None = None) -> int:
    parser = _ArgumentParser(
        prog="pose_response",
        description="Compare fixed-camera RGBA PNG pairs within ROI boxes.",
    )
    parser.add_argument("manifest", help="Path to manifest JSON file")

    try:
        args = parser.parse_args(argv)
        result = run_manifest_file(Path(args.manifest))
    except ValidationError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    print(json.dumps(result))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
