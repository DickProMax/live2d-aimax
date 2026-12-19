"""CLI for measured mesh triangle-area and alpha-coverage acceptance checks.

Passing verifies only the configured geometric area-ratio and alpha-coverage
thresholds on the provided frames; it does not prove realistic motion.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops

SAMPLE_LIMIT = 10
REQUIRED_TOP_KEYS = (
    "rest",
    "triangles",
    "min_area_ratio",
    "min_alpha",
    "max_hole_pixels",
    "frames",
)
REQUIRED_FRAME_KEYS = ("id", "vertices", "required_mask", "support_rgba")


class InputError(ValueError):
    """Raised when the manifest, paths, topology, or images are invalid."""


def _reject_json_constant(token: str) -> None:
    raise InputError(f"nonfinite JSON constant is not allowed: {token}")


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InputError(f"{name} must be an integer")
    return value


def _as_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputError(f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise InputError(f"{name} overflows float") from exc
    if not math.isfinite(number):
        raise InputError(f"{name} must be finite")
    return number


def _parse_vertices(
    raw: Any, name: str, expected_len: int | None = None
) -> list[tuple[float, float]]:
    if not isinstance(raw, list) or not raw:
        raise InputError(f"{name} must be a nonempty list of [x, y] pairs")
    if expected_len is not None and len(raw) != expected_len:
        raise InputError(f"{name} must have length {expected_len}")
    vertices: list[tuple[float, float]] = []
    for idx, pair in enumerate(raw):
        if not isinstance(pair, list) or len(pair) != 2:
            raise InputError(f"{name}[{idx}] must be a [x, y] pair")
        x = _as_number(pair[0], f"{name}[{idx}][0]")
        y = _as_number(pair[1], f"{name}[{idx}][1]")
        vertices.append((x, y))
    return vertices


def _parse_triangles(raw: Any, vertex_count: int) -> list[tuple[int, int, int]]:
    if not isinstance(raw, list) or not raw:
        raise InputError("triangles must be a nonempty list of index triples")
    triangles: list[tuple[int, int, int]] = []
    for idx, tri in enumerate(raw):
        if not isinstance(tri, list) or len(tri) != 3:
            raise InputError(f"triangles[{idx}] must be a 3-element list")
        i = _as_int(tri[0], f"triangles[{idx}][0]")
        j = _as_int(tri[1], f"triangles[{idx}][1]")
        k = _as_int(tri[2], f"triangles[{idx}][2]")
        if min(i, j, k) < 0 or max(i, j, k) >= vertex_count:
            raise InputError(f"triangles[{idx}] index out of range")
        if i == j or j == k or i == k:
            raise InputError(f"triangles[{idx}] has duplicate vertex indices")
        triangles.append((i, j, k))
    return triangles


def _signed_area2(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    name: str,
) -> float:
    area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if not math.isfinite(area2):
        raise InputError(f"{name} area is not finite")
    return area2


def _resolve_confined_path(manifest_dir: Path, raw: Any, name: str) -> Path:
    if not isinstance(raw, str) or not raw or chr(0) in raw:
        raise InputError(f"{name} must be a nonempty relative path string")
    if raw.startswith(("/", chr(92))):
        raise InputError(f"{name} must be a relative path")
    rel = Path(raw)
    if rel.is_absolute() or rel.drive or rel.root:
        raise InputError(f"{name} must be a relative path")
    try:
        resolved = (manifest_dir / rel).resolve(strict=True)
    except OSError as exc:
        raise InputError(f"{name} could not be resolved: {exc}") from exc
    try:
        resolved.relative_to(manifest_dir)
    except ValueError as exc:
        raise InputError(f"{name} escapes manifest directory") from exc
    if not resolved.is_file():
        raise InputError(f"{name} must point to a file")
    return resolved


def _load_required_mask(
    path: Path, expected_size: tuple[int, int] | None, name: str
) -> tuple[Image.Image, int, tuple[int, int]]:
    try:
        with Image.open(path) as img:
            if img.format != "PNG":
                raise InputError(f"{name} must be a PNG file")
            if img.mode not in ("L", "1"):
                raise InputError(f"{name} must have mode 'L' or '1', got {img.mode!r}")
            img.load()
            size = img.size
            if size[0] <= 0 or size[1] <= 0:
                raise InputError(f"{name} has invalid dimensions")
            if expected_size is not None and size != expected_size:
                raise InputError(
                    f"{name} size {size} does not match expected {expected_size}"
                )
            mask_l = img.copy() if img.mode == "L" else img.convert("L")
    except InputError:
        raise
    except Exception as exc:
        raise InputError(f"{name} failed to load as PNG: {exc}") from exc

    hist = mask_l.histogram()
    if any(hist[1:255]):
        raise InputError(f"{name} must be binary (only 0 and 255 values)")
    required_pixels = hist[255]
    if required_pixels == 0:
        raise InputError(f"{name} must define nonempty required coverage")
    return mask_l, required_pixels, size


def _load_support_alpha(
    path: Path, expected_size: tuple[int, int], name: str
) -> Image.Image:
    try:
        with Image.open(path) as img:
            if img.format != "PNG":
                raise InputError(f"{name} must be a PNG file")
            if img.mode != "RGBA":
                raise InputError(f"{name} must have mode 'RGBA', got {img.mode!r}")
            img.load()
            if img.size != expected_size:
                raise InputError(
                    f"{name} size {img.size} does not match expected {expected_size}"
                )
            return img.getchannel("A")
    except InputError:
        raise
    except Exception as exc:
        raise InputError(f"{name} failed to load as PNG: {exc}") from exc


def evaluate_manifest(manifest_path: Path) -> tuple[int, dict[str, Any]]:
    """Validate and evaluate a sweep manifest, returning (exit_code, report)."""
    try:
        resolved_manifest = manifest_path.resolve(strict=True)
        if not resolved_manifest.is_file():
            raise InputError("manifest path must point to a file")
        raw_text = resolved_manifest.read_text(encoding="utf-8")
    except InputError:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        raise InputError(f"failed to read manifest: {exc}") from exc

    try:
        data = json.loads(raw_text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise InputError(f"invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise InputError("manifest root must be a JSON object")

    missing_top = [key for key in REQUIRED_TOP_KEYS if key not in data]
    if missing_top:
        raise InputError(f"missing required keys: {', '.join(missing_top)}")

    rest = _parse_vertices(data["rest"], "rest")
    triangles = _parse_triangles(data["triangles"], len(rest))

    rest_areas: list[float] = []
    for idx, (i, j, k) in enumerate(triangles):
        area2 = _signed_area2(rest[i], rest[j], rest[k], f"rest.triangles[{idx}]")
        if area2 == 0.0:
            raise InputError(f"degenerate rest triangle at index {idx}")
        rest_areas.append(area2)

    min_area_ratio = _as_number(data["min_area_ratio"], "min_area_ratio")
    if not (0.0 < min_area_ratio <= 1.0):
        raise InputError("min_area_ratio must be in (0, 1]")

    min_alpha = _as_int(data["min_alpha"], "min_alpha")
    if not (1 <= min_alpha <= 255):
        raise InputError("min_alpha must be in 1..255")

    max_hole_pixels = _as_int(data["max_hole_pixels"], "max_hole_pixels")
    if max_hole_pixels < 0:
        raise InputError("max_hole_pixels must be nonnegative")

    frames_raw = data["frames"]
    if not isinstance(frames_raw, list) or not frames_raw:
        raise InputError("frames must be a nonempty list")

    manifest_dir = resolved_manifest.parent
    alpha_lut = [255 if value < min_alpha else 0 for value in range(256)]
    seen_ids: set[str] = set()
    expected_size: tuple[int, int] | None = None
    frame_reports: list[dict[str, Any]] = []
    overall_worst_ratio = math.inf

    for frame_idx, frame in enumerate(frames_raw):
        if not isinstance(frame, dict):
            raise InputError(f"frames[{frame_idx}] must be an object")
        missing_frame = [key for key in REQUIRED_FRAME_KEYS if key not in frame]
        if missing_frame:
            raise InputError(
                f"frames[{frame_idx}] missing required keys: {', '.join(missing_frame)}"
            )

        frame_id = frame["id"]
        if not isinstance(frame_id, str) or not frame_id:
            raise InputError(f"frames[{frame_idx}].id must be a nonempty string")
        if frame_id in seen_ids:
            raise InputError(f"duplicate frame id: {frame_id!r}")
        seen_ids.add(frame_id)

        vertices = _parse_vertices(
            frame["vertices"], f"frames[{frame_idx}].vertices", expected_len=len(rest)
        )

        mask_path = _resolve_confined_path(
            manifest_dir, frame["required_mask"], f"frames[{frame_idx}].required_mask"
        )
        support_path = _resolve_confined_path(
            manifest_dir, frame["support_rgba"], f"frames[{frame_idx}].support_rgba"
        )

        mask_l, required_pixels, expected_size = _load_required_mask(
            mask_path, expected_size, f"frames[{frame_idx}].required_mask"
        )
        alpha = _load_support_alpha(
            support_path, expected_size, f"frames[{frame_idx}].support_rgba"
        )

        reversed_count = 0
        low_area_count = 0
        sample_reversed: list[int] = []
        sample_low_area: list[int] = []
        worst_ratio = math.inf

        for tri_idx, ((i, j, k), rest_area2) in enumerate(zip(triangles, rest_areas)):
            frame_area2 = _signed_area2(
                vertices[i],
                vertices[j],
                vertices[k],
                f"frames[{frame_idx}].triangles[{tri_idx}]",
            )
            ratio = frame_area2 / rest_area2
            if not math.isfinite(ratio):
                raise InputError(
                    f"frames[{frame_idx}].triangles[{tri_idx}] area ratio is not finite"
                )
            if ratio == 0.0:
                ratio = 0.0
            if ratio < worst_ratio:
                worst_ratio = ratio
            if ratio < 0.0:
                reversed_count += 1
                if len(sample_reversed) < SAMPLE_LIMIT:
                    sample_reversed.append(tri_idx)
            elif ratio < min_area_ratio:
                low_area_count += 1
                if len(sample_low_area) < SAMPLE_LIMIT:
                    sample_low_area.append(tri_idx)

        if worst_ratio < overall_worst_ratio:
            overall_worst_ratio = worst_ratio

        low_alpha = alpha.point(alpha_lut, mode="L")
        hole_mask = ImageChops.darker(mask_l, low_alpha)
        hole_pixels = hole_mask.histogram()[255]
        bbox = hole_mask.getbbox()
        hole_bbox = list(bbox) if bbox is not None else None

        frame_passed = (
            reversed_count == 0
            and low_area_count == 0
            and hole_pixels <= max_hole_pixels
        )
        frame_reports.append(
            {
                "id": frame_id,
                "passed": frame_passed,
                "reversed_triangles": reversed_count,
                "low_area_triangles": low_area_count,
                "worst_area_ratio": worst_ratio,
                "sample_reversed_triangles": sample_reversed,
                "sample_low_area_triangles": sample_low_area,
                "required_pixels": required_pixels,
                "hole_pixels": hole_pixels,
                "hole_bbox": hole_bbox,
            }
        )

    failed_frame_count = sum(1 for item in frame_reports if not item["passed"])
    passed = failed_frame_count == 0
    assert expected_size is not None
    report: dict[str, Any] = {
        "passed": passed,
        "scope": "measured_geometry_and_alpha_checks_only",
        "thresholds": {
            "min_area_ratio": min_area_ratio,
            "min_alpha": min_alpha,
            "max_hole_pixels": max_hole_pixels,
        },
        "image_size": [expected_size[0], expected_size[1]],
        "triangle_count": len(triangles),
        "frame_count": len(frame_reports),
        "failed_frame_count": failed_frame_count,
        "worst_area_ratio": overall_worst_ratio,
        "frames": frame_reports,
    }
    return (0 if passed else 1), report


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        err = {"error": "usage: python -m motion_acceptance <sweep.json>"}
        sys.stderr.write(json.dumps(err, separators=(",", ":")) + "\n")
        return 2
    try:
        exit_code, report = evaluate_manifest(Path(args[0]))
    except InputError as exc:
        sys.stderr.write(json.dumps({"error": str(exc)}, separators=(",", ":")) + "\n")
        return 2
    sys.stdout.write(json.dumps(report, separators=(",", ":")) + "\n")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
