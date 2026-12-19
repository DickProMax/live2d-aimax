"""Compute per-pose newly exposed surface masks for 2D paper-cut animation."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import errno
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

NEUTRAL_ALPHA_MIN = 250
POSE_ALPHA_MAX = 5
MAX_POSE_ID_LENGTH = 64

POSE_ID_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_-]*", re.ASCII)

WINDOWS_RESERVED_NAMES = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)
RESERVED_OUTPUT_NAMES = frozenset({"union", "report"})
FORBIDDEN_POSE_IDS = WINDOWS_RESERVED_NAMES | RESERVED_OUTPUT_NAMES

STATUS_NEWLY_EXPOSED = "newly_exposed"
STATUS_NO_NEWLY_EXPOSED = "no_newly_exposed_area"


class OcclusionPlanError(ValueError):
    """Raised when inputs are invalid or output creation cannot proceed safely."""


@dataclass(frozen=True, slots=True)
class PoseInput:
    """Named pose foreground occluder PNG input."""

    pose_id: str
    path: Path


@dataclass(frozen=True, slots=True)
class MaskStats:
    """Pixel count and half-open bounding box [x0, y0, x1, y1] for a mask."""

    pixel_count: int
    bbox: list[int] | None

    @property
    def has_newly_exposed_area(self) -> bool:
        return self.pixel_count > 0

    @property
    def status(self) -> str:
        return STATUS_NEWLY_EXPOSED if self.pixel_count > 0 else STATUS_NO_NEWLY_EXPOSED

    def to_report_entry(self, mask_filename: str) -> dict[str, Any]:
        return {
            "mask": mask_filename,
            "pixel_count": self.pixel_count,
            "bbox": self.bbox,
            "has_newly_exposed_area": self.has_newly_exposed_area,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class PoseMaskFrame:
    """Single streamed pose result yielded by the mask generator."""

    pose_id: str
    mask: np.ndarray
    stats: MaskStats


def validate_pose_id(pose_id: str) -> str:
    """Validate a portable, Windows-safe, ASCII pose identifier."""
    if not isinstance(pose_id, str) or not pose_id:
        raise OcclusionPlanError("Pose ID must be a nonempty ASCII string")
    if len(pose_id) > MAX_POSE_ID_LENGTH:
        raise OcclusionPlanError(
            f"Pose ID {pose_id!r} exceeds maximum length of {MAX_POSE_ID_LENGTH}"
        )
    if not POSE_ID_PATTERN.fullmatch(pose_id):
        raise OcclusionPlanError(
            f"Invalid pose ID {pose_id!r}: must start with an ASCII letter and contain "
            "only ASCII letters, digits, underscores, or hyphens"
        )
    if pose_id.lower() in FORBIDDEN_POSE_IDS:
        raise OcclusionPlanError(f"Pose ID {pose_id!r} is reserved")
    return pose_id


def validate_pose_inputs(poses: Sequence[PoseInput]) -> list[PoseInput]:
    """Validate pose list for non-emptiness, valid IDs, and case-insensitive uniqueness."""
    if not poses:
        raise OcclusionPlanError("At least one --pose input is required")

    validated: list[PoseInput] = []
    seen_lower: set[str] = set()
    for item in poses:
        pose_id = validate_pose_id(item.pose_id)
        lowered = pose_id.lower()
        if lowered in seen_lower:
            raise OcclusionPlanError(
                f"Duplicate pose ID (case-insensitive): {pose_id!r}"
            )
        seen_lower.add(lowered)
        validated.append(PoseInput(pose_id=pose_id, path=Path(item.path)))
    return validated


def load_occluder_alpha(
    path: Path,
    *,
    label: str,
    expected_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Load alpha channel (L or RGBA) from a single-frame PNG without resizing."""
    if not path.is_file():
        raise OcclusionPlanError(f"{label} PNG not found or not a file: {path}")

    try:
        with Image.open(path, formats=["PNG"]) as img:
            if img.format != "PNG":
                raise OcclusionPlanError(f"{label} must be a PNG image: {path}")
            if getattr(img, "is_animated", False):
                raise OcclusionPlanError(f"{label} must be a single-frame PNG: {path}")
            if img.mode not in ("L", "RGBA"):
                raise OcclusionPlanError(
                    f"{label} PNG must have mode L or RGBA (got {img.mode!r}): {path}"
                )
            size = img.size
            if expected_size is not None and size != expected_size:
                raise OcclusionPlanError(
                    f"{label} PNG dimensions {size[0]}x{size[1]} do not match "
                    f"neutral {expected_size[0]}x{expected_size[1]}: {path}"
                )
            img.load()
            if img.mode == "L":
                alpha = np.array(img, dtype=np.uint8, copy=True)
            else:
                alpha_band = img.getchannel("A")
                try:
                    alpha = np.array(alpha_band, dtype=np.uint8, copy=True)
                finally:
                    alpha_band.close()
            return alpha, size
    except OcclusionPlanError:
        raise
    except (
        OSError,
        ValueError,
        SyntaxError,
        Image.UnidentifiedImageError,
        Image.DecompressionBombError,
    ) as exc:
        raise OcclusionPlanError(f"Invalid {label} PNG ({path}): {exc}") from exc


def load_binary_region(
    path: Path,
    *,
    expected_size: tuple[int, int],
) -> tuple[np.ndarray, int]:
    """Load an external artist-specified nonempty binary L (0/255) region PNG."""
    if not path.is_file():
        raise OcclusionPlanError(f"region PNG not found or not a file: {path}")

    try:
        with Image.open(path, formats=["PNG"]) as img:
            if img.format != "PNG":
                raise OcclusionPlanError(f"region must be a PNG image: {path}")
            if getattr(img, "is_animated", False):
                raise OcclusionPlanError(f"region must be a single-frame PNG: {path}")
            if img.mode != "L":
                raise OcclusionPlanError(
                    f"region PNG must strictly have mode L (got {img.mode!r}): {path}"
                )
            size = img.size
            if size != expected_size:
                raise OcclusionPlanError(
                    f"region PNG dimensions {size[0]}x{size[1]} do not match "
                    f"neutral {expected_size[0]}x{expected_size[1]}: {path}"
                )
            img.load()
            arr = np.asarray(img, dtype=np.uint8)
            if np.any((arr != 0) & (arr != 255)):
                raise OcclusionPlanError(
                    f"region PNG must be strictly binary (0 or 255 only): {path}"
                )
            region_mask = arr == 255
            pixel_count = int(np.count_nonzero(region_mask))
            if pixel_count == 0:
                raise OcclusionPlanError(
                    f"region PNG must be nonempty (no white 255 pixels): {path}"
                )
            return region_mask, pixel_count
    except OcclusionPlanError:
        raise
    except (
        OSError,
        ValueError,
        SyntaxError,
        Image.UnidentifiedImageError,
        Image.DecompressionBombError,
    ) as exc:
        raise OcclusionPlanError(f"Invalid region PNG ({path}): {exc}") from exc


def compute_mask_stats(mask: np.ndarray) -> MaskStats:
    """Compute pixel count and half-open [x0, y0, x1, y1] bounding box or None."""
    pixel_count = int(np.count_nonzero(mask))
    if pixel_count == 0:
        return MaskStats(pixel_count=0, bbox=None)

    row_indices = np.flatnonzero(mask.any(axis=1))
    col_indices = np.flatnonzero(mask.any(axis=0))
    bbox = [
        int(col_indices[0]),
        int(row_indices[0]),
        int(col_indices[-1]) + 1,
        int(row_indices[-1]) + 1,
    ]
    return MaskStats(pixel_count=pixel_count, bbox=bbox)


def write_binary_mask_png(mask: np.ndarray, path: Path) -> None:
    """Write a 2D boolean mask as an L-mode 0/255 PNG."""
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise OcclusionPlanError("Output mask must be a 2D boolean array")

    pixels = mask.astype(np.uint8)
    pixels *= 255
    img = Image.fromarray(pixels)
    try:
        if img.mode != "L":
            raise OcclusionPlanError(f"Unexpected output image mode: {img.mode!r}")
        img.save(path, format="PNG")
    finally:
        img.close()


def prepare_eligibility(
    neutral_path: Path,
    region_path: Path,
) -> tuple[np.ndarray, tuple[int, int], int]:
    """Load neutral and region PNGs and return (eligible_mask, canvas_size, region_pixels)."""
    neutral_alpha, canvas_size = load_occluder_alpha(neutral_path, label="neutral")
    neutral_opaque = neutral_alpha >= NEUTRAL_ALPHA_MIN
    del neutral_alpha

    region_mask, region_pixel_count = load_binary_region(
        region_path,
        expected_size=canvas_size,
    )
    eligible = region_mask & neutral_opaque
    del region_mask, neutral_opaque
    return eligible, canvas_size, region_pixel_count


def _stream_pose_masks(
    eligible: np.ndarray,
    canvas_size: tuple[int, int],
    validated_poses: Sequence[PoseInput],
) -> Iterator[PoseMaskFrame]:
    for pose in validated_poses:
        pose_alpha, _ = load_occluder_alpha(
            pose.path,
            label=f"pose {pose.pose_id!r}",
            expected_size=canvas_size,
        )
        mask = eligible & (pose_alpha <= POSE_ALPHA_MAX)
        del pose_alpha
        stats = compute_mask_stats(mask)
        yield PoseMaskFrame(pose_id=pose.pose_id, mask=mask, stats=stats)


def iter_pose_exposure_masks(
    neutral_path: Path,
    region_path: Path,
    poses: Sequence[PoseInput],
) -> Iterator[PoseMaskFrame]:
    """Reusable generator yielding one newly exposed surface mask per pose.

    Each pose PNG is decoded lazily as iteration advances so all decoded poses
    are never retained in memory simultaneously.
    """
    validated_poses = validate_pose_inputs(poses)
    eligible, canvas_size, _ = prepare_eligibility(Path(neutral_path), Path(region_path))
    return _stream_pose_masks(eligible, canvas_size, validated_poses)


def _validate_out_destination(out_dir: Path) -> tuple[Path, Path]:
    raw = os.fspath(out_dir)
    if not isinstance(raw, str) or not raw.strip():
        raise OcclusionPlanError("Output directory path must not be empty")
    if os.path.lexists(out_dir):
        raise OcclusionPlanError(f"Output path already exists: {out_dir}")

    resolved_out = Path(os.path.abspath(raw))
    if os.path.lexists(resolved_out):
        raise OcclusionPlanError(f"Output path already exists: {out_dir}")

    ancestor = resolved_out.parent
    while not os.path.lexists(ancestor):
        parent = ancestor.parent
        if parent == ancestor:
            raise OcclusionPlanError(f"Cannot resolve output parent directory: {out_dir}")
        ancestor = parent
    if not ancestor.is_dir():
        raise OcclusionPlanError(f"Output parent is not a directory: {ancestor}")

    return resolved_out, ancestor


_AT_FDCWD = -100
_RENAME_NOREPLACE = 1


def _check_platform_supported() -> None:
    if sys.platform != "win32" and not sys.platform.startswith("linux"):
        raise OcclusionPlanError(
            "Atomic no-clobber directory publish is not supported on platform "
            f"{sys.platform!r}"
        )


def _get_linux_renameat2() -> Any:
    func = None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        func = getattr(libc, "renameat2", None)
    except OSError:
        func = None
    if func is None:
        libc_name = ctypes.util.find_library("c")
        if libc_name:
            try:
                libc = ctypes.CDLL(libc_name, use_errno=True)
                func = getattr(libc, "renameat2", None)
            except OSError:
                func = None
    if func is None:
        raise OcclusionPlanError(
            "Atomic no-clobber directory publish requires libc renameat2 "
            "(not available on this system)"
        )
    func.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    func.restype = ctypes.c_int
    return func


def _publish_directory_windows(
    stage_dir: Path,
    dst_dir: Path,
    *,
    display_out: Path,
) -> None:
    try:
        os.rename(stage_dir, dst_dir)
    except FileExistsError as exc:
        raise OcclusionPlanError(f"Output path already exists: {display_out}") from exc


def _publish_directory_linux(
    stage_dir: Path,
    dst_dir: Path,
    *,
    display_out: Path,
) -> None:
    renameat2 = _get_linux_renameat2()
    ctypes.set_errno(0)
    rc = renameat2(
        _AT_FDCWD,
        os.fsencode(stage_dir),
        _AT_FDCWD,
        os.fsencode(dst_dir),
        _RENAME_NOREPLACE,
    )
    if rc == 0:
        return
    err = ctypes.get_errno()
    if err == errno.EEXIST:
        raise OcclusionPlanError(f"Output path already exists: {display_out}")
    unsupported = {errno.ENOSYS, errno.EINVAL}
    for attr in ("EOPNOTSUPP", "ENOTSUP"):
        code = getattr(errno, attr, None)
        if code is not None:
            unsupported.add(code)
    if err in unsupported:
        raise OcclusionPlanError(
            "Atomic no-clobber directory publish (renameat2 RENAME_NOREPLACE) "
            f"is not supported by this kernel or filesystem: {os.strerror(err)}"
        )
    raise OSError(err, os.strerror(err), os.fspath(dst_dir))


def _publish_directory_noclobber(
    stage_dir: Path,
    dst_dir: Path,
    *,
    display_out: Path,
) -> None:
    """Atomically publish a staged directory without clobbering any existing entry."""
    if sys.platform == "win32":
        _publish_directory_windows(stage_dir, dst_dir, display_out=display_out)
    elif sys.platform.startswith("linux"):
        _publish_directory_linux(stage_dir, dst_dir, display_out=display_out)
    else:
        raise OcclusionPlanError(
            "Atomic no-clobber directory publish is not supported on platform "
            f"{sys.platform!r}"
        )


def generate_occlusion_plan(
    neutral_path: Path,
    region_path: Path,
    poses: Sequence[PoseInput],
    out_dir: Path,
) -> dict[str, Any]:
    """Compute masks, stage all outputs separately, and publish atomically."""
    _check_platform_supported()
    out_path = Path(out_dir)
    resolved_out, stage_parent = _validate_out_destination(out_path)
    validated_poses = validate_pose_inputs(poses)
    eligible, canvas_size, region_pixel_count = prepare_eligibility(
        Path(neutral_path),
        Path(region_path),
    )

    width, height = canvas_size
    union_mask = np.zeros((height, width), dtype=np.bool_)
    pose_entries: dict[str, dict[str, Any]] = {}

    stage_dir = Path(
        tempfile.mkdtemp(prefix=".occlusion_plan_stage_", dir=stage_parent)
    )
    published = False
    try:
        for frame in _stream_pose_masks(eligible, canvas_size, validated_poses):
            mask_filename = f"{frame.pose_id}.png"
            write_binary_mask_png(frame.mask, stage_dir / mask_filename)
            union_mask |= frame.mask
            pose_entries[frame.pose_id] = frame.stats.to_report_entry(mask_filename)
            del frame

        union_stats = compute_mask_stats(union_mask)
        write_binary_mask_png(union_mask, stage_dir / "union.png")

        report: dict[str, Any] = {
            "schema_version": 1,
            "canvas": {"width": width, "height": height},
            "thresholds": {
                "neutral_alpha_min": NEUTRAL_ALPHA_MIN,
                "pose_alpha_max": POSE_ALPHA_MAX,
            },
            "bbox_format": "xyxy_half_open",
            "region_pixel_count": region_pixel_count,
            "has_newly_exposed_area": union_stats.has_newly_exposed_area,
            "status": union_stats.status,
            "poses": pose_entries,
            "union": union_stats.to_report_entry("union.png"),
        }

        report_path = stage_dir / "report.json"
        report_path.write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )

        try:
            resolved_out.parent.mkdir(parents=True, exist_ok=True)
        except (FileExistsError, NotADirectoryError) as exc:
            raise OcclusionPlanError(
                f"Output parent is not a directory: {resolved_out.parent}"
            ) from exc
        if not resolved_out.parent.is_dir():
            raise OcclusionPlanError(
                f"Output parent is not a directory: {resolved_out.parent}"
            )

        _publish_directory_noclobber(stage_dir, resolved_out, display_out=out_path)
        published = True
        return report
    finally:
        if not published:
            shutil.rmtree(stage_dir, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="occlusion_plan",
        description=(
            "Compute per-pose newly exposed surface masks within an external "
            "binary anatomical region PNG."
        ),
    )
    parser.add_argument(
        "--neutral",
        required=True,
        type=Path,
        metavar="PATH",
        help="Neutral foreground occluder PNG (mode L or RGBA).",
    )
    parser.add_argument(
        "--region",
        required=True,
        type=Path,
        metavar="PATH",
        help="External artist-specified nonempty binary region PNG (mode L, 0/255).",
    )
    parser.add_argument(
        "--pose",
        action="append",
        nargs=2,
        required=True,
        metavar=("ID", "PATH"),
        help="Pose identifier and foreground occluder PNG path (repeat for N poses).",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        metavar="NEW_DIRECTORY",
        help="New output directory (refuses to overwrite any existing path).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    poses = [PoseInput(pose_id=pose_id, path=Path(path)) for pose_id, path in args.pose]
    try:
        report = generate_occlusion_plan(
            neutral_path=args.neutral,
            region_path=args.region,
            poses=poses,
            out_dir=args.out,
        )
    except (OcclusionPlanError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not report["has_newly_exposed_area"]:
        print("No newly exposed area.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
