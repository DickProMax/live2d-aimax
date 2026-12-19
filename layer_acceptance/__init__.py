from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError

__all__ = [
    "A100_GPU_PATTERN",
    "FLOAT_EPS",
    "AlphaOverCompositor",
    "compute_sha256",
    "is_valid_a100_gpu",
    "composite_alpha_over",
    "evaluate_bundle",
]

FLOAT_EPS: float = 1e-9

# Matches real NVIDIA A100 variant strings as reported by nvidia-smi / CUDA.
# Note: this validates the self-reported manifest label only.
A100_GPU_PATTERN: re.Pattern[str] = re.compile(
    r"\A(?:(?:NVIDIA|Tesla) )?A100(?:-(?:SXM4?|PCIE|PCIe)-(?:40|80)GB| (?:40|80)GB (?:PCIe|PCIE))\Z"
)

_SHA256_PATTERN: re.Pattern[str] = re.compile(r"\A[0-9a-fA-F]{64}\Z")


def is_valid_a100_gpu(label: Any) -> bool:
    """Return True if *label* matches a real NVIDIA A100 variant name."""
    if not isinstance(label, str):
        return False
    return bool(A100_GPU_PATTERN.match(label))


def compute_sha256(path: Path | str) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


class AlphaOverCompositor:
    """Streaming back-to-front Porter-Duff source-over compositor."""

    def __init__(self, height: int, width: int) -> None:
        if height <= 0 or width <= 0:
            raise ValueError(f"Expected positive canvas dimensions, got {(height, width)}")
        self.height = height
        self.width = width
        self._out_pm = np.zeros((height, width, 3), dtype=np.float64)
        self._out_a = np.zeros((height, width, 1), dtype=np.float64)
        self.layer_count = 0

    def add_layer(self, layer: np.ndarray) -> None:
        if layer.shape != (self.height, self.width, 4):
            raise ValueError(
                f"Layer {self.layer_count} shape {layer.shape} does not match expected {(self.height, self.width, 4)}"
            )
        src_a = layer[..., 3:4].astype(np.float64)
        src_a /= 255.0
        src_pm = layer[..., :3].astype(np.float64)
        src_pm /= 255.0
        src_pm *= src_a
        inv_a = 1.0 - src_a
        self._out_pm *= inv_a
        self._out_pm += src_pm
        self._out_a *= inv_a
        self._out_a += src_a
        self.layer_count += 1

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        pm_rgb_255 = np.clip(self._out_pm * 255.0, 0.0, 255.0)
        alpha_255 = np.clip(self._out_a[..., 0] * 255.0, 0.0, 255.0)
        return pm_rgb_255, alpha_255


def composite_alpha_over(layers: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Composite straight-RGBA uint8 layers back-to-front using standard source-over.

    Parameters
    ----------
    layers:
        Non-empty iterable of uint8 arrays of identical shape ``(H, W, 4)``,
        ordered back (first) to front (last).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(pm_rgb_255, alpha_255)`` where ``pm_rgb_255`` has shape ``(H, W, 3)``
        and ``alpha_255`` has shape ``(H, W)``, both ``float64`` in ``[0.0, 255.0]``.
    """
    compositor: AlphaOverCompositor | None = None
    for layer in layers:
        if compositor is None:
            if layer.ndim != 3 or layer.shape[2] != 4:
                raise ValueError(f"Expected layer shape (H, W, 4), got {layer.shape}")
            compositor = AlphaOverCompositor(layer.shape[0], layer.shape[1])
        compositor.add_layer(layer)
    if compositor is None:
        raise ValueError("At least one RGBA layer is required for compositing")
    return compositor.finalize()


def _load_json_object(path: Path, label: str, errors: list[str]) -> dict[str, Any] | None:
    try:
        exists = path.exists()
        is_file = path.is_file() if exists else False
    except OSError as exc:
        errors.append(f"Cannot access {label} file {path}: {exc}")
        return None
    if not exists:
        errors.append(f"{label} file does not exist: {path}")
        return None
    if not is_file:
        errors.append(f"{label} path is not a regular file: {path}")
        return None
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        errors.append(f"Failed to read {label} file {path}: {exc}")
        return None
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        errors.append(f"Invalid JSON in {label} file {path}: {exc}")
        return None
    if not isinstance(data, dict):
        errors.append(f"{label} JSON root must be an object")
        return None
    return data


def _load_rgba_png(
    path: Path, label: str, errors: list[str]
) -> tuple[np.ndarray, tuple[int, int]] | None:
    try:
        exists = path.exists()
        is_file = path.is_file() if exists else False
    except OSError as exc:
        errors.append(f"Cannot access {label} file {path}: {exc}")
        return None
    if not exists:
        errors.append(f"{label} file does not exist: {path}")
        return None
    if not is_file:
        errors.append(f"{label} path is not a regular file: {path}")
        return None
    try:
        with Image.open(path) as img:
            img_format = img.format
            img_mode = img.mode
            img_size = img.size
            if img_format != "PNG":
                errors.append(
                    f"{label} must be a PNG image, got format {img_format!r}: {path}"
                )
                return None
            if img_mode != "RGBA":
                errors.append(
                    f"{label} must be RGBA mode, got mode {img_mode!r}: {path}"
                )
                return None
            width, height = img_size
            if width <= 0 or height <= 0:
                errors.append(f"{label} has non-positive dimensions {img_size}: {path}")
                return None
            arr = np.asarray(img, dtype=np.uint8).copy()
    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
        Image.DecompressionBombError,
    ) as exc:
        errors.append(f"Failed to load {label} PNG {path}: {exc}")
        return None

    if arr.ndim != 3 or arr.shape[2] != 4:
        errors.append(f"{label} decoded array shape is not (H, W, 4): {arr.shape}")
        return None
    return arr, img_size


def _load_binary_mask_png(
    path: Path,
    expected_size: tuple[int, int] | None,
    errors: list[str],
) -> np.ndarray | None:
    try:
        exists = path.exists()
        is_file = path.is_file() if exists else False
    except OSError as exc:
        errors.append(f"Cannot access mask file {path}: {exc}")
        return None
    if not exists:
        errors.append(f"Mask file does not exist: {path}")
        return None
    if not is_file:
        errors.append(f"Mask path is not a regular file: {path}")
        return None
    try:
        with Image.open(path) as img:
            img_format = img.format
            img_mode = img.mode
            img_size = img.size
            if img_format != "PNG":
                errors.append(
                    f"Mask must be a PNG image, got format {img_format!r}: {path}"
                )
                return None
            width, height = img_size
            if width <= 0 or height <= 0:
                errors.append(f"Mask has non-positive dimensions {img_size}: {path}")
                return None
            if expected_size is not None and img_size != expected_size:
                errors.append(
                    f"Mask dimensions {img_size} do not match source dimensions {expected_size}"
                )
                return None
            if img_mode == "1":
                mask_bool = np.asarray(img, dtype=bool).copy()
            elif img_mode == "L":
                arr = np.asarray(img, dtype=np.uint8).copy()
                if not bool(np.all((arr == 0) | (arr == 255))):
                    errors.append(
                        "Mask in mode 'L' must be strictly binary (only pixel values 0 or 255)"
                    )
                    return None
                mask_bool = arr == 255
            elif img_mode == "RGB":
                arr = np.asarray(img, dtype=np.uint8).copy()
                channels_equal = (arr[..., 0] == arr[..., 1]) & (arr[..., 1] == arr[..., 2])
                binary_vals = (arr[..., 0] == 0) | (arr[..., 0] == 255)
                if not bool(np.all(channels_equal & binary_vals)):
                    errors.append(
                        "Mask in mode 'RGB' must be strictly binary ((0,0,0) or (255,255,255))"
                    )
                    return None
                mask_bool = arr[..., 0] == 255
            elif img_mode == "RGBA":
                arr = np.asarray(img, dtype=np.uint8).copy()
                rgb = arr[..., :3]
                alpha = arr[..., 3]
                channels_equal = (rgb[..., 0] == rgb[..., 1]) & (rgb[..., 1] == rgb[..., 2])
                rgb_binary = (rgb[..., 0] == 0) | (rgb[..., 0] == 255)
                if bool(np.all(alpha == 255) and np.all(channels_equal & rgb_binary)):
                    mask_bool = rgb[..., 0] == 255
                elif bool(
                    np.all((alpha == 0) | (alpha == 255))
                    and np.all(rgb[alpha == 0] == 0)
                    and np.all(rgb[alpha == 255] == 255)
                ):
                    mask_bool = alpha == 255
                else:
                    errors.append("Mask in mode 'RGBA' must be strictly binary")
                    return None
            else:
                errors.append(
                    f"Unsupported mask image mode {img_mode!r}; expected binary '1', 'L', 'RGB', or 'RGBA'"
                )
                return None
    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
        Image.DecompressionBombError,
    ) as exc:
        errors.append(f"Failed to load mask PNG {path}: {exc}")
        return None

    if int(np.count_nonzero(mask_bool)) == 0:
        errors.append("Visible mask is empty (contains 0 visible pixels)")
        return None
    return mask_bool


def _validate_and_resolve_layer_path(
    raw_path: Any,
    bundle_root: Path,
    layer_label: str,
    errors: list[str],
) -> tuple[str, Path] | None:
    if not isinstance(raw_path, str) or not raw_path.strip():
        errors.append(f"{layer_label} 'path' must be a non-empty string")
        return None
    if "\x00" in raw_path:
        errors.append(f"{layer_label} 'path' contains a NUL byte")
        return None
    if raw_path.startswith(("/", "\\")):
        errors.append(f"{layer_label} 'path' must be relative, got {raw_path!r}")
        return None
    if raw_path.endswith(("/", "\\")):
        errors.append(
            f"{layer_label} 'path' must name a PNG file, not a directory: {raw_path!r}"
        )
        return None
    if PureWindowsPath(raw_path).drive:
        errors.append(
            f"{layer_label} 'path' must be relative without a drive prefix, got {raw_path!r}"
        )
        return None
    if PurePosixPath(raw_path).is_absolute() or Path(raw_path).is_absolute():
        errors.append(f"{layer_label} 'path' must be relative, got {raw_path!r}")
        return None

    normalized = raw_path.replace("\\", "/")
    parts = PurePosixPath(normalized).parts
    if not parts:
        errors.append(f"{layer_label} 'path' is empty: {raw_path!r}")
        return None

    filename = parts[-1]
    if filename in (".", ".."):
        errors.append(
            f"{layer_label} 'path' must end with a PNG filename, got {raw_path!r}"
        )
        return None
    fname_path = PurePosixPath(filename)
    if fname_path.suffix.lower() != ".png" or not fname_path.stem:
        errors.append(
            f"{layer_label} 'path' must have a .png filename, got {raw_path!r}"
        )
        return None

    candidate = bundle_root.joinpath(*parts)
    try:
        resolved = candidate.resolve(strict=False)
    except OSError as exc:
        errors.append(f"{layer_label} 'path' could not be resolved ({raw_path!r}): {exc}")
        return None

    if not resolved.is_relative_to(bundle_root) or resolved == bundle_root:
        errors.append(
            f"{layer_label} 'path' escapes bundle directory after resolve: {raw_path!r}"
        )
        return None

    if resolved.suffix.lower() != ".png" or not resolved.stem:
        errors.append(f"{layer_label} resolved path must be a .png file: {raw_path!r}")
        return None

    return normalized, resolved


def _find_participating_layer_ids(
    layer_refs: Sequence[tuple[str, Path]],
    mismatch_mask: np.ndarray,
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
    errors: list[str],
) -> list[str]:
    """Return layer IDs (back-to-front) with nonzero alpha on mismatching pixels."""
    crop_box = (x_min, y_min, x_max + 1, y_max + 1)
    sub_mismatch = mismatch_mask[y_min : y_max + 1, x_min : x_max + 1]
    participating: list[str] = []
    for layer_id, layer_path in layer_refs:
        try:
            with Image.open(layer_path) as img:
                alpha_crop = np.asarray(
                    img.crop(crop_box).getchannel("A"), dtype=np.uint8
                )
        except (
            UnidentifiedImageError,
            OSError,
            SyntaxError,
            ValueError,
            Image.DecompressionBombError,
        ) as exc:
            errors.append(
                f"Failed to inspect alpha for layer {layer_id!r} ({layer_path}): {exc}"
            )
            continue
        if bool(np.any(alpha_crop[sub_mismatch] > 0)):
            participating.append(layer_id)
    return participating


def evaluate_bundle(
    plan_path: Path | str,
    source_path: Path | str,
    mask_path: Path | str,
    bundle_dir: Path | str,
) -> dict[str, Any]:
    """Run full acceptance QA on a synthetic RGBA layer bundle.

    Never raises for invalid inputs; all validation and comparison failures are
    collected into the returned JSON-serializable report dictionary.
    """
    errors: list[str] = []

    plan_job_id: str | None = None
    plan_layer_ids: list[str] | None = None
    max_error: int | None = None
    manifest_job_id: str | None = None
    session_id: str | None = None
    observed_gpu: str | None = None
    require_a100 = True

    # 1. Validate plan JSON
    plan_data = _load_json_object(Path(plan_path), "Plan", errors)
    if plan_data is not None:
        # Legacy plans require a GPU label. Local jobs explicitly opt out in the plan.
        require_a100 = plan_data.get("require_a100", True)
        if not isinstance(require_a100, bool):
            errors.append("Plan 'require_a100' must be a boolean")

        raw_job_id = plan_data.get("job_id")
        if not isinstance(raw_job_id, str) or not raw_job_id.strip():
            errors.append("Plan 'job_id' must be a non-empty string")
        else:
            plan_job_id = raw_job_id

        raw_max_error = plan_data.get("max_error")
        if (
            isinstance(raw_max_error, bool)
            or not isinstance(raw_max_error, int)
            or raw_max_error < 0
            or raw_max_error > 255
        ):
            errors.append("Plan 'max_error' must be an integer between 0 and 255")
        else:
            max_error = raw_max_error

        raw_layer_ids = plan_data.get("layer_ids")
        if not isinstance(raw_layer_ids, list) or len(raw_layer_ids) == 0:
            errors.append("Plan 'layer_ids' must be a non-empty list of strings")
        else:
            bad_items = [
                i for i, item in enumerate(raw_layer_ids)
                if not isinstance(item, str) or not item.strip()
            ]
            if bad_items:
                errors.append(
                    f"Plan 'layer_ids' contains non-string or empty entries at indices {bad_items}"
                )
            else:
                seen_plan_ids: set[str] = set()
                dup_plan_ids: list[str] = []
                for lid in raw_layer_ids:
                    if lid in seen_plan_ids and lid not in dup_plan_ids:
                        dup_plan_ids.append(lid)
                    seen_plan_ids.add(lid)
                if dup_plan_ids:
                    errors.append(f"Plan 'layer_ids' contains duplicate ids: {dup_plan_ids}")
                else:
                    plan_layer_ids = list(raw_layer_ids)

    # 2. Load source reference RGBA PNG and compute SHA-256
    src_path = Path(source_path)
    source_arr: np.ndarray | None = None
    source_size: tuple[int, int] | None = None
    source_sha256: str | None = None
    source_loaded = _load_rgba_png(src_path, "Source", errors)
    if source_loaded is not None:
        source_arr, source_size = source_loaded
        try:
            source_sha256 = compute_sha256(src_path)
        except OSError as exc:
            errors.append(f"Failed to hash source file {src_path}: {exc}")

    # 3. Load and verify non-empty binary visible mask in identical canvas space
    mask_bool = _load_binary_mask_png(Path(mask_path), source_size, errors)

    # 4. Validate bundle directory and manifest.json
    bundle_path = Path(bundle_dir)
    bundle_root: Path | None = None
    manifest_data: dict[str, Any] | None = None
    try:
        bundle_exists = bundle_path.exists()
        bundle_is_dir = bundle_path.is_dir() if bundle_exists else False
    except OSError as exc:
        errors.append(f"Cannot access bundle directory {bundle_path}: {exc}")
        bundle_exists = False
        bundle_is_dir = False

    if not bundle_exists:
        errors.append(f"Bundle directory does not exist: {bundle_path}")
    elif not bundle_is_dir:
        errors.append(f"Bundle path is not a directory: {bundle_path}")
    else:
        try:
            bundle_root = bundle_path.resolve(strict=True)
        except OSError as exc:
            errors.append(f"Failed to resolve bundle directory {bundle_path}: {exc}")

    if bundle_root is not None:
        manifest_path = bundle_root / "manifest.json"
        try:
            manifest_resolved = manifest_path.resolve(strict=False)
        except OSError as exc:
            errors.append(f"Failed to resolve manifest.json: {exc}")
            manifest_resolved = None
        if manifest_resolved is not None:
            if not manifest_resolved.is_relative_to(bundle_root):
                errors.append("Bundle manifest.json escapes bundle directory after resolve")
            else:
                manifest_data = _load_json_object(manifest_path, "Manifest", errors)

    compositor: AlphaOverCompositor | None = None
    layer_refs: list[tuple[str, Path]] = []
    layers_ready = False

    if manifest_data is not None and bundle_root is not None:
        raw_m_job = manifest_data.get("job_id")
        if not isinstance(raw_m_job, str) or not raw_m_job.strip():
            errors.append("Manifest 'job_id' must be a non-empty string")
        else:
            manifest_job_id = raw_m_job
            if plan_job_id is not None and manifest_job_id != plan_job_id:
                errors.append(
                    f"Job identity mismatch: plan job_id={plan_job_id!r}, manifest job_id={manifest_job_id!r}"
                )

        raw_session = manifest_data.get("session_id")
        if not isinstance(raw_session, str) or not raw_session.strip():
            errors.append("Manifest 'session_id' must be a non-empty string")
        else:
            session_id = raw_session

        raw_gpu = manifest_data.get("observed_gpu")
        if isinstance(raw_gpu, str) and raw_gpu.strip():
            observed_gpu = raw_gpu
            if require_a100 and not is_valid_a100_gpu(observed_gpu):
                errors.append(f"Manifest 'observed_gpu' must be an NVIDIA A100 variant: {observed_gpu!r}")
        elif require_a100 or "observed_gpu" in manifest_data:
            errors.append("Manifest 'observed_gpu' must be a non-empty string")

        raw_src_sha = manifest_data.get("source_sha256")
        if not isinstance(raw_src_sha, str) or not _SHA256_PATTERN.match(raw_src_sha):
            errors.append("Manifest 'source_sha256' must be a 64-character hexadecimal string")
        elif source_sha256 is not None and raw_src_sha.lower() != source_sha256:
            errors.append(
                f"Manifest source_sha256 mismatch: expected {raw_src_sha.lower()}, got {source_sha256}"
            )

        raw_layers = manifest_data.get("layers")
        if not isinstance(raw_layers, list) or len(raw_layers) == 0:
            errors.append("Manifest 'layers' must be a non-empty list of layer objects")
        else:
            manifest_ids: list[str] = []
            seen_manifest_ids: set[str] = set()
            seen_norm_paths: set[str] = set()
            seen_resolved_paths: set[Path] = set()
            all_entries_valid = True
            plan_order_ok = (
                plan_layer_ids is not None
                and len(raw_layers) == len(plan_layer_ids)
                and all(
                    isinstance(item, dict) and item.get("id") == pid
                    for item, pid in zip(raw_layers, plan_layer_ids)
                )
            )
            if (
                plan_order_ok
                and source_size is not None
                and mask_bool is not None
                and max_error is not None
            ):
                width, height = source_size
                compositor = AlphaOverCompositor(height, width)

            for idx, entry in enumerate(raw_layers):
                layer_label = f"manifest.layers[{idx}]"
                if not isinstance(entry, dict):
                    errors.append(f"{layer_label} must be an object")
                    all_entries_valid = False
                    continue

                raw_lid = entry.get("id")
                if not isinstance(raw_lid, str) or not raw_lid.strip():
                    errors.append(f"{layer_label} 'id' must be a non-empty string")
                    all_entries_valid = False
                else:
                    manifest_ids.append(raw_lid)
                    if raw_lid in seen_manifest_ids:
                        errors.append(f"Duplicate layer id in manifest: {raw_lid!r}")
                        all_entries_valid = False
                    else:
                        seen_manifest_ids.add(raw_lid)
                    layer_label = f"layer {raw_lid!r} (index {idx})"

                raw_sha = entry.get("sha256")
                expected_sha_norm: str | None = None
                if not isinstance(raw_sha, str) or not _SHA256_PATTERN.match(raw_sha):
                    errors.append(
                        f"{layer_label} 'sha256' must be a 64-character hexadecimal string"
                    )
                else:
                    expected_sha_norm = raw_sha.lower()

                path_result = _validate_and_resolve_layer_path(
                    entry.get("path"), bundle_root, layer_label, errors
                )
                if path_result is None:
                    all_entries_valid = False
                    continue

                norm_path, resolved_path = path_result
                if norm_path in seen_norm_paths or resolved_path in seen_resolved_paths:
                    errors.append(
                        f"Duplicate layer path in manifest for {layer_label}: {entry.get('path')!r}"
                    )
                    all_entries_valid = False
                    continue
                seen_norm_paths.add(norm_path)
                seen_resolved_paths.add(resolved_path)

                try:
                    exists = resolved_path.exists()
                    is_file = resolved_path.is_file() if exists else False
                except OSError as exc:
                    errors.append(
                        f"{layer_label} path cannot be accessed ({entry.get('path')!r}): {exc}"
                    )
                    all_entries_valid = False
                    continue
                if not exists:
                    errors.append(f"{layer_label} file does not exist: {entry.get('path')!r}")
                    all_entries_valid = False
                    continue
                if not is_file:
                    errors.append(
                        f"{layer_label} path is not a regular file: {entry.get('path')!r}"
                    )
                    all_entries_valid = False
                    continue

                try:
                    actual_layer_sha = compute_sha256(resolved_path)
                except OSError as exc:
                    errors.append(
                        f"Failed to hash {layer_label} ({entry.get('path')!r}): {exc}"
                    )
                    all_entries_valid = False
                    continue
                if expected_sha_norm is not None and actual_layer_sha != expected_sha_norm:
                    errors.append(
                        f"{layer_label} SHA-256 mismatch: expected {expected_sha_norm}, got {actual_layer_sha}"
                    )

                loaded = _load_rgba_png(resolved_path, layer_label, errors)
                if loaded is None:
                    all_entries_valid = False
                    continue
                layer_arr, layer_size = loaded
                if source_size is not None and layer_size != source_size:
                    errors.append(
                        f"{layer_label} dimensions {layer_size} do not match source dimensions {source_size}"
                    )
                    all_entries_valid = False
                    continue
                if compositor is not None and all_entries_valid and isinstance(raw_lid, str):
                    compositor.add_layer(layer_arr)
                    layer_refs.append((raw_lid, resolved_path))
                del layer_arr

            layers_order_matches = False
            if plan_layer_ids is not None:
                plan_set = set(plan_layer_ids)
                manifest_set = set(manifest_ids)
                missing_ids = [lid for lid in plan_layer_ids if lid not in manifest_set]
                extra_ids = [lid for lid in manifest_ids if lid not in plan_set]
                if missing_ids:
                    errors.append(f"Manifest is missing required plan layer_ids: {missing_ids}")
                if extra_ids:
                    errors.append(
                        f"Manifest contains unexpected layer_ids not in plan: {extra_ids}"
                    )
                if (
                    not missing_ids
                    and not extra_ids
                    and len(manifest_ids) == len(plan_layer_ids)
                    and len(seen_manifest_ids) == len(manifest_ids)
                ):
                    if manifest_ids != plan_layer_ids:
                        errors.append(
                            f"Manifest layer order {manifest_ids} does not match plan layer_ids {plan_layer_ids}"
                        )
                    else:
                        layers_order_matches = True

            if (
                all_entries_valid
                and layers_order_matches
                and plan_layer_ids is not None
                and compositor is not None
                and compositor.layer_count == len(plan_layer_ids)
            ):
                layers_ready = True

    # 5. Composite back-to-front and compare premultiplied RGB + alpha on masked pixels
    max_measured_error: float | None = None
    max_measured_rgb_error: float | None = None
    max_measured_alpha_error: float | None = None
    masked_pixel_count: int | None = None
    mismatch_pixel_count: int | None = None
    mismatch_bbox: dict[str, int] | None = None
    participating_layer_ids: list[str] = []

    if (
        source_arr is not None
        and mask_bool is not None
        and max_error is not None
        and layers_ready
        and compositor is not None
    ):
        comp_pm_255, comp_a_255 = compositor.finalize()

        ref_a_255 = source_arr[..., 3].astype(np.float64)
        ref_pm_255 = source_arr[..., :3].astype(np.float64) * (ref_a_255[..., None] / 255.0)

        rgb_diff = np.abs(comp_pm_255 - ref_pm_255).max(axis=2)
        alpha_diff = np.abs(comp_a_255 - ref_a_255)

        rgb_diff = np.where(rgb_diff <= FLOAT_EPS, 0.0, rgb_diff)
        alpha_diff = np.where(alpha_diff <= FLOAT_EPS, 0.0, alpha_diff)
        pixel_err = np.maximum(rgb_diff, alpha_diff)

        masked_rgb = rgb_diff[mask_bool]
        masked_alpha = alpha_diff[mask_bool]
        masked_err = pixel_err[mask_bool]

        max_measured_rgb_error = float(masked_rgb.max())
        max_measured_alpha_error = float(masked_alpha.max())
        max_measured_error = float(masked_err.max())
        masked_pixel_count = int(masked_err.size)

        mismatch_mask = mask_bool & (pixel_err > float(max_error) + FLOAT_EPS)
        mismatch_ys, mismatch_xs = np.nonzero(mismatch_mask)
        mismatch_pixel_count = int(mismatch_ys.size)

        if mismatch_pixel_count > 0:
            x_min = int(mismatch_xs.min())
            y_min = int(mismatch_ys.min())
            x_max = int(mismatch_xs.max())
            y_max = int(mismatch_ys.max())
            mismatch_bbox = {
                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max,
                "width": x_max - x_min + 1,
                "height": y_max - y_min + 1,
            }
            participating_layer_ids = _find_participating_layer_ids(
                layer_refs, mismatch_mask, x_min, y_min, x_max, y_max, errors
            )
            errors.append(
                f"Masked composite error exceeds max_error ({max_error}): "
                f"max_measured_error={max_measured_error:.6f}, "
                f"mismatch_pixel_count={mismatch_pixel_count}"
            )

    return {
        "pass": len(errors) == 0,
        "job_id": plan_job_id if plan_job_id is not None else manifest_job_id,
        "session_id": session_id,
        "observed_gpu": observed_gpu,
        "max_error": max_error,
        "errors": errors,
        "max_measured_error": max_measured_error,
        "max_measured_rgb_error": max_measured_rgb_error,
        "max_measured_alpha_error": max_measured_alpha_error,
        "masked_pixel_count": masked_pixel_count,
        "mismatch_pixel_count": mismatch_pixel_count,
        "mismatch_bbox": mismatch_bbox,
        "participating_layer_ids": participating_layer_ids,
    }
