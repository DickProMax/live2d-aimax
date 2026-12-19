"""Targeted unit and CLI tests for occlusion_plan."""

from __future__ import annotations

import ctypes
import errno
import gc
import json
import os
import subprocess
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import occlusion_plan  # noqa: E402


def save_l_png(path: Path, array: np.ndarray) -> Path:
    assert array.dtype == np.uint8 and array.ndim == 2
    img = Image.fromarray(array)
    try:
        assert img.mode == "L"
        img.save(path, format="PNG")
    finally:
        img.close()
    return path


def save_rgba_png(path: Path, array: np.ndarray) -> Path:
    assert array.dtype == np.uint8 and array.ndim == 3 and array.shape[2] == 4
    img = Image.fromarray(array)
    try:
        assert img.mode == "RGBA"
        img.save(path, format="PNG")
    finally:
        img.close()
    return path


def read_mask_array(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        assert img.format == "PNG"
        assert img.mode == "L"
        arr = np.array(img, dtype=np.uint8, copy=True)
    assert np.all((arr == 0) | (arr == 255))
    return arr


def run_cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{existing}" if existing else str(ROOT)
    return subprocess.run(
        [sys.executable, "-m", "occlusion_plan", *(str(a) for a in args)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def assert_no_stage_leftovers(parent: Path) -> None:
    leftovers = [
        p.name for p in parent.iterdir() if p.name.startswith(".occlusion_plan_stage_")
    ]
    assert leftovers == []


def test_exact_alpha_thresholds(tmp_path: Path) -> None:
    # 2x4 canvas covering every boundary around neutral >= 250 and pose <= 5.
    neutral = np.array(
        [
            [249, 250, 250, 255],
            [255, 249, 250, 255],
        ],
        dtype=np.uint8,
    )
    pose = np.array(
        [
            [0, 0, 5, 5],
            [6, 5, 6, 255],
        ],
        dtype=np.uint8,
    )
    region = np.full((2, 4), 255, dtype=np.uint8)

    neutral_path = save_l_png(tmp_path / "neutral.png", neutral)
    region_path = save_l_png(tmp_path / "region.png", region)
    pose_path = save_l_png(tmp_path / "pose.png", pose)
    out_dir = tmp_path / "out"

    proc = run_cli(
        "--neutral",
        neutral_path,
        "--region",
        region_path,
        "--pose",
        "THRESH",
        pose_path,
        "--out",
        out_dir,
    )
    assert proc.returncode == 0, proc.stderr

    expected = np.array(
        [
            [0, 255, 255, 255],
            [0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    assert np.array_equal(read_mask_array(out_dir / "THRESH.png"), expected)
    assert np.array_equal(read_mask_array(out_dir / "union.png"), expected)

    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["canvas"] == {"width": 4, "height": 2}
    assert report["has_newly_exposed_area"] is True
    assert report["status"] == "newly_exposed"
    assert report["poses"]["THRESH"]["pixel_count"] == 3
    assert report["poses"]["THRESH"]["bbox"] == [1, 0, 4, 1]
    assert report["union"]["pixel_count"] == 3
    assert report["union"]["bbox"] == [1, 0, 4, 1]


def test_rgba_uses_alpha_only_and_rejects_rgb_mode(tmp_path: Path) -> None:
    # High RGB with low alpha must NOT count as neutral; black RGB with alpha=255 MUST count.
    neutral_rgba = np.zeros((3, 3, 4), dtype=np.uint8)
    neutral_rgba[:, :, :3] = 255  # bright white RGB everywhere
    neutral_rgba[0, 0, 3] = 249   # below threshold despite white RGB
    neutral_rgba[1, 1] = [0, 0, 0, 250]  # black RGB, exact alpha threshold
    neutral_rgba[2, 2] = [10, 20, 30, 255]

    pose_rgba = np.zeros((3, 3, 4), dtype=np.uint8)
    pose_rgba[:, :, :3] = 255     # white RGB everywhere
    pose_rgba[:, :, 3] = 200      # opaque by default
    pose_rgba[1, 1] = [255, 255, 255, 5]   # exposed despite white RGB
    pose_rgba[2, 2] = [0, 0, 0, 6]         # still occluded despite black RGB

    region = np.full((3, 3), 255, dtype=np.uint8)

    neutral_path = save_rgba_png(tmp_path / "neutral_rgba.png", neutral_rgba)
    pose_path = save_rgba_png(tmp_path / "pose_rgba.png", pose_rgba)
    region_path = save_l_png(tmp_path / "region.png", region)
    out_dir = tmp_path / "out_rgba"

    proc = run_cli(
        "--neutral",
        neutral_path,
        "--region",
        region_path,
        "--pose",
        "ALPHA",
        pose_path,
        "--out",
        out_dir,
    )
    assert proc.returncode == 0, proc.stderr

    expected = np.zeros((3, 3), dtype=np.uint8)
    expected[1, 1] = 255
    assert np.array_equal(read_mask_array(out_dir / "ALPHA.png"), expected)

    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["poses"]["ALPHA"]["pixel_count"] == 1
    assert report["poses"]["ALPHA"]["bbox"] == [1, 1, 2, 2]

    # RGB PNG (no alpha channel) must be rejected with exit code 2 and no output.
    rgb_path = tmp_path / "rgb_invalid.png"
    Image.fromarray(np.full((3, 3, 3), 255, dtype=np.uint8)).save(rgb_path, format="PNG")
    bad_out = tmp_path / "out_rgb_fail"
    bad_proc = run_cli(
        "--neutral",
        neutral_path,
        "--region",
        region_path,
        "--pose",
        "BAD",
        rgb_path,
        "--out",
        bad_out,
    )
    assert bad_proc.returncode == 2
    assert bad_proc.stderr.strip()
    assert not bad_out.exists()
    assert_no_stage_leftovers(tmp_path)


def test_overlap_union_counts_and_half_open_bboxes(tmp_path: Path) -> None:
    neutral = np.full((6, 8), 255, dtype=np.uint8)
    region = np.full((6, 8), 255, dtype=np.uint8)

    # LEFT exposes x in [1, 4), y in [1, 3) -> 6 pixels
    left_pose = np.full((6, 8), 255, dtype=np.uint8)
    left_pose[1:3, 1:4] = 0

    # RIGHT exposes x in [3, 6), y in [2, 5) -> 9 pixels
    # Overlap is single pixel (x=3, y=2), so union is 6 + 9 - 1 = 14 pixels.
    right_pose = np.full((6, 8), 255, dtype=np.uint8)
    right_pose[2:5, 3:6] = 4

    neutral_path = save_l_png(tmp_path / "n.png", neutral)
    region_path = save_l_png(tmp_path / "r.png", region)
    left_path = save_l_png(tmp_path / "left.png", left_pose)
    right_path = save_l_png(tmp_path / "right.png", right_pose)
    out_dir = tmp_path / "union_out"

    proc = run_cli(
        "--neutral",
        neutral_path,
        "--region",
        region_path,
        "--pose",
        "LEFT",
        left_path,
        "--pose",
        "RIGHT",
        right_path,
        "--out",
        out_dir,
    )
    assert proc.returncode == 0, proc.stderr

    left_mask = read_mask_array(out_dir / "LEFT.png")
    right_mask = read_mask_array(out_dir / "RIGHT.png")
    union_mask = read_mask_array(out_dir / "union.png")
    assert np.array_equal(union_mask, np.maximum(left_mask, right_mask))

    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["poses"]["LEFT"]["pixel_count"] == 6
    assert report["poses"]["LEFT"]["bbox"] == [1, 1, 4, 3]
    assert report["poses"]["RIGHT"]["pixel_count"] == 9
    assert report["poses"]["RIGHT"]["bbox"] == [3, 2, 6, 5]
    assert report["union"]["pixel_count"] == 14
    assert report["union"]["bbox"] == [1, 1, 6, 5]


def test_zero_pixel_result_valid_and_explicit(tmp_path: Path) -> None:
    neutral = np.full((5, 5), 255, dtype=np.uint8)
    region = np.zeros((5, 5), dtype=np.uint8)
    region[1:4, 1:4] = 255
    # Pose stays opaque over the entire region -> zero newly exposed pixels.
    pose = np.full((5, 5), 255, dtype=np.uint8)
    pose[0, 0] = 0  # outside region

    neutral_path = save_l_png(tmp_path / "neutral.png", neutral)
    region_path = save_l_png(tmp_path / "region.png", region)
    pose_path = save_l_png(tmp_path / "pose.png", pose)
    out_dir = tmp_path / "zero_out"

    proc = run_cli(
        "--neutral",
        neutral_path,
        "--region",
        region_path,
        "--pose",
        "STILL",
        pose_path,
        "--out",
        out_dir,
    )
    assert proc.returncode == 0, proc.stderr
    assert "no newly exposed area" in proc.stdout.lower()

    still_mask = read_mask_array(out_dir / "STILL.png")
    union_mask = read_mask_array(out_dir / "union.png")
    assert still_mask.shape == (5, 5) and np.count_nonzero(still_mask) == 0
    assert union_mask.shape == (5, 5) and np.count_nonzero(union_mask) == 0

    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["has_newly_exposed_area"] is False
    assert report["status"] == "no_newly_exposed_area"
    assert report["poses"]["STILL"]["pixel_count"] == 0
    assert report["poses"]["STILL"]["bbox"] is None
    assert report["poses"]["STILL"]["has_newly_exposed_area"] is False
    assert report["poses"]["STILL"]["status"] == "no_newly_exposed_area"
    assert report["union"]["pixel_count"] == 0
    assert report["union"]["bbox"] is None
    assert report["union"]["has_newly_exposed_area"] is False
    assert report["union"]["status"] == "no_newly_exposed_area"


def test_region_independence_and_arbitrary_input_paths(tmp_path: Path) -> None:
    # Same neutral and pose occluders; exposure spans entire canvas.
    neutral = np.full((6, 6), 255, dtype=np.uint8)
    pose = np.zeros((6, 6), dtype=np.uint8)

    region_a = np.zeros((6, 6), dtype=np.uint8)
    region_a[0:2, 0:2] = 255

    region_b = np.zeros((6, 6), dtype=np.uint8)
    region_b[3:6, 4:6] = 255

    # Use arbitrary user-chosen paths including a PNG without .png extension.
    sub = tmp_path / "custom_inputs"
    sub.mkdir()
    neutral_path = save_l_png(sub / "neutral_layer.dat", neutral)
    pose_path = save_l_png(sub / "pose_layer", pose)
    region_a_path = save_l_png(sub / "region_a.bin", region_a)
    region_b_path = save_l_png(sub / "region_b.png", region_b)

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"

    proc_a = run_cli(
        "--neutral", neutral_path, "--region", region_a_path,
        "--pose", "TURN", pose_path, "--out", out_a,
    )
    proc_b = run_cli(
        "--neutral", neutral_path, "--region", region_b_path,
        "--pose", "TURN", pose_path, "--out", out_b,
    )
    assert proc_a.returncode == 0, proc_a.stderr
    assert proc_b.returncode == 0, proc_b.stderr

    # Output strictly equals each external binary region; nothing outside leaks in.
    assert np.array_equal(read_mask_array(out_a / "TURN.png"), region_a)
    assert np.array_equal(read_mask_array(out_b / "TURN.png"), region_b)

    report_a = json.loads((out_a / "report.json").read_text(encoding="utf-8"))
    report_b = json.loads((out_b / "report.json").read_text(encoding="utf-8"))
    assert report_a["poses"]["TURN"]["bbox"] == [0, 0, 2, 2]
    assert report_b["poses"]["TURN"]["bbox"] == [4, 3, 6, 6]


def test_malformed_and_non_png_images_rejected(tmp_path: Path) -> None:
    valid = np.full((4, 4), 255, dtype=np.uint8)
    neutral_path = save_l_png(tmp_path / "neutral.png", valid)
    region_path = save_l_png(tmp_path / "region.png", valid)
    good_pose_path = save_l_png(tmp_path / "good_pose.png", np.zeros((4, 4), dtype=np.uint8))

    # 1. Corrupt/truncated PNG bytes (as second pose so staging rollback is exercised).
    corrupt_png = tmp_path / "corrupt.png"
    corrupt_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"not-valid-idat-data")
    out_corrupt = tmp_path / "out_corrupt"
    proc = run_cli(
        "--neutral", neutral_path,
        "--region", region_path,
        "--pose", "GOOD", good_pose_path,
        "--pose", "BAD", corrupt_png,
        "--out", out_corrupt,
    )
    assert proc.returncode == 2
    assert proc.stderr.strip()
    assert not out_corrupt.exists()
    assert_no_stage_leftovers(tmp_path)

    # 2. Valid JPEG disguised with a .png extension must be rejected (PNG only).
    jpeg_path = tmp_path / "fake.png"
    Image.fromarray(valid).save(jpeg_path, format="JPEG")
    out_jpeg = tmp_path / "out_jpeg"
    proc_jpeg = run_cli(
        "--neutral", neutral_path,
        "--region", region_path,
        "--pose", "JPG", jpeg_path,
        "--out", out_jpeg,
    )
    assert proc_jpeg.returncode == 2
    assert proc_jpeg.stderr.strip()
    assert not out_jpeg.exists()
    assert_no_stage_leftovers(tmp_path)

    # 3. Missing file.
    out_missing = tmp_path / "out_missing"
    proc_missing = run_cli(
        "--neutral", neutral_path,
        "--region", region_path,
        "--pose", "MISS", tmp_path / "does_not_exist.png",
        "--out", out_missing,
    )
    assert proc_missing.returncode == 2
    assert not out_missing.exists()
    assert_no_stage_leftovers(tmp_path)


def test_wrong_canvas_dimensions_rejected(tmp_path: Path) -> None:
    neutral_path = save_l_png(tmp_path / "neutral.png", np.full((4, 6), 255, dtype=np.uint8))
    region_ok = save_l_png(tmp_path / "region_ok.png", np.full((4, 6), 255, dtype=np.uint8))
    region_bad = save_l_png(tmp_path / "region_bad.png", np.full((6, 4), 255, dtype=np.uint8))
    pose_ok = save_l_png(tmp_path / "pose_ok.png", np.zeros((4, 6), dtype=np.uint8))
    pose_bad = save_l_png(tmp_path / "pose_bad.png", np.zeros((4, 5), dtype=np.uint8))

    # Region dimension mismatch (transposed 6x4 vs 4x6).
    out_r = tmp_path / "out_region_mismatch"
    proc_r = run_cli(
        "--neutral", neutral_path, "--region", region_bad,
        "--pose", "P1", pose_ok, "--out", out_r,
    )
    assert proc_r.returncode == 2
    assert not out_r.exists()
    assert_no_stage_leftovers(tmp_path)

    # Pose dimension mismatch.
    out_p = tmp_path / "out_pose_mismatch"
    proc_p = run_cli(
        "--neutral", neutral_path, "--region", region_ok,
        "--pose", "P1", pose_ok,
        "--pose", "P2", pose_bad,
        "--out", out_p,
    )
    assert proc_p.returncode == 2
    assert not out_p.exists()
    assert_no_stage_leftovers(tmp_path)


def test_invalid_binary_region_rejected(tmp_path: Path) -> None:
    neutral_path = save_l_png(tmp_path / "neutral.png", np.full((4, 4), 255, dtype=np.uint8))
    pose_path = save_l_png(tmp_path / "pose.png", np.zeros((4, 4), dtype=np.uint8))

    # 1. Grayscale value 128 inside region (not strictly 0/255).
    gray_region = np.zeros((4, 4), dtype=np.uint8)
    gray_region[0, 0] = 255
    gray_region[1, 1] = 128
    gray_path = save_l_png(tmp_path / "region_gray.png", gray_region)
    out_gray = tmp_path / "out_gray"
    proc = run_cli(
        "--neutral", neutral_path, "--region", gray_path,
        "--pose", "P1", pose_path, "--out", out_gray,
    )
    assert proc.returncode == 2
    assert not out_gray.exists()

    # 2. Empty region (all zeros).
    empty_path = save_l_png(tmp_path / "region_empty.png", np.zeros((4, 4), dtype=np.uint8))
    out_empty = tmp_path / "out_empty"
    proc_empty = run_cli(
        "--neutral", neutral_path, "--region", empty_path,
        "--pose", "P1", pose_path, "--out", out_empty,
    )
    assert proc_empty.returncode == 2
    assert not out_empty.exists()

    # 3. RGBA region even when all channels are 0/255 (must be strictly L).
    rgba_region = np.full((4, 4, 4), 255, dtype=np.uint8)
    rgba_path = save_rgba_png(tmp_path / "region_rgba.png", rgba_region)
    out_rgba = tmp_path / "out_rgba_region"
    proc_rgba = run_cli(
        "--neutral", neutral_path, "--region", rgba_path,
        "--pose", "P1", pose_path, "--out", out_rgba,
    )
    assert proc_rgba.returncode == 2
    assert not out_rgba.exists()

    # 4. 1-bit mode '1' PNG (must be strictly mode L).
    one_bit_path = tmp_path / "region_1bit.png"
    Image.fromarray(np.full((4, 4), 255, dtype=np.uint8)).convert("1").save(
        one_bit_path, format="PNG"
    )
    out_1bit = tmp_path / "out_1bit"
    proc_1bit = run_cli(
        "--neutral", neutral_path, "--region", one_bit_path,
        "--pose", "P1", pose_path, "--out", out_1bit,
    )
    assert proc_1bit.returncode == 2
    assert not out_1bit.exists()
    assert_no_stage_leftovers(tmp_path)


@pytest.mark.parametrize(
    "bad_id",
    [
        "1left",
        "_left",
        "left.png",
        "left/right",
        "left right",
        "l\u00ebft",
        "a" * 65,
        "union",
        "UNION",
        "report",
        "Report",
        "CON",
        "con",
        "PRN",
        "aux",
        "NUL",
        "COM1",
        "com9",
        "LPT1",
        "lpt9",
    ],
)
def test_invalid_pose_ids_rejected(tmp_path: Path, bad_id: str) -> None:
    neutral_path = save_l_png(tmp_path / "n.png", np.full((2, 2), 255, dtype=np.uint8))
    region_path = save_l_png(tmp_path / "r.png", np.full((2, 2), 255, dtype=np.uint8))
    pose_path = save_l_png(tmp_path / "p.png", np.zeros((2, 2), dtype=np.uint8))
    out_dir = tmp_path / "out"

    proc = run_cli(
        "--neutral", neutral_path, "--region", region_path,
        "--pose", bad_id, pose_path, "--out", out_dir,
    )
    assert proc.returncode == 2
    assert proc.stderr.strip()
    assert not out_dir.exists()


def test_case_insensitive_duplicate_pose_ids_rejected(tmp_path: Path) -> None:
    neutral_path = save_l_png(tmp_path / "n.png", np.full((2, 2), 255, dtype=np.uint8))
    region_path = save_l_png(tmp_path / "r.png", np.full((2, 2), 255, dtype=np.uint8))
    p1 = save_l_png(tmp_path / "p1.png", np.zeros((2, 2), dtype=np.uint8))
    p2 = save_l_png(tmp_path / "p2.png", np.zeros((2, 2), dtype=np.uint8))
    out_dir = tmp_path / "out_dup"

    proc = run_cli(
        "--neutral", neutral_path, "--region", region_path,
        "--pose", "LEFT", p1,
        "--pose", "left", p2,
        "--out", out_dir,
    )
    assert proc.returncode == 2
    assert not out_dir.exists()
    assert_no_stage_leftovers(tmp_path)


def test_output_collision_refuses_existing_empty_dir_nonempty_dir_and_file(
    tmp_path: Path,
) -> None:
    neutral_path = save_l_png(tmp_path / "n.png", np.full((2, 2), 255, dtype=np.uint8))
    region_path = save_l_png(tmp_path / "r.png", np.full((2, 2), 255, dtype=np.uint8))
    pose_path = save_l_png(tmp_path / "p.png", np.zeros((2, 2), dtype=np.uint8))

    # 1. Existing EMPTY directory must NOT be overwritten.
    empty_dir = tmp_path / "existing_empty"
    empty_dir.mkdir()
    proc_empty = run_cli(
        "--neutral", neutral_path, "--region", region_path,
        "--pose", "LEFT", pose_path, "--out", empty_dir,
    )
    assert proc_empty.returncode == 2
    assert list(empty_dir.iterdir()) == []
    assert_no_stage_leftovers(tmp_path)

    # 2. Existing non-empty directory must remain untouched.
    nonempty_dir = tmp_path / "existing_nonempty"
    nonempty_dir.mkdir()
    sentinel = nonempty_dir / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    proc_nonempty = run_cli(
        "--neutral", neutral_path, "--region", region_path,
        "--pose", "LEFT", pose_path, "--out", nonempty_dir,
    )
    assert proc_nonempty.returncode == 2
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert [p.name for p in nonempty_dir.iterdir()] == ["keep.txt"]

    # 3. Existing regular file must remain untouched.
    existing_file = tmp_path / "existing_file"
    existing_file.write_text("payload", encoding="utf-8")
    proc_file = run_cli(
        "--neutral", neutral_path, "--region", region_path,
        "--pose", "LEFT", pose_path, "--out", existing_file,
    )
    assert proc_file.returncode == 2
    assert existing_file.is_file()
    assert existing_file.read_text(encoding="utf-8") == "payload"


def test_poses_streamed_lazily_without_retaining_all_decoded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    neutral_path = save_l_png(tmp_path / "n.png", np.full((4, 4), 255, dtype=np.uint8))
    region_path = save_l_png(tmp_path / "r.png", np.full((4, 4), 255, dtype=np.uint8))
    poses = [
        occlusion_plan.PoseInput(
            pose_id=f"P{i}",
            path=save_l_png(tmp_path / f"p{i}.png", np.zeros((4, 4), dtype=np.uint8)),
        )
        for i in range(4)
    ]

    decoded_labels: list[str] = []
    real_loader = occlusion_plan.load_occluder_alpha

    def tracking_loader(
        path: Path, *, label: str, expected_size: tuple[int, int] | None = None
    ) -> tuple[np.ndarray, tuple[int, int]]:
        decoded_labels.append(label)
        return real_loader(path, label=label, expected_size=expected_size)

    monkeypatch.setattr(occlusion_plan, "load_occluder_alpha", tracking_loader)

    # Creating the generator decodes only neutral; poses decode strictly one per next().
    gen = occlusion_plan.iter_pose_exposure_masks(neutral_path, region_path, poses)
    assert decoded_labels == ["neutral"]

    first = next(gen)
    assert first.pose_id == "P0"
    assert len(decoded_labels) == 2

    second = next(gen)
    assert second.pose_id == "P1"
    assert len(decoded_labels) == 3
    gen.close()

    # Verify generate_occlusion_plan does not retain previous pose masks in memory.
    live_mask_refs: list[weakref.ref[np.ndarray]] = []
    max_live_masks = 0
    real_stream = occlusion_plan._stream_pose_masks

    def tracking_stream(
        eligible: np.ndarray,
        canvas_size: tuple[int, int],
        validated_poses: list[occlusion_plan.PoseInput],
    ):
        nonlocal max_live_masks
        for frame in real_stream(eligible, canvas_size, validated_poses):
            gc.collect()
            live_mask_refs.append(weakref.ref(frame.mask))
            live_now = sum(1 for ref in live_mask_refs if ref() is not None)
            max_live_masks = max(max_live_masks, live_now)
            yield frame

    monkeypatch.setattr(occlusion_plan, "_stream_pose_masks", tracking_stream)
    out_dir = tmp_path / "streamed_out"
    occlusion_plan.generate_occlusion_plan(neutral_path, region_path, poses, out_dir)
    assert max_live_masks == 1


def test_publish_race_preserves_competing_empty_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    neutral_path = save_l_png(tmp_path / "n.png", np.full((2, 2), 255, dtype=np.uint8))
    region_path = save_l_png(tmp_path / "r.png", np.full((2, 2), 255, dtype=np.uint8))
    pose_path = save_l_png(tmp_path / "p.png", np.zeros((2, 2), dtype=np.uint8))
    poses = [occlusion_plan.PoseInput(pose_id="LEFT", path=pose_path)]
    out_dir = tmp_path / "raced_empty_dir"

    real_publish = occlusion_plan._publish_directory_noclobber

    def competing_empty_dir(
        stage_dir: Path, dst_dir: Path, *, display_out: Path
    ) -> None:
        dst_dir.mkdir()
        real_publish(stage_dir, dst_dir, display_out=display_out)

    monkeypatch.setattr(occlusion_plan, "_publish_directory_noclobber", competing_empty_dir)
    with pytest.raises(occlusion_plan.OcclusionPlanError, match="already exists"):
        occlusion_plan.generate_occlusion_plan(neutral_path, region_path, poses, out_dir)

    assert out_dir.is_dir()
    assert list(out_dir.iterdir()) == []
    assert_no_stage_leftovers(tmp_path)


def test_publish_race_preserves_competing_dangling_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    neutral_path = save_l_png(tmp_path / "n.png", np.full((2, 2), 255, dtype=np.uint8))
    region_path = save_l_png(tmp_path / "r.png", np.full((2, 2), 255, dtype=np.uint8))
    pose_path = save_l_png(tmp_path / "p.png", np.zeros((2, 2), dtype=np.uint8))
    poses = [occlusion_plan.PoseInput(pose_id="LEFT", path=pose_path)]
    out_dir = tmp_path / "raced_dangling_link"
    missing_target = tmp_path / "nonexistent_target"

    # Probe symlink support first (Windows without Developer Mode may disallow symlinks).
    probe = tmp_path / "symlink_probe"
    try:
        os.symlink(missing_target, probe)
    except OSError:
        if sys.platform == "win32":
            pytest.skip("Symlink creation requires elevated privileges on Windows")
        raise
    probe.unlink()

    real_publish = occlusion_plan._publish_directory_noclobber

    def competing_dangling_symlink(
        stage_dir: Path, dst_dir: Path, *, display_out: Path
    ) -> None:
        os.symlink(missing_target, dst_dir)
        real_publish(stage_dir, dst_dir, display_out=display_out)

    monkeypatch.setattr(
        occlusion_plan, "_publish_directory_noclobber", competing_dangling_symlink
    )
    with pytest.raises(occlusion_plan.OcclusionPlanError, match="already exists"):
        occlusion_plan.generate_occlusion_plan(neutral_path, region_path, poses, out_dir)

    assert out_dir.is_symlink()
    assert not out_dir.exists()
    assert out_dir.readlink().name == "nonexistent_target"
    assert_no_stage_leftovers(tmp_path)


def test_unsupported_platform_and_filesystem_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    neutral_path = save_l_png(tmp_path / "n.png", np.full((2, 2), 255, dtype=np.uint8))
    region_path = save_l_png(tmp_path / "r.png", np.full((2, 2), 255, dtype=np.uint8))
    pose_path = save_l_png(tmp_path / "p.png", np.zeros((2, 2), dtype=np.uint8))
    poses = [occlusion_plan.PoseInput(pose_id="LEFT", path=pose_path)]

    def forbid_unsafe_fallback(*args: object, **kwargs: object) -> None:
        raise AssertionError("Must fail closed without falling back to os.rename/os.replace")

    monkeypatch.setattr(occlusion_plan.os, "rename", forbid_unsafe_fallback)
    monkeypatch.setattr(occlusion_plan.os, "replace", forbid_unsafe_fallback)

    # Unsupported platform fails closed before creating output.
    monkeypatch.setattr(occlusion_plan.sys, "platform", "unsupported-os")
    out_platform = tmp_path / "out_unsupported_platform"
    with pytest.raises(occlusion_plan.OcclusionPlanError, match="not supported"):
        occlusion_plan.generate_occlusion_plan(
            neutral_path, region_path, poses, out_platform
        )
    assert not out_platform.exists()
    assert_no_stage_leftovers(tmp_path)

    # Linux renameat2 returning EINVAL / ENOSYS / EEXIST must fail closed with no fallback.
    monkeypatch.setattr(occlusion_plan.sys, "platform", "linux")
    for err_code, expected_msg in (
        (errno.EINVAL, "not supported"),
        (errno.ENOSYS, "not supported"),
        (errno.EEXIST, "already exists"),
    ):
        def make_fake_renameat2(code: int):
            def _fake(
                oldfd: int, oldp: bytes, newfd: int, newp: bytes, flags: int
            ) -> int:
                assert oldfd == occlusion_plan._AT_FDCWD
                assert newfd == occlusion_plan._AT_FDCWD
                assert flags == occlusion_plan._RENAME_NOREPLACE
                ctypes.set_errno(code)
                return -1

            return _fake

        monkeypatch.setattr(
            occlusion_plan, "_get_linux_renameat2", lambda c=err_code: make_fake_renameat2(c)
        )
        out_fs = tmp_path / f"out_fs_{err_code}"
        with pytest.raises(occlusion_plan.OcclusionPlanError, match=expected_msg):
            occlusion_plan.generate_occlusion_plan(
                neutral_path, region_path, poses, out_fs
            )
        assert not out_fs.exists()
        assert_no_stage_leftovers(tmp_path)


def test_shared_missing_parents_race_safe_and_not_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    neutral_path = save_l_png(tmp_path / "n.png", np.full((2, 2), 255, dtype=np.uint8))
    region_path = save_l_png(tmp_path / "r.png", np.full((2, 2), 255, dtype=np.uint8))
    pose_path = save_l_png(tmp_path / "p.png", np.zeros((2, 2), dtype=np.uint8))
    poses = [occlusion_plan.PoseInput(pose_id="LEFT", path=pose_path)]

    # 1. Competing publisher creates the shared missing parent mid-staging; publish still succeeds.
    shared_ok = tmp_path / "shared_ok"
    out_ok = shared_ok / "run_a"
    real_stream = occlusion_plan._stream_pose_masks

    def race_create_shared_parent(
        eligible: np.ndarray,
        canvas_size: tuple[int, int],
        validated_poses: list[occlusion_plan.PoseInput],
    ):
        shared_ok.mkdir(exist_ok=True)
        (shared_ok / "run_b").mkdir(exist_ok=True)
        yield from real_stream(eligible, canvas_size, validated_poses)

    monkeypatch.setattr(occlusion_plan, "_stream_pose_masks", race_create_shared_parent)
    occlusion_plan.generate_occlusion_plan(neutral_path, region_path, poses, out_ok)
    assert (out_ok / "report.json").is_file()
    assert (shared_ok / "run_b").is_dir()
    assert_no_stage_leftovers(tmp_path)

    # 2. Failed publish after creating a shared parent must NOT remove that parent directory.
    monkeypatch.setattr(occlusion_plan, "_stream_pose_masks", real_stream)
    shared_keep = tmp_path / "shared_keep"
    out_fail = shared_keep / "run_fail"

    def fail_at_publish(
        stage_dir: Path, dst_dir: Path, *, display_out: Path
    ) -> None:
        raise occlusion_plan.OcclusionPlanError("simulated publish failure")

    monkeypatch.setattr(occlusion_plan, "_publish_directory_noclobber", fail_at_publish)
    with pytest.raises(occlusion_plan.OcclusionPlanError, match="simulated publish failure"):
        occlusion_plan.generate_occlusion_plan(neutral_path, region_path, poses, out_fail)

    assert shared_keep.is_dir()
    assert not out_fail.exists()
    assert_no_stage_leftovers(tmp_path)
