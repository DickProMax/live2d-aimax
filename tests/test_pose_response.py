from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pose_response


def _save_rgba(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="RGBA").save(path, format="PNG")


def _write_manifest(tmp_path: Path, payload: Any, name: str = "manifest.json") -> Path:
    manifest_path = tmp_path / name
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    return manifest_path


def _run_cli(manifest_path: Path, capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = pose_response.main([str(manifest_path)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _write_16bit_rgba_png(path: Path) -> None:
    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    sig = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
    ihdr = struct.pack(">IIBBBBB", 2, 2, 16, 6, 0, 0, 0)
    scanline = bytes(1 + 2 * 4 * 2)
    idat = zlib.compress(scanline * 2)
    path.write_bytes(sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def test_hidden_rgb_ignored_when_fully_transparent(tmp_path: Path) -> None:
    a = np.zeros((4, 4, 4), dtype=np.uint8)
    b = np.zeros((4, 4, 4), dtype=np.uint8)
    a[:, :, :3] = [255, 10, 20]
    b[:, :, :3] = [0, 250, 128]
    _save_rgba(tmp_path / "a.png", a)
    _save_rgba(tmp_path / "b.png", b)

    result = pose_response.evaluate_manifest(
        {
            "checks": [
                {
                    "id": "hidden_rgb",
                    "a": "a.png",
                    "b": "b.png",
                    "box": [0, 0, 4, 4],
                    "threshold": 0,
                    "min_changed": 0,
                    "max_changed": 0,
                }
            ]
        },
        tmp_path,
    )
    assert result == {
        "pass": True,
        "checks": [{"id": "hidden_rgb", "count": 0, "bbox": None, "pass": True}],
    }


def test_threshold_equality_and_exact_cross_multiplication() -> None:
    a = np.zeros((3, 3, 4), dtype=np.uint8)
    b = np.zeros((3, 3, 4), dtype=np.uint8)

    # Opaque pixel: diff == 3 (equal to threshold -> unchanged)
    a[0, 0] = [100, 100, 100, 255]
    b[0, 0] = [103, 100, 100, 255]
    # Opaque pixel: diff == 4 (strictly exceeds threshold 3 -> changed)
    a[0, 1] = [100, 100, 100, 255]
    b[0, 1] = [104, 100, 100, 255]
    # Semi-transparent exact equality: 15 * 51 == 765 == 3 * 255 (unchanged)
    a[1, 0] = [0, 0, 0, 51]
    b[1, 0] = [15, 0, 0, 51]
    # Semi-transparent strict exceed: 6 * 128 == 768 > 3 * 255 == 765 (changed)
    a[1, 1] = [0, 0, 0, 128]
    b[1, 1] = [6, 0, 0, 128]
    # Semi-transparent below threshold: 5 * 128 == 640 <= 765 (unchanged)
    a[1, 2] = [0, 0, 0, 128]
    b[1, 2] = [5, 0, 0, 128]

    count, bbox = pose_response.compare_roi(a, b, (0, 0, 3, 3), threshold=3)
    assert count == 2
    assert bbox == [1, 0, 2, 2]

    # Threshold 255 can never be strictly exceeded
    c255, b255 = pose_response.compare_roi(
        np.zeros((2, 2, 4), dtype=np.uint8),
        np.full((2, 2, 4), 255, dtype=np.uint8),
        (0, 0, 2, 2),
        threshold=255,
    )
    assert c255 == 0
    assert b255 is None


def test_alpha_only_change() -> None:
    a = np.zeros((4, 4, 4), dtype=np.uint8)
    b = np.zeros((4, 4, 4), dtype=np.uint8)
    a[2, 1, 3] = 20
    b[2, 1, 3] = 24  # RGB is (0, 0, 0) in both, alpha diff == 4

    c_eq, b_eq = pose_response.compare_roi(a, b, (0, 0, 4, 4), threshold=4)
    assert c_eq == 0
    assert b_eq is None

    c_gt, b_gt = pose_response.compare_roi(a, b, (0, 0, 4, 4), threshold=3)
    assert c_gt == 1
    assert b_gt == [1, 2, 2, 3]


def test_one_changed_pixel_ignores_outside_roi() -> None:
    a = np.full((8, 8, 4), [10, 20, 30, 255], dtype=np.uint8)
    b = a.copy()
    b[0, 0] = [255, 255, 255, 255]  # outside ROI
    b[4, 5] = [10, 20, 40, 255]     # inside ROI [2, 2, 7, 7]

    count, bbox = pose_response.compare_roi(a, b, (2, 2, 7, 7), threshold=5)
    assert count == 1
    assert bbox == [5, 4, 6, 5]


def test_bbox_offset_in_full_image_coordinates(tmp_path: Path) -> None:
    a = np.full((12, 12, 4), [0, 0, 0, 255], dtype=np.uint8)
    b = a.copy()
    b[5, 4] = [20, 0, 0, 255]  # (x=4, y=5)
    b[8, 7] = [0, 20, 0, 255]  # (x=7, y=8)
    _save_rgba(tmp_path / "a.png", a)
    _save_rgba(tmp_path / "b.png", b)

    result = pose_response.evaluate_manifest(
        {
            "checks": [
                {
                    "id": "offset_box",
                    "a": "a.png",
                    "b": "b.png",
                    "box": [3, 4, 10, 11],
                    "threshold": 2,
                    "min_changed": 2,
                    "max_changed": 2,
                }
            ]
        },
        tmp_path,
    )
    assert result["pass"] is True
    assert result["checks"][0] == {
        "id": "offset_box",
        "count": 2,
        "bbox": [4, 5, 8, 9],
        "pass": True,
    }


def test_no_response_fails_with_exit_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    img = np.full((6, 6, 4), [50, 60, 70, 255], dtype=np.uint8)
    _save_rgba(tmp_path / "a.png", img)
    _save_rgba(tmp_path / "b.png", img)
    manifest = _write_manifest(
        tmp_path,
        {
            "checks": [
                {
                    "id": "blink",
                    "a": "a.png",
                    "b": "b.png",
                    "box": [1, 1, 5, 5],
                    "threshold": 1,
                    "min_changed": 1,
                    "max_changed": 16,
                }
            ]
        },
    )

    code, out, err = _run_cli(manifest, capsys)
    assert code == 1
    assert err == ""
    assert json.loads(out) == {
        "pass": False,
        "checks": [{"id": "blink", "count": 0, "bbox": None, "pass": False}],
    }


def test_cli_module_pass_and_stillness_leak(tmp_path: Path) -> None:
    a = np.full((10, 10, 4), [20, 20, 20, 255], dtype=np.uint8)
    b = a.copy()
    b[2, 3] = [100, 20, 20, 255]  # eye region
    _save_rgba(tmp_path / "a.png", a)
    _save_rgba(tmp_path / "b.png", b)

    manifest = _write_manifest(
        tmp_path,
        {
            "checks": [
                {
                    "id": "eye_moves",
                    "a": "a.png",
                    "b": "b.png",
                    "box": [1, 1, 5, 5],
                    "threshold": 3,
                    "min_changed": 1,
                    "max_changed": 4,
                },
                {
                    "id": "mouth_still",
                    "a": "a.png",
                    "b": "b.png",
                    "box": [1, 6, 9, 9],
                    "threshold": 3,
                    "min_changed": 0,
                    "max_changed": 0,
                },
            ]
        },
    )

    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + existing_pp if existing_pp else "")
    proc = subprocess.run(
        [sys.executable, "-m", "pose_response", str(manifest)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stderr == ""
    assert json.loads(proc.stdout) == {
        "pass": True,
        "checks": [
            {"id": "eye_moves", "count": 1, "bbox": [3, 2, 4, 3], "pass": True},
            {"id": "mouth_still", "count": 0, "bbox": None, "pass": True},
        ],
    }


@pytest.mark.parametrize(
    "bad_manifest",
    [
        {},
        {"checks": []},
        {"checks": [{"id": "x", "a": "a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": 0}]},
        {"checks": [{"id": "", "a": "a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": 0, "max_changed": 4}]},
        {"checks": [{"id": "   ", "a": "a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": 0, "max_changed": 4}]},
        {
            "checks": [
                {"id": "dup", "a": "a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": 0, "max_changed": 4},
                {"id": "dup", "a": "a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": 0, "max_changed": 4},
            ]
        },
        {"checks": [{"id": "bool_box", "a": "a.png", "b": "b.png", "box": [False, 0, 2, 2], "threshold": 0, "min_changed": 0, "max_changed": 4}]},
        {"checks": [{"id": "bool_thr", "a": "a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": True, "min_changed": 0, "max_changed": 4}]},
        {"checks": [{"id": "bool_min", "a": "a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": False, "max_changed": 4}]},
        {"checks": [{"id": "bool_max", "a": "a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": 0, "max_changed": True}]},
        {"checks": [{"id": "float_thr", "a": "a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 1.0, "min_changed": 0, "max_changed": 4}]},
        {"checks": [{"id": "thr_neg", "a": "a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": -1, "min_changed": 0, "max_changed": 4}]},
        {"checks": [{"id": "thr_hi", "a": "a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 256, "min_changed": 0, "max_changed": 4}]},
        {"checks": [{"id": "empty_box", "a": "a.png", "b": "b.png", "box": [2, 0, 2, 2], "threshold": 0, "min_changed": 0, "max_changed": 0}]},
        {"checks": [{"id": "neg_box", "a": "a.png", "b": "b.png", "box": [-1, 0, 2, 2], "threshold": 0, "min_changed": 0, "max_changed": 4}]},
        {"checks": [{"id": "oob_box", "a": "a.png", "b": "b.png", "box": [0, 0, 5, 4], "threshold": 0, "min_changed": 0, "max_changed": 4}]},
        {"checks": [{"id": "min_gt_max", "a": "a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": 3, "max_changed": 2}]},
        {"checks": [{"id": "max_gt_area", "a": "a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": 0, "max_changed": 5}]},
        {"checks": [{"id": "min_neg", "a": "a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": -1, "max_changed": 2}]},
        {"checks": [{"id": "abs_posix", "a": "/a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": 0, "max_changed": 4}]},
        {"checks": [{"id": "abs_win", "a": "C:\\a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": 0, "max_changed": 4}]},
        {"checks": [{"id": "drive_rel", "a": "C:a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": 0, "max_changed": 4}]},
        {"checks": [{"id": "unc", "a": "\\\\server\\share\\a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": 0, "max_changed": 4}]},
        {"checks": [{"id": "escape_posix", "a": "../a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": 0, "max_changed": 4}]},
        {"checks": [{"id": "escape_win", "a": "..\\a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": 0, "max_changed": 4}]},
        {"checks": [{"id": "escape_nested_win", "a": "sub\\..\\..\\a.png", "b": "b.png", "box": [0, 0, 2, 2], "threshold": 0, "min_changed": 0, "max_changed": 4}]},
    ],
)
def test_invalid_manifest_inputs_exit_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_manifest: dict[str, Any],
) -> None:
    img = np.zeros((4, 4, 4), dtype=np.uint8)
    _save_rgba(tmp_path / "a.png", img)
    _save_rgba(tmp_path / "b.png", img)
    manifest = _write_manifest(tmp_path, bad_manifest)

    code, out, err = _run_cli(manifest, capsys)
    assert code == 2
    assert out == ""
    err_obj = json.loads(err)
    assert isinstance(err_obj.get("error"), str) and err_obj["error"]


def test_invalid_images_and_no_partial_results(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    valid = np.zeros((4, 4, 4), dtype=np.uint8)
    _save_rgba(tmp_path / "ok_a.png", valid)
    _save_rgba(tmp_path / "ok_b.png", valid)

    # 1. Mismatched dimensions
    _save_rgba(tmp_path / "big.png", np.zeros((5, 4, 4), dtype=np.uint8))
    # 2. RGB PNG (not RGBA)
    Image.new("RGB", (4, 4), (10, 20, 30)).save(tmp_path / "rgb.png", format="PNG")
    # 3. Palette PNG
    Image.new("P", (4, 4)).save(tmp_path / "palette.png", format="PNG")
    # 4. Non-PNG format
    Image.new("RGB", (4, 4)).save(tmp_path / "not_png.bmp", format="BMP")
    # 5. Animated PNG (APNG)
    f1 = Image.new("RGBA", (4, 4), (0, 0, 0, 255))
    f2 = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
    f1.save(tmp_path / "anim.png", format="PNG", save_all=True, append_images=[f2])
    # 6. 16-bit RGBA PNG
    _write_16bit_rgba_png(tmp_path / "rgba16.png")

    for bad_name in ("big.png", "rgb.png", "palette.png", "not_png.bmp", "anim.png", "rgba16.png"):
        manifest = _write_manifest(
            tmp_path,
            {
                "checks": [
                    {
                        "id": "valid_first",
                        "a": "ok_a.png",
                        "b": "ok_b.png",
                        "box": [0, 0, 2, 2],
                        "threshold": 0,
                        "min_changed": 0,
                        "max_changed": 0,
                    },
                    {
                        "id": "invalid_second",
                        "a": "ok_a.png",
                        "b": bad_name,
                        "box": [0, 0, 2, 2],
                        "threshold": 0,
                        "min_changed": 0,
                        "max_changed": 0,
                    },
                ]
            },
        )
        code, out, err = _run_cli(manifest, capsys)
        assert code == 2, f"Expected exit 2 for {bad_name}"
        assert out == "", f"Must not emit partial stdout for {bad_name}"
        assert "error" in json.loads(err)


def test_symlink_rejected(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "outside.png"
    img = np.zeros((4, 4, 4), dtype=np.uint8)
    _save_rgba(outside, img)
    _save_rgba(work / "a.png", img)

    link = work / "link.png"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation not permitted in this environment")

    with pytest.raises(pose_response.ValidationError):
        pose_response.evaluate_manifest(
            {
                "checks": [
                    {
                        "id": "symlink_escape",
                        "a": "a.png",
                        "b": "link.png",
                        "box": [0, 0, 2, 2],
                        "threshold": 0,
                        "min_changed": 0,
                        "max_changed": 4,
                    }
                ]
            },
            work,
        )


def test_cli_missing_arg_outputs_json_error(capsys: pytest.CaptureFixture[str]) -> None:
    code = pose_response.main([])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert "error" in json.loads(captured.err)


def test_bad_idat_crc_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    img = np.full((4, 4, 4), [10, 20, 30, 255], dtype=np.uint8)
    _save_rgba(tmp_path / "ok.png", img)
    bad_path = tmp_path / "bad_crc.png"
    _save_rgba(bad_path, img)

    data = bytearray(bad_path.read_bytes())
    pos = 8
    patched = False
    while pos + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[pos : pos + 8])
        if ctype == b"IDAT":
            data[pos + 8 + length] ^= 0xFF
            patched = True
            break
        pos += 8 + length + 4
    assert patched
    bad_path.write_bytes(bytes(data))

    with pytest.raises(pose_response.ValidationError):
        pose_response.load_rgba_png(bad_path)

    manifest = _write_manifest(
        tmp_path,
        {
            "checks": [
                {
                    "id": "bad_crc",
                    "a": "ok.png",
                    "b": "bad_crc.png",
                    "box": [0, 0, 4, 4],
                    "threshold": 0,
                    "min_changed": 0,
                    "max_changed": 0,
                }
            ]
        },
    )
    code, out, err = _run_cli(manifest, capsys)
    assert code == 2
    assert out == ""
    assert "error" in json.loads(err)


def test_bounded_per_manifest_image_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for idx in range(3):
        arr = np.full((4, 4, 4), [idx * 10, 0, 0, 255], dtype=np.uint8)
        _save_rgba(tmp_path / f"f{idx}.png", arr)

    orig_load = pose_response.load_rgba_png
    loaded: list[str] = []

    def spy_load(path: Path) -> np.ndarray:
        loaded.append(path.name)
        return orig_load(path)

    monkeypatch.setattr(pose_response, "load_rgba_png", spy_load)

    def make_check(cid: str, a: str, b: str) -> dict[str, Any]:
        return {
            "id": cid,
            "a": a,
            "b": b,
            "box": [0, 0, 2, 2],
            "threshold": 0,
            "min_changed": 0,
            "max_changed": 4,
        }

    pose_response.evaluate_manifest(
        {
            "checks": [
                make_check("c1", "f0.png", "f1.png"),
                make_check("c2", "f0.png", "f1.png"),
                make_check("c3", "f0.png", "f2.png"),
                make_check("c4", "f0.png", "f1.png"),
            ]
        },
        tmp_path,
    )
    assert loaded == ["f0.png", "f1.png", "f2.png", "f1.png"]

    pose_response.evaluate_manifest({"checks": [make_check("c5", "f0.png", "f1.png")]}, tmp_path)
    assert loaded == ["f0.png", "f1.png", "f2.png", "f1.png", "f0.png", "f1.png"]
