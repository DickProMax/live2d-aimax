"""Synthetic CLI tests for motion_acceptance."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(REPO_ROOT) if not existing else f"{REPO_ROOT}{os.pathsep}{existing}"
    )
    return subprocess.run(
        [sys.executable, "-m", "motion_acceptance", *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def _write_mask(
    path: Path,
    size: tuple[int, int],
    active_pixels: list[tuple[int, int]],
    mode: str = "L",
) -> None:
    img = Image.new(mode, size, 0)
    on_value = 1 if mode == "1" else 255
    for x, y in active_pixels:
        img.putpixel((x, y), on_value)
    img.save(path, format="PNG")


def _write_rgba(
    path: Path,
    size: tuple[int, int],
    pixels: dict[tuple[int, int], tuple[int, int, int, int]],
) -> None:
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    for coord, rgba in pixels.items():
        img.putpixel(coord, rgba)
    img.save(path, format="PNG")


def _write_manifest(directory: Path, payload: dict[str, Any], name: str = "sweep.json") -> Path:
    manifest_path = directory / name
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    return manifest_path


class MotionAcceptanceCLITests(unittest.TestCase):
    def _base_valid_setup(self, root: Path) -> tuple[Path, dict[str, Any]]:
        size = (6, 6)
        _write_mask(root / "mask.png", size, [(1, 1), (2, 2)], mode="L")
        _write_rgba(
            root / "art.png",
            size,
            {(1, 1): (255, 0, 0, 255), (2, 2): (0, 255, 0, 200)},
        )
        payload: dict[str, Any] = {
            "rest": [[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]],
            "triangles": [[0, 1, 2]],
            "min_area_ratio": 0.25,
            "min_alpha": 200,
            "max_hole_pixels": 0,
            "frames": [
                {
                    "id": "f0",
                    "vertices": [[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]],
                    "required_mask": "mask.png",
                    "support_rgba": "art.png",
                }
            ],
        }
        return _write_manifest(root, payload), payload

    def test_positive_winding_l_and_1_masks_with_outside_transparency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            size = (6, 6)
            _write_mask(root / "m_l.png", size, [(1, 1), (2, 2)], mode="L")
            _write_rgba(
                root / "a_l.png",
                size,
                {(1, 1): (10, 20, 30, 180), (2, 2): (10, 20, 30, 255)},
            )
            _write_mask(root / "m_1.png", size, [(4, 3)], mode="1")
            _write_rgba(root / "a_1.png", size, {(4, 3): (50, 60, 70, 255)})
            manifest = _write_manifest(
                root,
                {
                    "rest": [[0, 0], [4, 0], [0, 4]],
                    "triangles": [[0, 1, 2]],
                    "min_area_ratio": 0.5,
                    "min_alpha": 180,
                    "max_hole_pixels": 0,
                    "frames": [
                        {
                            "id": "l_frame",
                            "vertices": [[0, 0], [4, 0], [0, 4]],
                            "required_mask": "m_l.png",
                            "support_rgba": "a_l.png",
                        },
                        {
                            "id": "bit_frame",
                            "vertices": [[0, 0], [4, 0], [0, 2]],
                            "required_mask": "m_1.png",
                            "support_rgba": "a_1.png",
                        },
                    ],
                },
            )
            proc = _run_cli(str(manifest))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertTrue(report["passed"])
            self.assertEqual(report["image_size"], [6, 6])
            self.assertEqual(report["failed_frame_count"], 0)
            self.assertAlmostEqual(report["worst_area_ratio"], 0.5)
            self.assertEqual(report["frames"][0]["hole_pixels"], 0)
            self.assertIsNone(report["frames"][0]["hole_bbox"])
            self.assertEqual(report["frames"][1]["required_pixels"], 1)
            self.assertEqual(report["frames"][1]["hole_pixels"], 0)

    def test_negative_and_mixed_rest_winding_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            size = (4, 4)
            _write_mask(root / "mask.png", size, [(0, 0)], mode="L")
            _write_rgba(root / "art.png", size, {(0, 0): (255, 255, 255, 255)})
            manifest = _write_manifest(
                root,
                {
                    "rest": [
                        [0, 0],
                        [0, 4],
                        [4, 0],
                        [10, 0],
                        [14, 0],
                        [10, 4],
                    ],
                    "triangles": [[0, 1, 2], [3, 4, 5]],
                    "min_area_ratio": 0.5,
                    "min_alpha": 1,
                    "max_hole_pixels": 0,
                    "frames": [
                        {
                            "id": "scaled",
                            "vertices": [
                                [0, 0],
                                [0, 3.2],
                                [3.2, 0],
                                [10, 0],
                                [14, 0],
                                [10, 4],
                            ],
                            "required_mask": "mask.png",
                            "support_rgba": "art.png",
                        }
                    ],
                },
            )
            proc = _run_cli(str(manifest))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertTrue(report["passed"])
            self.assertEqual(report["frames"][0]["reversed_triangles"], 0)
            self.assertEqual(report["frames"][0]["low_area_triangles"], 0)
            self.assertAlmostEqual(report["worst_area_ratio"], 0.64)

    def test_flipped_triangles_for_both_windings_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            size = (4, 4)
            _write_mask(root / "mask.png", size, [(1, 1)], mode="L")
            _write_rgba(root / "art.png", size, {(1, 1): (1, 2, 3, 255)})
            manifest = _write_manifest(
                root,
                {
                    "rest": [
                        [0, 0],
                        [4, 0],
                        [0, 4],
                        [10, 0],
                        [10, 4],
                        [14, 0],
                    ],
                    "triangles": [[0, 1, 2], [3, 4, 5]],
                    "min_area_ratio": 0.2,
                    "min_alpha": 10,
                    "max_hole_pixels": 0,
                    "frames": [
                        {
                            "id": "flipped",
                            "vertices": [
                                [0, 0],
                                [4, 0],
                                [0, -2],
                                [10, 0],
                                [10, 4],
                                [9, 0],
                            ],
                            "required_mask": "mask.png",
                            "support_rgba": "art.png",
                        }
                    ],
                },
            )
            proc = _run_cli(str(manifest))
            self.assertEqual(proc.returncode, 1, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertFalse(report["passed"])
            frame = report["frames"][0]
            self.assertEqual(frame["reversed_triangles"], 2)
            self.assertEqual(frame["low_area_triangles"], 0)
            self.assertEqual(frame["sample_reversed_triangles"], [0, 1])
            self.assertEqual(frame["sample_low_area_triangles"], [])
            self.assertAlmostEqual(frame["worst_area_ratio"], -0.5)

    def test_crushed_and_collapsed_triangles_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            size = (4, 4)
            _write_mask(root / "mask.png", size, [(1, 1)], mode="L")
            _write_rgba(root / "art.png", size, {(1, 1): (1, 2, 3, 255)})
            manifest = _write_manifest(
                root,
                {
                    "rest": [
                        [0, 0],
                        [4, 0],
                        [0, 4],
                        [10, 0],
                        [10, 4],
                        [14, 0],
                        [20, 0],
                        [24, 0],
                        [20, 4],
                    ],
                    "triangles": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
                    "min_area_ratio": 0.25,
                    "min_alpha": 10,
                    "max_hole_pixels": 0,
                    "frames": [
                        {
                            "id": "crushed",
                            "vertices": [
                                [0, 0],
                                [4, 0],
                                [0, 4],
                                [10, 0],
                                [10, 4],
                                [10, 2],
                                [20, 0],
                                [24, 0],
                                [20, 0.4],
                            ],
                            "required_mask": "mask.png",
                            "support_rgba": "art.png",
                        }
                    ],
                },
            )
            proc = _run_cli(str(manifest))
            self.assertEqual(proc.returncode, 1, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertFalse(report["passed"])
            frame = report["frames"][0]
            self.assertEqual(frame["reversed_triangles"], 0)
            self.assertEqual(frame["low_area_triangles"], 2)
            self.assertEqual(frame["sample_low_area_triangles"], [1, 2])
            self.assertEqual(frame["worst_area_ratio"], 0.0)
            self.assertGreater(math.copysign(1.0, frame["worst_area_ratio"]), 0.0)

    def test_missing_opaque_pixels_bbox_and_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            size = (8, 8)
            _write_mask(root / "mask.png", size, [(2, 3), (3, 3), (5, 4), (5, 5)], mode="L")
            _write_rgba(
                root / "art.png",
                size,
                {
                    (2, 3): (255, 255, 255, 199),
                    (3, 3): (255, 255, 255, 200),
                    (5, 4): (255, 255, 255, 0),
                    (5, 5): (255, 255, 255, 255),
                },
            )
            payload = {
                "rest": [[0, 0], [4, 0], [0, 4]],
                "triangles": [[0, 1, 2]],
                "min_area_ratio": 0.5,
                "min_alpha": 200,
                "max_hole_pixels": 1,
                "frames": [
                    {
                        "id": "holes",
                        "vertices": [[0, 0], [4, 0], [0, 4]],
                        "required_mask": "mask.png",
                        "support_rgba": "art.png",
                    }
                ],
            }
            fail_manifest = _write_manifest(root, payload, "fail.json")
            proc_fail = _run_cli(str(fail_manifest))
            self.assertEqual(proc_fail.returncode, 1, proc_fail.stderr)
            fail_report = json.loads(proc_fail.stdout)
            self.assertFalse(fail_report["passed"])
            self.assertEqual(fail_report["frames"][0]["required_pixels"], 4)
            self.assertEqual(fail_report["frames"][0]["hole_pixels"], 2)
            self.assertEqual(fail_report["frames"][0]["hole_bbox"], [2, 3, 6, 5])

            payload["max_hole_pixels"] = 2
            pass_manifest = _write_manifest(root, payload, "pass.json")
            proc_pass = _run_cli(str(pass_manifest))
            self.assertEqual(proc_pass.returncode, 0, proc_pass.stderr)
            pass_report = json.loads(proc_pass.stdout)
            self.assertTrue(pass_report["passed"])
            self.assertEqual(pass_report["frames"][0]["hole_pixels"], 2)
            self.assertEqual(pass_report["frames"][0]["hole_bbox"], [2, 3, 6, 5])

    def test_sample_affected_triangle_indices_capped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mask(root / "mask.png", (4, 4), [(0, 0)], mode="L")
            _write_rgba(root / "art.png", (4, 4), {(0, 0): (255, 255, 255, 255)})
            rest: list[list[float]] = []
            flipped: list[list[float]] = []
            triangles: list[list[int]] = []
            for idx in range(12):
                base = idx * 3
                ox = float(idx * 5)
                rest.extend([[ox, 0.0], [ox + 2.0, 0.0], [ox, 2.0]])
                flipped.extend([[ox, 0.0], [ox + 2.0, 0.0], [ox, -2.0]])
                triangles.append([base, base + 1, base + 2])
            manifest = _write_manifest(
                root,
                {
                    "rest": rest,
                    "triangles": triangles,
                    "min_area_ratio": 0.5,
                    "min_alpha": 1,
                    "max_hole_pixels": 0,
                    "frames": [
                        {
                            "id": "many_flips",
                            "vertices": flipped,
                            "required_mask": "mask.png",
                            "support_rgba": "art.png",
                        }
                    ],
                },
            )
            proc = _run_cli(str(manifest))
            self.assertEqual(proc.returncode, 1, proc.stderr)
            frame = json.loads(proc.stdout)["frames"][0]
            self.assertEqual(frame["reversed_triangles"], 12)
            self.assertEqual(frame["sample_reversed_triangles"], list(range(10)))

    def test_malformed_shapes_and_schema_exit_2(self) -> None:
        self.assertEqual(_run_cli().returncode, 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, base = self._base_valid_setup(root)

            bad_json = root / "nan.json"
            bad_json.write_text(
                json.dumps(base).replace("4.0", "NaN", 1), encoding="utf-8"
            )
            self.assertEqual(_run_cli(str(bad_json)).returncode, 2)

            inf_json = root / "inf.json"
            inf_json.write_text(
                json.dumps(base).replace("4.0", "Infinity", 1), encoding="utf-8"
            )
            self.assertEqual(_run_cli(str(inf_json)).returncode, 2)

            cases: list[dict[str, Any]] = []

            def clone() -> dict[str, Any]:
                return json.loads(json.dumps(base))

            # Missing required key
            c = clone()
            del c["min_alpha"]
            cases.append(c)

            # Boolean numbers in thresholds, vertices, and triangles
            for key, val in [
                ("min_area_ratio", True),
                ("min_alpha", True),
                ("max_hole_pixels", False),
            ]:
                c = clone()
                c[key] = val
                cases.append(c)

            c = clone()
            c["rest"][0][0] = True
            cases.append(c)

            c = clone()
            c["triangles"][0][0] = False
            cases.append(c)

            # Out-of-range thresholds
            for key, val in [
                ("min_area_ratio", 0.0),
                ("min_area_ratio", -0.1),
                ("min_area_ratio", 1.5),
                ("min_alpha", 0),
                ("min_alpha", 256),
                ("min_alpha", 128.0),
                ("max_hole_pixels", -1),
            ]:
                c = clone()
                c[key] = val
                cases.append(c)

            # Invalid topology and degenerate rest triangle
            for bad_tris in [[], [[0, 1]], [[0, 0, 1]], [[0, 1, 9]]]:
                c = clone()
                c["triangles"] = bad_tris
                cases.append(c)

            c = clone()
            c["rest"] = [[0, 0], [2, 2], [4, 4]]
            cases.append(c)

            # Bad frames: empty, duplicate id, vertex count mismatch, wrong coord arity
            c = clone()
            c["frames"] = []
            cases.append(c)

            c = clone()
            c["frames"].append(json.loads(json.dumps(c["frames"][0])))
            cases.append(c)

            c = clone()
            c["frames"][0]["vertices"] = [[0, 0], [4, 0]]
            cases.append(c)

            c = clone()
            c["frames"][0]["vertices"][0] = [0, 0, 0]
            cases.append(c)

            for idx, payload in enumerate(cases):
                manifest = _write_manifest(root, payload, f"bad_{idx}.json")
                proc = _run_cli(str(manifest))
                self.assertEqual(
                    proc.returncode,
                    2,
                    f"case {idx} should exit 2, got {proc.returncode}: {proc.stdout} {proc.stderr}",
                )
                self.assertEqual(proc.stdout, "")
                self.assertIn("error", json.loads(proc.stderr))

    def test_path_confinement_and_bad_paths_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outer = Path(tmp)
            inner = outer / "manifest_dir"
            inner.mkdir()
            _, base = self._base_valid_setup(inner)

            outside_mask = outer / "outside_mask.png"
            _write_mask(outside_mask, (6, 6), [(1, 1)], mode="L")

            bad_paths = [
                "../outside_mask.png",
                str(outside_mask.resolve()),
                str((inner / "mask.png").resolve()),
                "missing.png",
                ".",
                "",
            ]
            for idx, bad_path in enumerate(bad_paths):
                payload = json.loads(json.dumps(base))
                payload["frames"][0]["required_mask"] = bad_path
                manifest = _write_manifest(inner, payload, f"path_{idx}.json")
                proc = _run_cli(str(manifest))
                self.assertEqual(proc.returncode, 2, f"path {bad_path!r} should exit 2")

            symlink_mask = inner / "escape_link.png"
            try:
                symlink_mask.symlink_to(outside_mask)
            except OSError:
                symlink_mask = None
            if symlink_mask is not None:
                payload = json.loads(json.dumps(base))
                payload["frames"][0]["required_mask"] = "escape_link.png"
                manifest = _write_manifest(inner, payload, "symlink.json")
                self.assertEqual(_run_cli(str(manifest)).returncode, 2)

    def test_malformed_pngs_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, base = self._base_valid_setup(root)

            # Nonbinary L mask (contains gray pixel 128)
            gray_mask = Image.new("L", (6, 6), 0)
            gray_mask.putpixel((1, 1), 128)
            gray_mask.putpixel((2, 2), 255)
            gray_mask.save(root / "gray_mask.png", format="PNG")

            # Empty L and empty 1-bit masks
            Image.new("L", (6, 6), 0).save(root / "empty_l.png", format="PNG")
            Image.new("1", (6, 6), 0).save(root / "empty_1.png", format="PNG")

            # Wrong modes
            Image.new("RGBA", (6, 6), (255, 255, 255, 255)).save(
                root / "rgba_mask.png", format="PNG"
            )
            Image.new("RGB", (6, 6), (255, 255, 255)).save(
                root / "rgb_art.png", format="PNG"
            )

            # Wrong size
            _write_mask(root / "big_mask.png", (8, 8), [(1, 1)], mode="L")
            _write_rgba(root / "big_art.png", (8, 8), {(1, 1): (255, 255, 255, 255)})

            # Corrupt file and JPEG disguised as PNG
            (root / "corrupt.png").write_bytes(b"not a png")
            Image.new("RGB", (6, 6), (255, 255, 255)).save(
                root / "jpeg_as.png", format="JPEG"
            )

            frame_overrides: list[tuple[str, str]] = [
                ("gray_mask.png", "art.png"),
                ("empty_l.png", "art.png"),
                ("empty_1.png", "art.png"),
                ("rgba_mask.png", "art.png"),
                ("mask.png", "rgb_art.png"),
                ("big_mask.png", "art.png"),
                ("corrupt.png", "art.png"),
                ("mask.png", "corrupt.png"),
                ("jpeg_as.png", "art.png"),
            ]
            for idx, (mask_name, art_name) in enumerate(frame_overrides):
                payload = json.loads(json.dumps(base))
                payload["frames"][0]["required_mask"] = mask_name
                payload["frames"][0]["support_rgba"] = art_name
                manifest = _write_manifest(root, payload, f"png_{idx}.json")
                proc = _run_cli(str(manifest))
                self.assertEqual(
                    proc.returncode,
                    2,
                    f"override {(mask_name, art_name)} should exit 2",
                )

            # Cross-frame size mismatch
            cross = json.loads(json.dumps(base))
            cross["frames"].append(
                {
                    "id": "f1_big",
                    "vertices": [[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]],
                    "required_mask": "big_mask.png",
                    "support_rgba": "big_art.png",
                }
            )
            cross_manifest = _write_manifest(root, cross, "cross_size.json")
            self.assertEqual(_run_cli(str(cross_manifest)).returncode, 2)


if __name__ == "__main__":
    unittest.main()
