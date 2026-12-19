from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from layer_acceptance import (
    AlphaOverCompositor,
    composite_alpha_over,
    compute_sha256,
    evaluate_bundle,
    is_valid_a100_gpu,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _save_rgba(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="RGBA").save(path, format="PNG")


def _save_mask_l(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path, format="PNG")


def _run_cli(
    plan_path: Path | str,
    source_path: Path | str,
    mask_path: Path | str,
    bundle_dir: Path | str,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    )
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "layer_acceptance",
            "--plan",
            str(plan_path),
            "--source",
            str(source_path),
            "--mask",
            str(mask_path),
            "--bundle",
            str(bundle_dir),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def _make_golden_bundle(
    tmp_path: Path,
    *,
    width: int = 8,
    height: int = 8,
    max_error: int = 0,
    job_id: str = "job-golden-001",
    session_id: str = "sess-001",
    observed_gpu: str = "NVIDIA A100-SXM4-80GB",
    mask_arr: np.ndarray | None = None,
    blue_arr: np.ndarray | None = None,
    half_red_arr: np.ndarray | None = None,
    ref_arr: np.ndarray | None = None,
) -> dict[str, Path]:
    """Create a valid synthetic half-red (255,0,0,128) over opaque blue (0,0,255,255) fixture."""
    if blue_arr is None:
        blue_arr = np.zeros((height, width, 4), dtype=np.uint8)
        blue_arr[..., :] = (0, 0, 255, 255)
    if half_red_arr is None:
        half_red_arr = np.zeros((height, width, 4), dtype=np.uint8)
        half_red_arr[..., :] = (255, 0, 0, 128)
    if ref_arr is None:
        # Exact Porter-Duff source-over of (255,0,0,128) over (0,0,255,255) is (128,0,127,255).
        ref_arr = np.zeros((height, width, 4), dtype=np.uint8)
        ref_arr[..., :] = (128, 0, 127, 255)
    if mask_arr is None:
        mask_arr = np.zeros((height, width), dtype=np.uint8)
        mask_arr[1 : height - 1, 1 : width - 1] = 255

    plan_path = tmp_path / "plan.json"
    source_path = tmp_path / "ref.png"
    mask_path = tmp_path / "mask.png"
    bundle_dir = tmp_path / "bundle"
    blue_path = bundle_dir / "layers" / "01_blue.png"
    red_path = bundle_dir / "layers" / "02_half_red.png"
    manifest_path = bundle_dir / "manifest.json"

    _save_rgba(source_path, ref_arr)
    _save_mask_l(mask_path, mask_arr)
    _save_rgba(blue_path, blue_arr)
    _save_rgba(red_path, half_red_arr)

    plan_obj: dict[str, Any] = {
        "job_id": job_id,
        "layer_ids": ["blue", "half_red"],
        "max_error": max_error,
    }
    plan_path.write_text(json.dumps(plan_obj, indent=2), encoding="utf-8")

    manifest_obj: dict[str, Any] = {
        "job_id": job_id,
        "source_sha256": compute_sha256(source_path),
        "session_id": session_id,
        "observed_gpu": observed_gpu,
        "layers": [
            {
                "id": "blue",
                "path": "layers/01_blue.png",
                "sha256": compute_sha256(blue_path),
            },
            {
                "id": "half_red",
                "path": "layers/02_half_red.png",
                "sha256": compute_sha256(red_path),
            },
        ],
    }
    manifest_path.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")

    return {
        "plan": plan_path,
        "source": source_path,
        "mask": mask_path,
        "bundle": bundle_dir,
        "manifest": manifest_path,
        "blue": blue_path,
        "half_red": red_path,
    }


def test_golden_half_red_over_blue_pass(tmp_path: Path) -> None:
    fx = _make_golden_bundle(tmp_path)
    report = evaluate_bundle(fx["plan"], fx["source"], fx["mask"], fx["bundle"])

    assert report["pass"] is True
    assert report["errors"] == []
    assert report["job_id"] == "job-golden-001"
    assert report["session_id"] == "sess-001"
    assert report["observed_gpu"] == "NVIDIA A100-SXM4-80GB"
    assert report["max_measured_error"] == 0.0
    assert report["max_measured_rgb_error"] == 0.0
    assert report["max_measured_alpha_error"] == 0.0
    assert report["masked_pixel_count"] == 36
    assert report["mismatch_pixel_count"] == 0
    assert report["mismatch_bbox"] is None

    proc = _run_cli(fx["plan"], fx["source"], fx["mask"], fx["bundle"])
    assert proc.returncode == 0
    assert "Traceback" not in proc.stderr
    cli_report = json.loads(proc.stdout)
    assert cli_report == report


def test_swapped_ordering_composite_fails(tmp_path: Path) -> None:
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 1:5] = 255
    fx = _make_golden_bundle(tmp_path, mask_arr=mask)

    # Swap back-to-front order in BOTH plan and manifest so metadata passes and compositing catches it.
    plan = json.loads(fx["plan"].read_text(encoding="utf-8"))
    plan["layer_ids"] = ["half_red", "blue"]
    fx["plan"].write_text(json.dumps(plan), encoding="utf-8")

    manifest = json.loads(fx["manifest"].read_text(encoding="utf-8"))
    manifest["layers"] = list(reversed(manifest["layers"]))
    fx["manifest"].write_text(json.dumps(manifest), encoding="utf-8")

    proc = _run_cli(fx["plan"], fx["source"], fx["mask"], fx["bundle"])
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    report = json.loads(proc.stdout)

    assert report["pass"] is False
    assert report["max_measured_error"] == pytest.approx(128.0)
    assert report["mismatch_pixel_count"] == 16
    assert report["mismatch_bbox"] == {
        "x_min": 1,
        "y_min": 2,
        "x_max": 4,
        "y_max": 5,
        "width": 4,
        "height": 4,
    }


def test_swapped_ordering_manifest_vs_plan_fails(tmp_path: Path) -> None:
    fx = _make_golden_bundle(tmp_path)
    manifest = json.loads(fx["manifest"].read_text(encoding="utf-8"))
    manifest["layers"] = list(reversed(manifest["layers"]))
    fx["manifest"].write_text(json.dumps(manifest), encoding="utf-8")

    report = evaluate_bundle(fx["plan"], fx["source"], fx["mask"], fx["bundle"])
    assert report["pass"] is False
    assert any("order" in err.lower() for err in report["errors"])


def test_visible_transparent_black_hole_fails(tmp_path: Path) -> None:
    # Reference is opaque black (0,0,0,255); premultiplied RGB is (0,0,0) everywhere,
    # so only alpha comparison catches a (0,0,0,0) transparent black hole inside the mask.
    ref = np.zeros((8, 8, 4), dtype=np.uint8)
    ref[..., 3] = 255

    base = ref.copy()
    base[2:5, 3:6] = (0, 0, 0, 0)  # 3x3 transparent black hole

    overlay = np.zeros((8, 8, 4), dtype=np.uint8)  # fully transparent
    mask = np.full((8, 8), 255, dtype=np.uint8)

    fx = _make_golden_bundle(
        tmp_path,
        mask_arr=mask,
        blue_arr=base,
        half_red_arr=overlay,
        ref_arr=ref,
    )
    report = evaluate_bundle(fx["plan"], fx["source"], fx["mask"], fx["bundle"])

    assert report["pass"] is False
    assert report["max_measured_rgb_error"] == 0.0
    assert report["max_measured_alpha_error"] == pytest.approx(255.0)
    assert report["max_measured_error"] == pytest.approx(255.0)
    assert report["mismatch_pixel_count"] == 9
    assert report["mismatch_bbox"] == {
        "x_min": 3,
        "y_min": 2,
        "x_max": 5,
        "y_max": 4,
        "width": 3,
        "height": 3,
    }


def test_difference_outside_mask_passes(tmp_path: Path) -> None:
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 2:6] = 255

    blue = np.zeros((8, 8, 4), dtype=np.uint8)
    blue[..., :] = (0, 0, 255, 255)
    # Severe corruption exclusively outside the visible mask
    blue[0:2, 0:2] = (0, 255, 0, 255)
    blue[6:8, 6:8] = (0, 0, 0, 0)

    fx = _make_golden_bundle(tmp_path, mask_arr=mask, blue_arr=blue)
    report = evaluate_bundle(fx["plan"], fx["source"], fx["mask"], fx["bundle"])

    assert report["pass"] is True
    assert report["errors"] == []
    assert report["max_measured_error"] == 0.0
    assert report["masked_pixel_count"] == 16
    assert report["mismatch_pixel_count"] == 0
    assert report["mismatch_bbox"] is None


@pytest.mark.parametrize(
    "gpu_label",
    [
        "NVIDIA A100-SXM4-40GB",
        "NVIDIA A100-SXM4-80GB",
        "NVIDIA A100-PCIE-40GB",
        "NVIDIA A100-PCIE-80GB",
        "NVIDIA A100 80GB PCIe",
        "NVIDIA A100 40GB PCIe",
        "NVIDIA A100-SXM-80GB",
        "Tesla A100-SXM4-40GB",
        "A100-SXM4-40GB",
    ],
)
def test_valid_a100_gpu_variants(gpu_label: str) -> None:
    assert is_valid_a100_gpu(gpu_label) is True


@pytest.mark.parametrize(
    "bad_gpu",
    [
        "Tesla T4",
        "NVIDIA L4",
        "NVIDIA H100 80GB HBM3",
        "NVIDIA A100",
        "A100",
        "NVIDIA A100-SXM4-16GB",
        "NVIDIA A100-SXM5-80GB",
        "NVIDIA A100-SXM4-80GB\n",
        "",
    ],
)
def test_bad_gpu_rejected(tmp_path: Path, bad_gpu: str) -> None:
    assert is_valid_a100_gpu(bad_gpu) is False
    fx = _make_golden_bundle(tmp_path, observed_gpu=bad_gpu)
    report = evaluate_bundle(fx["plan"], fx["source"], fx["mask"], fx["bundle"])
    assert report["pass"] is False
    assert any("observed_gpu" in err for err in report["errors"])


def test_local_layers_need_no_gpu_label_but_keep_file_checks(tmp_path: Path) -> None:
    fx = _make_golden_bundle(tmp_path)
    manifest = json.loads(fx["manifest"].read_text(encoding="utf-8"))
    del manifest["observed_gpu"]
    fx["manifest"].write_text(json.dumps(manifest), encoding="utf-8")
    args = (fx["plan"], fx["source"], fx["mask"], fx["bundle"])
    assert not evaluate_bundle(*args)["pass"]

    plan = json.loads(fx["plan"].read_text(encoding="utf-8"))
    plan["require_a100"] = False
    fx["plan"].write_text(json.dumps(plan), encoding="utf-8")
    result = evaluate_bundle(*args)
    assert result["pass"] and result["observed_gpu"] is None
    manifest["layers"][0]["sha256"] = "0" * 64
    fx["manifest"].write_text(json.dumps(manifest), encoding="utf-8")
    assert not evaluate_bundle(*args)["pass"]


def test_bad_job_id_fails(tmp_path: Path) -> None:
    fx = _make_golden_bundle(tmp_path)
    manifest = json.loads(fx["manifest"].read_text(encoding="utf-8"))
    manifest["job_id"] = "job-different-999"
    fx["manifest"].write_text(json.dumps(manifest), encoding="utf-8")

    report = evaluate_bundle(fx["plan"], fx["source"], fx["mask"], fx["bundle"])
    assert report["pass"] is False
    assert any("job" in err.lower() for err in report["errors"])


def test_bad_source_and_layer_digests_fail(tmp_path: Path) -> None:
    fx = _make_golden_bundle(tmp_path)
    manifest = json.loads(fx["manifest"].read_text(encoding="utf-8"))
    manifest["source_sha256"] = "0" * 64
    manifest["layers"][0]["sha256"] = "f" * 64
    fx["manifest"].write_text(json.dumps(manifest), encoding="utf-8")

    report = evaluate_bundle(fx["plan"], fx["source"], fx["mask"], fx["bundle"])
    assert report["pass"] is False
    assert any("source_sha256" in err for err in report["errors"])
    assert any("SHA-256 mismatch" in err for err in report["errors"])


def test_missing_layer_from_manifest_and_disk_fails(tmp_path: Path) -> None:
    # 1. Missing layer id from manifest
    case1 = tmp_path / "missing_manifest"
    fx1 = _make_golden_bundle(case1)
    manifest1 = json.loads(fx1["manifest"].read_text(encoding="utf-8"))
    manifest1["layers"] = [manifest1["layers"][0]]
    fx1["manifest"].write_text(json.dumps(manifest1), encoding="utf-8")

    rep1 = evaluate_bundle(fx1["plan"], fx1["source"], fx1["mask"], fx1["bundle"])
    assert rep1["pass"] is False
    assert any("missing" in err.lower() and "half_red" in err for err in rep1["errors"])

    # 2. Missing layer file on disk
    case2 = tmp_path / "missing_disk"
    fx2 = _make_golden_bundle(case2)
    fx2["half_red"].unlink()

    rep2 = evaluate_bundle(fx2["plan"], fx2["source"], fx2["mask"], fx2["bundle"])
    assert rep2["pass"] is False
    assert any("does not exist" in err for err in rep2["errors"])


def test_bad_layer_paths_fail(tmp_path: Path) -> None:
    # 1. Traversal escaping bundle directory
    case1 = tmp_path / "escape"
    fx1 = _make_golden_bundle(case1)
    outside_png = case1 / "outside.png"
    outside_png.write_bytes(fx1["half_red"].read_bytes())
    m1 = json.loads(fx1["manifest"].read_text(encoding="utf-8"))
    m1["layers"][1]["path"] = "../outside.png"
    m1["layers"][1]["sha256"] = compute_sha256(outside_png)
    fx1["manifest"].write_text(json.dumps(m1), encoding="utf-8")
    r1 = evaluate_bundle(fx1["plan"], fx1["source"], fx1["mask"], fx1["bundle"])
    assert r1["pass"] is False
    assert any("escapes bundle" in err for err in r1["errors"])

    # 2. Absolute path
    case2 = tmp_path / "abs"
    fx2 = _make_golden_bundle(case2)
    m2 = json.loads(fx2["manifest"].read_text(encoding="utf-8"))
    m2["layers"][1]["path"] = str(fx2["half_red"].resolve())
    fx2["manifest"].write_text(json.dumps(m2), encoding="utf-8")
    r2 = evaluate_bundle(fx2["plan"], fx2["source"], fx2["mask"], fx2["bundle"])
    assert r2["pass"] is False
    assert any("relative" in err.lower() for err in r2["errors"])

    # 3. Non-PNG filename
    case3 = tmp_path / "non_png"
    fx3 = _make_golden_bundle(case3)
    txt_file = fx3["bundle"] / "layers" / "02_half_red.txt"
    txt_file.write_bytes(fx3["half_red"].read_bytes())
    m3 = json.loads(fx3["manifest"].read_text(encoding="utf-8"))
    m3["layers"][1]["path"] = "layers/02_half_red.txt"
    fx3["manifest"].write_text(json.dumps(m3), encoding="utf-8")
    r3 = evaluate_bundle(fx3["plan"], fx3["source"], fx3["mask"], fx3["bundle"])
    assert r3["pass"] is False
    assert any(".png" in err for err in r3["errors"])

    # 4. Duplicate resolved path via ./ prefix
    case4 = tmp_path / "dup_path"
    fx4 = _make_golden_bundle(case4)
    m4 = json.loads(fx4["manifest"].read_text(encoding="utf-8"))
    m4["layers"][1]["path"] = "./layers/01_blue.png"
    m4["layers"][1]["sha256"] = m4["layers"][0]["sha256"]
    fx4["manifest"].write_text(json.dumps(m4), encoding="utf-8")
    r4 = evaluate_bundle(fx4["plan"], fx4["source"], fx4["mask"], fx4["bundle"])
    assert r4["pass"] is False
    assert any("duplicate layer path" in err.lower() for err in r4["errors"])


def test_mask_and_layer_format_validation(tmp_path: Path) -> None:
    # Empty mask
    case1 = tmp_path / "empty_mask"
    fx1 = _make_golden_bundle(case1, mask_arr=np.zeros((8, 8), dtype=np.uint8))
    r1 = evaluate_bundle(fx1["plan"], fx1["source"], fx1["mask"], fx1["bundle"])
    assert r1["pass"] is False
    assert any("empty" in err.lower() for err in r1["errors"])

    # Non-binary mask (gray value 128)
    case2 = tmp_path / "gray_mask"
    gray_mask = np.full((8, 8), 128, dtype=np.uint8)
    fx2 = _make_golden_bundle(case2, mask_arr=gray_mask)
    r2 = evaluate_bundle(fx2["plan"], fx2["source"], fx2["mask"], fx2["bundle"])
    assert r2["pass"] is False
    assert any("binary" in err.lower() for err in r2["errors"])

    # Non-RGBA layer (RGB PNG)
    case3 = tmp_path / "rgb_layer"
    fx3 = _make_golden_bundle(case3)
    rgb_arr = np.zeros((8, 8, 3), dtype=np.uint8)
    Image.fromarray(rgb_arr, mode="RGB").save(fx3["blue"], format="PNG")
    m3 = json.loads(fx3["manifest"].read_text(encoding="utf-8"))
    m3["layers"][0]["sha256"] = compute_sha256(fx3["blue"])
    fx3["manifest"].write_text(json.dumps(m3), encoding="utf-8")
    r3 = evaluate_bundle(fx3["plan"], fx3["source"], fx3["mask"], fx3["bundle"])
    assert r3["pass"] is False
    assert any("RGBA" in err for err in r3["errors"])


def test_cli_bad_inputs_no_traceback(tmp_path: Path) -> None:
    # Malformed plan JSON & nonexistent paths
    bad_plan = tmp_path / "bad_plan.json"
    bad_plan.write_text("{not valid json", encoding="utf-8")

    proc = _run_cli(
        bad_plan,
        tmp_path / "no_ref.png",
        tmp_path / "no_mask.png",
        tmp_path / "no_bundle",
    )
    assert proc.returncode == 1
    assert "Traceback" not in proc.stdout
    assert "Traceback" not in proc.stderr
    report = json.loads(proc.stdout)
    assert report["pass"] is False
    assert len(report["errors"]) >= 3

    # Boolean max_error rejected cleanly
    fx = _make_golden_bundle(tmp_path / "bool_err")
    plan = json.loads(fx["plan"].read_text(encoding="utf-8"))
    plan["max_error"] = True
    fx["plan"].write_text(json.dumps(plan), encoding="utf-8")
    proc_bool = _run_cli(fx["plan"], fx["source"], fx["mask"], fx["bundle"])
    assert proc_bool.returncode == 1
    assert "Traceback" not in proc_bool.stderr
    rep_bool = json.loads(proc_bool.stdout)
    assert rep_bool["pass"] is False
    assert any("max_error" in err for err in rep_bool["errors"])

    # Missing CLI flags produce JSON error without traceback
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    )
    proc_args = subprocess.run(
        [sys.executable, "-m", "layer_acceptance"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_args.returncode == 2
    assert "Traceback" not in proc_args.stdout
    assert "Traceback" not in proc_args.stderr
    rep_args = json.loads(proc_args.stdout)
    assert rep_args["pass"] is False


def test_mismatch_participating_layer_ids_and_non_attribution(tmp_path: Path) -> None:
    # 4 layers on an 8x8 canvas:
    # - bg: opaque blue everywhere (nonzero alpha on mismatch pixels)
    # - mid_patch: half-red on [1:7, 1:7], perturbed at disjoint pixels (1,1) and (6,6)
    # - top_corner: opaque green only at (0,0) (outside mismatch bbox)
    # - center_match: opaque white only at (3,3) (inside mismatch bbox, zero alpha on mismatch pixels)
    bg = np.zeros((8, 8, 4), dtype=np.uint8)
    bg[..., :] = (0, 0, 255, 255)

    mid_patch = np.zeros((8, 8, 4), dtype=np.uint8)
    mid_patch[1:7, 1:7] = (255, 0, 0, 128)
    mid_patch[1, 1] = (255, 255, 0, 128)
    mid_patch[6, 6] = (255, 255, 0, 128)

    top_corner = np.zeros((8, 8, 4), dtype=np.uint8)
    top_corner[0, 0] = (0, 255, 0, 255)

    center_match = np.zeros((8, 8, 4), dtype=np.uint8)
    center_match[3, 3] = (255, 255, 255, 255)

    ref = np.zeros((8, 8, 4), dtype=np.uint8)
    ref[..., :] = (0, 0, 255, 255)
    ref[1:7, 1:7] = (128, 0, 127, 255)
    ref[0, 0] = (0, 255, 0, 255)
    ref[3, 3] = (255, 255, 255, 255)

    mask = np.full((8, 8), 255, dtype=np.uint8)

    plan_path = tmp_path / "plan.json"
    source_path = tmp_path / "ref.png"
    mask_path = tmp_path / "mask.png"
    bundle_dir = tmp_path / "bundle"

    _save_rgba(source_path, ref)
    _save_mask_l(mask_path, mask)

    layer_specs = [
        ("bg", "layers/01_bg.png", bg),
        ("mid_patch", "layers/02_mid_patch.png", mid_patch),
        ("top_corner", "layers/03_top_corner.png", top_corner),
        ("center_match", "layers/04_center_match.png", center_match),
    ]
    manifest_layers = []
    for lid, rel_path, arr in layer_specs:
        out_path = bundle_dir / rel_path
        _save_rgba(out_path, arr)
        manifest_layers.append(
            {"id": lid, "path": rel_path, "sha256": compute_sha256(out_path)}
        )

    plan_path.write_text(
        json.dumps(
            {
                "job_id": "job-participants-001",
                "layer_ids": [lid for lid, _, _ in layer_specs],
                "max_error": 0,
            }
        ),
        encoding="utf-8",
    )
    (bundle_dir / "manifest.json").write_text(
        json.dumps(
            {
                "job_id": "job-participants-001",
                "source_sha256": compute_sha256(source_path),
                "session_id": "sess-participants-001",
                "observed_gpu": "NVIDIA A100-SXM4-80GB",
                "layers": manifest_layers,
            }
        ),
        encoding="utf-8",
    )

    report = evaluate_bundle(plan_path, source_path, mask_path, bundle_dir)
    assert report["pass"] is False
    assert report["max_measured_error"] == pytest.approx(128.0)
    assert report["mismatch_pixel_count"] == 2
    assert report["mismatch_bbox"] == {
        "x_min": 1,
        "y_min": 1,
        "x_max": 6,
        "y_max": 6,
        "width": 6,
        "height": 6,
    }
    assert report["participating_layer_ids"] == ["bg", "mid_patch"]
    assert "top_corner" not in report["participating_layer_ids"]
    assert "center_match" not in report["participating_layer_ids"]
    # Report errors must not attribute blame to any single layer
    assert all("caused" not in err.lower() for err in report["errors"])
    assert all("mid_patch" not in err and "bg" not in err for err in report["errors"])

    proc = _run_cli(plan_path, source_path, mask_path, bundle_dir)
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert json.loads(proc.stdout) == report


def test_streaming_compositor_accepts_generator(tmp_path: Path) -> None:
    layers = [
        np.full((4, 4, 4), (0, 0, 255, 255), dtype=np.uint8),
        np.full((4, 4, 4), (255, 0, 0, 128), dtype=np.uint8),
    ]
    gen_pm, gen_a = composite_alpha_over(layer for layer in layers)

    comp = AlphaOverCompositor(4, 4)
    for layer in layers:
        comp.add_layer(layer)
    stream_pm, stream_a = comp.finalize()

    assert np.array_equal(gen_pm, stream_pm)
    assert np.array_equal(gen_a, stream_a)

    fx = _make_golden_bundle(tmp_path)
    report = evaluate_bundle(fx["plan"], fx["source"], fx["mask"], fx["bundle"])
    assert report["pass"] is True
    assert report["participating_layer_ids"] == []
