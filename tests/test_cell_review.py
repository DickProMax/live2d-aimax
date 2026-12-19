"""Synthetic unit and CLI tests for cell_review."""

from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

import pytest

from cell_review import (
    DEFAULT_MIN_AREA_RATIO,
    InputValidationError,
    _build_root_patch_and_samples,
    _signed_double_area,
    review_file,
    review_json_bytes,
    review_mesh,
)


def _apply_linear(
    vertices: list[list[int | float]],
    a: float | int,
    b: float | int,
    c: float | int,
    d: float | int,
) -> list[list[float | int]]:
    return [[a * x + b * y, c * x + d * y] for x, y in vertices]


def _make_grid(
    *,
    mesh_id: str = "muzzle_mesh_01",
    rest: list[list[int | float]] | None = None,
    triangles: list[list[int]] | None = None,
    axis_names: tuple[str, str] = ("ParamAngleX", "ParamAngleY"),
    x_levels: tuple[int | float, int | float, int | float] = (-30, 0, 30),
    y_levels: tuple[int | float, int | float, int | float] = (-10, 0, 10),
    transform_fn: Callable[[int, int, list[list[int | float]]], list[list[int | float]]] | None = None,
    extra_top: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if rest is None:
        rest = [[0, 0], [1, 0], [0, 1]]
    if triangles is None:
        triangles = [[0, 1, 2]]
    a0, a1 = axis_names
    poses: list[dict[str, Any]] = []
    for ix, xv in enumerate(x_levels):
        for iy, yv in enumerate(y_levels):
            if transform_fn is None:
                verts = copy.deepcopy(rest)
            else:
                verts = transform_fn(ix, iy, rest)
            poses.append(
                {
                    "parameters": {a0: xv, a1: yv},
                    "vertices": verts,
                    "poseMeta": f"cell_{ix}_{iy}",
                }
            )
    payload: dict[str, Any] = {
        "meshId": mesh_id,
        "rest": rest,
        "triangles": triangles,
        "poses": poses,
    }
    if extra_top:
        payload.update(extra_top)
    return payload


def _run_cli(args: list[str]) -> tuple[int, dict[str, Any], str]:
    proc = subprocess.run(
        [sys.executable, "-m", "cell_review", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    parsed = json.loads(proc.stdout)
    return proc.returncode, parsed, proc.stderr


def test_affine_identity_and_metadata_ignored(tmp_path: Path) -> None:
    payload = _make_grid(
        rest=[[0, 0], [2, 0], [0, 2], [2, 2]],
        triangles=[[0, 1, 2], [1, 3, 2]],
        extra_top={"schemaVersion": "editor-obs-1", "extra": {"ignored": True}},
    )
    raw_bytes = json.dumps(payload).encode("utf-8")
    json_path = tmp_path / "identity.json"
    json_path.write_bytes(raw_bytes)

    rc, report, stderr = _run_cli([str(json_path)])
    assert stderr == ""
    assert rc == 0
    assert report["accepted"] is False
    assert report["status"] == "bounded"
    assert report["scope"]["evidence_only"] is True
    assert report["scope"]["certifies_cubism_interpolation"] is False
    assert report["scope"]["certifies_world_or_ancestor_warps"] is False
    assert report["scope"]["certifies_visibility"] is False
    assert report["scope"]["certifies_commercial_quality"] is False
    assert report["scope"]["certifies_user_orders"] is False
    assert report["input_sha256"] == hashlib.sha256(raw_bytes).hexdigest()
    assert report["mesh_id"] == "muzzle_mesh_01"
    assert report["axis_levels"] == {"ParamAngleX": [-30, 0, 30], "ParamAngleY": [-10, 0, 10]}
    assert report["counts"] == {"triangles": 2, "cells": 4, "pairs": 8}
    assert report["threshold"] == 0.02
    assert report["threshold_exact"] == "1/50"
    assert report["status_counts"] == {"bounded": 8, "violation": 0, "unresolved": 0}
    assert report["conservative_bounds"]["lower_ratio_exact"] == "1"
    assert report["conservative_bounds"]["upper_ratio_exact"] == "1"
    assert report["tightest_observed"]["ratio_exact"] == "1"
    assert report["violations"] == []
    assert report["unresolved"] == []


def test_simple_affine_scaling_bounded() -> None:
    # Linear scaling along X: 0.5 at ix=0, 1.0 at ix=1 (rest), 1.5 at ix=2.
    # Ratio along X goes from 0.25 to 1.0 to 2.25; all strictly above 0.02.
    def scale_fn(ix: int, iy: int, rest: list[list[int | float]]) -> list[list[int | float]]:
        s = (0.5, 1.0, 1.5)[ix]
        return _apply_linear(rest, s, 0, 0, s)

    payload = _make_grid(transform_fn=scale_fn)
    report = review_json_bytes(json.dumps(payload).encode("utf-8"))
    assert report["accepted"] is False
    assert report["status"] == "bounded"
    assert report["status_counts"] == {"bounded": 4, "violation": 0, "unresolved": 0}
    assert Fraction(report["conservative_bounds"]["lower_ratio_exact"]) >= DEFAULT_MIN_AREA_RATIO
    assert Fraction(report["conservative_bounds"]["lower_ratio_exact"]) <= Fraction(
        report["tightest_observed"]["ratio_exact"]
    )
    assert report["tightest_observed"]["ratio_exact"] == "1/4"


def test_negative_rest_winding_preserved_and_flip_detected(tmp_path: Path) -> None:
    # Clockwise triangle: rest signed double area = -1 (negative winding).
    cw_rest = [[0, 0], [0, 1], [1, 0]]
    assert _signed_double_area(
        (Fraction(0), Fraction(0)),
        (Fraction(0), Fraction(1)),
        (Fraction(1), Fraction(0)),
    ) == Fraction(-1)

    safe_payload = _make_grid(rest=cw_rest, triangles=[[0, 1, 2]])
    safe_path = tmp_path / "neg_winding_safe.json"
    safe_path.write_text(json.dumps(safe_payload), encoding="utf-8")
    rc, safe_report, _ = _run_cli([str(safe_path)])
    assert rc == 0
    assert safe_report["accepted"] is False
    assert safe_report["status"] == "bounded"
    assert safe_report["conservative_bounds"]["lower_ratio_exact"] == "1"
    assert safe_report["tightest_observed"]["ratio_exact"] == "1"

    # Flipping winding at ix=2 (x -> -x) produces ratio -1 relative to negative rest area.
    def flip_fn(ix: int, iy: int, rest: list[list[int | float]]) -> list[list[int | float]]:
        if ix == 2:
            return _apply_linear(rest, -1, 0, 0, 1)
        return copy.deepcopy(rest)

    flip_payload = _make_grid(rest=cw_rest, triangles=[[0, 1, 2]], transform_fn=flip_fn)
    flip_report = review_json_bytes(json.dumps(flip_payload).encode("utf-8"))
    assert flip_report["accepted"] is False
    assert flip_report["status"] == "violation"
    assert flip_report["status_counts"]["violation"] == 2
    assert all(Fraction(w["ratio_exact"]) < DEFAULT_MIN_AREA_RATIO for w in flip_report["violations"])
    assert any(Fraction(w["ratio_exact"]) == Fraction(-1) for w in flip_report["violations"])


def test_four_corners_safe_interior_fold_horizontal_diagonal(tmp_path: Path) -> None:
    # Apply local diagonal change (1, 1) -> (-1, -3) horizontally across ix=1 -> ix=2.
    # All four corners of every cell have positive ratio (+1 or +3), yet inside the right
    # cells r(u) = (1 - 2u)(1 - 4u) vanishes at u=1/2 (ParamAngleX=15) and reaches -1/8 at u=3/8.
    def diag_fold_fn(ix: int, iy: int, rest: list[list[int | float]]) -> list[list[int | float]]:
        if ix == 2:
            return _apply_linear(rest, -1, 0, 0, -3)
        return copy.deepcopy(rest)

    payload = _make_grid(transform_fn=diag_fold_fn)
    path = tmp_path / "interior_fold.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    rc, report, _ = _run_cli([str(path)])
    assert rc == 1
    assert report["accepted"] is False
    assert report["status"] == "violation"
    assert report["status_counts"] == {"bounded": 2, "violation": 2, "unresolved": 0}
    assert len(report["violations"]) == 2
    for witness in report["violations"]:
        assert witness["triangle_index"] == 0
        assert Fraction(witness["ratio_exact"]) < DEFAULT_MIN_AREA_RATIO
        assert witness["parameters"]["ParamAngleX"] == 15
        assert witness["parameters"]["ParamAngleY"] in (-10, 0, 10)
    # Conservative Bernstein bound (-2) must stay strictly separate from observed sample (0).
    assert report["conservative_bounds"]["lower_ratio_exact"] == "-2"
    assert report["tightest_observed"]["ratio_exact"] == "0"
    assert Fraction(report["conservative_bounds"]["lower_ratio_exact"]) < Fraction(
        report["tightest_observed"]["ratio_exact"]
    )


def test_interior_fold_caught_after_subdivision_when_depth0_samples_safe() -> None:
    # Local diagonal change (1, 1) -> (-2, -4) horizontally gives r(u) = (1 - 3u)(1 - 5u).
    # All 9 depth-0 samples at u in {0, 1/2, 1} are safe: r(0)=1, r(1/2)=3/4, r(1)=8.
    # Subdivision to depth 1 finds an actual negative fold witness r(1/4) = -1/16 at ParamAngleX=7.5.
    def deeper_fold_fn(ix: int, iy: int, rest: list[list[int | float]]) -> list[list[int | float]]:
        if ix == 2:
            return _apply_linear(rest, -2, 0, 0, -4)
        return copy.deepcopy(rest)

    payload = _make_grid(transform_fn=deeper_fold_fn)
    report = review_json_bytes(json.dumps(payload).encode("utf-8"))
    assert report["accepted"] is False
    assert report["status"] == "violation"
    assert report["limits"]["total_subdivisions_used"] > 0
    assert report["status_counts"] == {"bounded": 2, "violation": 2, "unresolved": 0}
    for witness in report["violations"]:
        assert witness["ratio_exact"] == "-1/16"
        assert witness["parameters_exact"]["ParamAngleX"] == "15/2"


def test_valid_rotation_coarse_negative_control_refined_successfully(tmp_path: Path) -> None:
    # Exact rational rotation cos=-0.6, sin=0.8 (~126.87 deg) at ix=2.
    # Coarse Bernstein control b1 = -0.6 < 0, but true min is r(1/2) = 0.2 >= 0.02.
    def rot_fn(ix: int, iy: int, rest: list[list[int | float]]) -> list[list[int | float]]:
        if ix == 2:
            return _apply_linear(rest, -0.6, -0.8, 0.8, -0.6)
        return copy.deepcopy(rest)

    payload = _make_grid(transform_fn=rot_fn)

    # Confirm root patch really has a coarse negative Bernstein control.
    v_id = ((Fraction(0), Fraction(0)), (Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)))
    v_rot = (
        (Fraction(0), Fraction(0)),
        (Fraction(-3, 5), Fraction(4, 5)),
        (Fraction(-4, 5), Fraction(-3, 5)),
    )
    root_patch, _ = _build_root_patch_and_samples(v_id, v_rot, v_id, v_rot, (0, 1, 2), Fraction(1))
    assert root_patch.min_b == Fraction(-3, 5)
    assert root_patch.min_b < 0

    # A negative control alone must NOT be reported as a violation witness when refinement is disabled.
    unrefined = review_json_bytes(json.dumps(payload).encode("utf-8"), max_depth=0)
    assert unrefined["status"] == "unresolved"
    assert unrefined["violations"] == []
    assert unrefined["status_counts"] == {"bounded": 2, "violation": 0, "unresolved": 2}
    assert unrefined["conservative_bounds"]["lower_ratio_exact"] == "-3/5"
    assert unrefined["tightest_observed"]["ratio_exact"] == "1/5"

    # Full CLI run refines successfully and certifies bounded (exit 0).
    path = tmp_path / "valid_rotation.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    rc, report, _ = _run_cli([str(path)])
    assert rc == 0
    assert report["accepted"] is False
    assert report["status"] == "bounded"
    assert report["status_counts"] == {"bounded": 4, "violation": 0, "unresolved": 0}
    assert report["limits"]["total_subdivisions_used"] > 0
    assert report["conservative_bounds"]["lower_ratio_exact"] == "1/5"
    assert report["tightest_observed"]["ratio_exact"] == "1/5"
    assert report["violations"] == []


def test_exact_equality_threshold_and_no_float_rounding(tmp_path: Path) -> None:
    # Rotation cos=-0.96, sin=0.28 (-24/25, 7/25) gives exact minimum r(1/2) = 1/50 = 0.02.
    def exact_boundary_fn(ix: int, iy: int, rest: list[list[int | float]]) -> list[list[int | float]]:
        if ix == 2:
            return _apply_linear(rest, -0.96, -0.28, 0.28, -0.96)
        return copy.deepcopy(rest)

    payload = _make_grid(transform_fn=exact_boundary_fn)
    path = tmp_path / "equality.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    # At exact threshold 0.02, min_b == 1/50 >= 1/50 certifies bounded (exit 0).
    rc_eq, report_eq, _ = _run_cli([str(path), "--min-area-ratio", "0.02"])
    assert rc_eq == 0
    assert report_eq["accepted"] is False
    assert report_eq["status"] == "bounded"
    assert report_eq["conservative_bounds"]["lower_ratio_exact"] == "1/50"
    assert report_eq["tightest_observed"]["ratio_exact"] == "1/50"

    # At 0.02 + 1e-18 (indistinguishable in IEEE-754 float64), exact Fraction catches violation (exit 1).
    rc_above, report_above, _ = _run_cli([str(path), "--min-area-ratio", "0.020000000000000001"])
    assert rc_above == 1
    assert report_above["accepted"] is False
    assert report_above["status"] == "violation"
    assert report_above["status_counts"]["violation"] == 2
    assert all(w["ratio_exact"] == "1/50" for w in report_above["violations"])


def test_unresolved_max_depth_and_work_cap(tmp_path: Path) -> None:
    # Linear map (1, 0) -> (-1.94, 0.42) gives r(u) = 0.02 + 8.82 * (u - 1/3)^2.
    # Minimum is exactly 0.02 at non-dyadic u = 1/3: all dyadic samples are > 0.02,
    # while the Bernstein lower bound on the subinterval containing 1/3 remains < 0.02 at depth 5.
    def non_dyadic_min_fn(ix: int, iy: int, rest: list[list[int | float]]) -> list[list[int | float]]:
        if ix == 2:
            return _apply_linear(rest, -1.94, -0.42, 0.42, -1.94)
        return copy.deepcopy(rest)

    payload = _make_grid(transform_fn=non_dyadic_min_fn)
    path = tmp_path / "unresolved.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    rc, report, _ = _run_cli([str(path), "--min-area-ratio", "0.02"])
    assert rc == 1
    assert report["accepted"] is False
    assert report["status"] == "unresolved"
    assert report["status_counts"] == {"bounded": 2, "violation": 0, "unresolved": 2}
    assert report["violations"] == []
    assert len(report["unresolved"]) == 2
    assert all(item["reason"] == "max_depth" for item in report["unresolved"])
    # Conservative lower bound is below 0.02 while tightest observed sample is strictly above 0.02.
    assert Fraction(report["conservative_bounds"]["lower_ratio_exact"]) < Fraction(1, 50)
    assert Fraction(report["tightest_observed"]["ratio_exact"]) > Fraction(1, 50)

    # Explicit work cap stops refinement early and marks unresolved (never auto-passes).
    capped = review_file(path, max_subdivisions_per_pair=2)
    assert capped["status"] == "unresolved"
    assert capped["accepted"] is False
    assert capped["limits"]["work_cap_hit"] is True
    assert all(item["reason"] == "work_cap" for item in capped["unresolved"])


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.pop("meshId"),
        lambda d: d.__setitem__("meshId", "   "),
        lambda d: d.__setitem__("meshId", 123),
        lambda d: d.pop("rest"),
        lambda d: d.__setitem__("rest", [[0, 0], [1, 0]]),
        lambda d: d.__setitem__("rest", [[True, 0], [1, 0], [0, 1]]),
        lambda d: d.__setitem__("rest", [[0, 0, 0], [1, 0], [0, 1]]),
        lambda d: d.__setitem__("rest", [[0, 0], [1, 0], [2, 0]]),  # degenerate collinear rest triangle
        lambda d: d.__setitem__("triangles", []),
        lambda d: d.__setitem__("triangles", [[0, 1]]),
        lambda d: d.__setitem__("triangles", [[0, 1, 3]]),  # out of range
        lambda d: d.__setitem__("triangles", [[-1, 1, 2]]),  # negative index
        lambda d: d.__setitem__("triangles", [[0, 0, 1]]),  # repeated vertex in triangle
        lambda d: d.__setitem__("triangles", [[True, 1, 2]]),  # bool index
        lambda d: d.__setitem__("triangles", [[0.0, 1, 2]]),  # float index
        lambda d: d.__setitem__("triangles", [[0, 1, 2], [0, 1, 2]]),  # exact duplicate triangle
        lambda d: d.__setitem__("triangles", [[0, 1, 2], [1, 2, 0]]),  # cyclic duplicate triangle
        lambda d: d.__setitem__("triangles", [[0, 1, 2], [0, 2, 1]]),  # reversed duplicate triangle
        lambda d: d.__setitem__("poses", d["poses"][:8]),  # wrong pose count
        lambda d: d["poses"][0].__setitem__("parameters", {"ParamAngleX": -30}),  # 1 axis
        lambda d: d["poses"][0].__setitem__(
            "parameters", {"ParamAngleX": -30, "ParamAngleY": -10, "ParamAngleZ": 0}
        ),  # 3 axes
        lambda d: d["poses"][0].__setitem__("parameters", {"ParamAngleX": -30, "OtherAxis": -10}),
        lambda d: d["poses"][0].__setitem__("parameters", {"ParamAngleX": False, "ParamAngleY": -10}),
        lambda d: d["poses"][8].__setitem__("parameters", copy.deepcopy(d["poses"][0]["parameters"])),  # duplicate pose
        lambda d: d["poses"][8].__setitem__("parameters", {"ParamAngleX": 45, "ParamAngleY": 10}),  # not a 3x3 grid
        lambda d: d["poses"][0].__setitem__("vertices", [[0, 0], [1, 0]]),  # bad vertex length
        lambda d: d["poses"][4].__setitem__("vertices", [[0, 0], [2, 0], [0, 1]]),  # middle/middle != rest
    ],
)
def test_malformed_inputs_rejected(mutator: Callable[[dict[str, Any]], Any]) -> None:
    payload = _make_grid()
    mutator(payload)
    # Use json roundtrip so float indices like 0.0 stay Fraction in JSON parsing too.
    raw_bytes = json.dumps(payload).encode("utf-8")
    with pytest.raises(InputValidationError):
        review_json_bytes(raw_bytes)


def test_nonfinite_and_duplicate_json_keys_and_cli_exit_2(tmp_path: Path) -> None:
    # Non-finite float in direct Python API
    nan_payload = _make_grid()
    nan_payload["rest"][0][0] = math.nan
    with pytest.raises(InputValidationError):
        review_mesh(nan_payload)

    inf_payload = _make_grid()
    inf_payload["poses"][0]["parameters"]["ParamAngleX"] = math.inf
    with pytest.raises(InputValidationError):
        review_mesh(inf_payload)

    # Non-finite JSON constant (NaN) via CLI -> exit 2 + structured JSON on stdout
    valid_text = json.dumps(_make_grid())
    nan_text = valid_text.replace("-30", "NaN", 1)
    nan_path = tmp_path / "nan_input.json"
    nan_path.write_text(nan_text, encoding="utf-8")
    rc, err_report, _ = _run_cli([str(nan_path)])
    assert rc == 2
    assert err_report["accepted"] is False
    assert err_report["status"] == "invalid_input"
    assert err_report["input_sha256"] == hashlib.sha256(nan_text.encode("utf-8")).hexdigest()

    # Duplicate JSON key in parameters -> exit 2
    dup_key_text = valid_text.replace(
        '"ParamAngleX": -30, "ParamAngleY": -10',
        '"ParamAngleX": -30, "ParamAngleX": 30',
        1,
    )
    dup_path = tmp_path / "dup_key.json"
    dup_path.write_text(dup_key_text, encoding="utf-8")
    rc_dup, dup_report, _ = _run_cli([str(dup_path)])
    assert rc_dup == 2
    assert dup_report["status"] == "invalid_input"

    # Non-positive or invalid --min-area-ratio -> exit 2
    ok_path = tmp_path / "ok.json"
    ok_path.write_text(valid_text, encoding="utf-8")
    for bad_thresh in ("0", "-0.02", "NaN", "inf", "not-a-number"):
        rc_bad, bad_report, _ = _run_cli([str(ok_path), "--min-area-ratio", bad_thresh])
        assert rc_bad == 2
        assert bad_report["accepted"] is False
        assert bad_report["status"] == "invalid_input"

    # Missing file -> exit 2
    rc_missing, missing_report, _ = _run_cli([str(tmp_path / "does_not_exist.json")])
    assert rc_missing == 2
    assert missing_report["accepted"] is False
    assert missing_report["status"] == "invalid_input"


def test_combined_2d_xy_interior_fold_with_all_edges_safe() -> None:
    # In cell (ix=1..2, iy=1..2):
    #   (0,0) = I (det 1), (1,1) = I (det 1),
    #   (1,0) = [[-3, 3], [-3, -1]] (det 12), (0,1) = [[-3, -3], [3, 1]] (det 6).
    # All four boundary edges stay >= 8/17 (~0.47), yet at the 2D center (u=1/2, v=1/2)
    # the bilinearly interpolated matrix is diag(-1, 1/2) with signed area ratio -1/2.
    def joint_xy_fold_fn(ix: int, iy: int, rest: list[list[int | float]]) -> list[list[int | float]]:
        if ix == 2 and iy == 1:
            return _apply_linear(rest, -3, 3, -3, -1)
        if ix == 1 and iy == 2:
            return _apply_linear(rest, -3, -3, 3, 1)
        return copy.deepcopy(rest)

    payload = _make_grid(transform_fn=joint_xy_fold_fn)
    report = review_json_bytes(json.dumps(payload).encode("utf-8"))
    assert report["accepted"] is False
    assert report["status"] == "violation"
    # Cell 3 is (ix=1, iy=1) covering ParamAngleX in [0, 30], ParamAngleY in [0, 10].
    cell3_witnesses = [w for w in report["violations"] if w["cell_index"] == 3]
    assert len(cell3_witnesses) == 1
    w = cell3_witnesses[0]
    assert w["ratio_exact"] == "-1/2"
    assert w["parameters"] == {"ParamAngleX": 15, "ParamAngleY": 5}


def test_shuffled_poses_and_unsorted_axis_names() -> None:
    payload = _make_grid(
        axis_names=("ParamY", "ParamX"),
        x_levels=(-20, 0, 20),
        y_levels=(-5, 0, 5),
    )
    # Reverse pose list so middle/middle pose is still found by parameter value, not list position.
    payload["poses"] = list(reversed(payload["poses"]))
    report = review_json_bytes(json.dumps(payload).encode("utf-8"))
    assert report["accepted"] is False
    assert report["status"] == "bounded"
    assert report["axis_names"] == ["ParamX", "ParamY"]
    assert report["axis_levels"] == {"ParamX": [-5, 0, 5], "ParamY": [-20, 0, 20]}
