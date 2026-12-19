"""Offline geometric preflight tool for 3x3 two-parameter Live2D keyform grids.

Screens bilinear interpolation of a single local mesh coordinate system across
the 4 adjacent rectangular parameter cells using exact Fraction arithmetic and
degree-2 tensor-product Bernstein bounds.

Scope: conditional local bilinear interpolation geometry evidence only. Never
certifies actual Cubism interpolation, world/ancestor warps, visibility,
commercial quality, or user orders.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import heapq
import json
import math
from pathlib import Path
import sys
from typing import Any


DEFAULT_MIN_AREA_RATIO = Fraction(1, 50)  # 0.02
MAX_DEPTH = 5
DEFAULT_MAX_SUBDIVISIONS_PER_PAIR = 128
DEFAULT_MAX_TOTAL_SUBDIVISIONS = 4096
MAX_DECIMAL_EXPONENT = 1000

HONEST_SCOPE: dict[str, Any] = {
    "evidence_only": True,
    "model": "conditional_local_bilinear_interpolation",
    "certifies_cubism_interpolation": False,
    "certifies_world_or_ancestor_warps": False,
    "certifies_visibility": False,
    "certifies_commercial_quality": False,
    "certifies_user_orders": False,
    "statement": (
        "Conditional bilinear interpolation screening in a single local "
        "coordinate system only. Does not certify actual Cubism interpolation, "
        "world/ancestor warps, visibility, commercial quality, or user orders."
    ),
}

Point2D = tuple[Fraction, Fraction]
Controls3x3 = tuple[
    tuple[Fraction, Fraction, Fraction],
    tuple[Fraction, Fraction, Fraction],
    tuple[Fraction, Fraction, Fraction],
]


class InputValidationError(ValueError):
    """Raised when input JSON, schema, topology, or CLI parameters are invalid."""


@dataclass(frozen=True)
class ValidatedGrid:
    mesh_id: str
    rest: tuple[Point2D, ...]
    triangles: tuple[tuple[int, int, int], ...]
    rest_areas: tuple[Fraction, ...]
    axis_names: tuple[str, str]
    axis_levels: tuple[tuple[Fraction, Fraction, Fraction], tuple[Fraction, Fraction, Fraction]]
    # grid_vertices[ix][iy] -> tuple of Point2D matching rest order
    grid_vertices: tuple[tuple[tuple[Point2D, ...], ...], ...]


@dataclass(frozen=True)
class SamplePoint:
    ratio: Fraction
    u: Fraction
    v: Fraction


@dataclass(frozen=True)
class Patch:
    controls: Controls3x3
    min_b: Fraction
    max_b: Fraction
    u0: Fraction
    u1: Fraction
    v0: Fraction
    v1: Fraction
    depth: int


def _fraction_to_number(value: Fraction) -> int | float:
    if value.denominator == 1:
        return int(value.numerator)
    return float(value)


def _fraction_to_str(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _parse_decimal_to_fraction(text: str) -> Fraction:
    cleaned = text.strip()
    if not cleaned:
        raise InputValidationError("Empty numeric value")
    try:
        dec = Decimal(cleaned)
    except InvalidOperation as exc:
        raise InputValidationError(f"Invalid numeric literal: {text!r}") from exc
    if not dec.is_finite():
        raise InputValidationError(f"Non-finite numeric literal: {text!r}")
    if dec != 0 and abs(dec.adjusted()) > MAX_DECIMAL_EXPONENT:
        raise InputValidationError(f"Numeric exponent out of supported range: {text!r}")
    return Fraction(dec)


def _reject_nonfinite(constant: str) -> Any:
    raise InputValidationError(f"Non-finite JSON constant not allowed: {constant!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise InputValidationError(f"Duplicate JSON object key: {key!r}")
        obj[key] = value
    return obj


def _json_loads_exact(raw_text: str) -> Any:
    try:
        return json.loads(
            raw_text,
            parse_float=_parse_decimal_to_fraction,
            parse_constant=_reject_nonfinite,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except InputValidationError:
        raise
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise InputValidationError(f"Invalid JSON input: {exc}") from exc


def _to_exact_fraction(value: Any, label: str) -> Fraction:
    if isinstance(value, bool):
        raise InputValidationError(f"{label} must be a finite number, not bool")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise InputValidationError(f"{label} must be finite")
        if value != 0 and abs(value.adjusted()) > MAX_DECIMAL_EXPONENT:
            raise InputValidationError(f"{label} exponent out of supported range")
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InputValidationError(f"{label} must be finite")
        return _parse_decimal_to_fraction(repr(value))
    raise InputValidationError(f"{label} must be a finite number")


def _parse_vertices(raw_vertices: Any, label: str) -> tuple[Point2D, ...]:
    if not isinstance(raw_vertices, list):
        raise InputValidationError(f"{label} must be a list of [x, y] pairs")
    result: list[Point2D] = []
    for idx, pt in enumerate(raw_vertices):
        if not isinstance(pt, list) or len(pt) != 2:
            raise InputValidationError(f"{label}[{idx}] must be a 2-element [x, y] list")
        x = _to_exact_fraction(pt[0], f"{label}[{idx}][0]")
        y = _to_exact_fraction(pt[1], f"{label}[{idx}][1]")
        result.append((x, y))
    return tuple(result)


def _signed_double_area(p0: Point2D, p1: Point2D, p2: Point2D) -> Fraction:
    return (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])


def _validate_and_normalize(data: Any) -> ValidatedGrid:
    if not isinstance(data, dict):
        raise InputValidationError("Top-level JSON value must be an object")

    mesh_id = data.get("meshId")
    if not isinstance(mesh_id, str) or not mesh_id.strip():
        raise InputValidationError("'meshId' must be a nonempty string")

    if "rest" not in data:
        raise InputValidationError("Missing required field 'rest'")
    rest = _parse_vertices(data["rest"], "rest")
    num_vertices = len(rest)
    if num_vertices < 3:
        raise InputValidationError("'rest' must contain at least 3 vertices")

    raw_triangles = data.get("triangles")
    if not isinstance(raw_triangles, list) or len(raw_triangles) == 0:
        raise InputValidationError("'triangles' must be a nonempty list of index triples")

    triangles: list[tuple[int, int, int]] = []
    rest_areas: list[Fraction] = []
    seen_tri_sets: set[frozenset[int]] = set()
    for t_idx, raw_tri in enumerate(raw_triangles):
        if not isinstance(raw_tri, list) or len(raw_tri) != 3:
            raise InputValidationError(f"triangles[{t_idx}] must be a 3-element list of integers")
        tri_indices: list[int] = []
        for k_idx, elem in enumerate(raw_tri):
            if isinstance(elem, bool) or not isinstance(elem, int):
                raise InputValidationError(
                    f"triangles[{t_idx}][{k_idx}] must be an integer, not {type(elem).__name__}"
                )
            if elem < 0 or elem >= num_vertices:
                raise InputValidationError(
                    f"triangles[{t_idx}][{k_idx}]={elem} is out of vertex range [0, {num_vertices - 1}]"
                )
            tri_indices.append(elem)
        i, j, k = tri_indices
        tri_set = frozenset((i, j, k))
        if len(tri_set) != 3:
            raise InputValidationError(f"triangles[{t_idx}] contains duplicate vertex indices")
        if tri_set in seen_tri_sets:
            raise InputValidationError(f"triangles[{t_idx}] duplicates an existing triangle")
        seen_tri_sets.add(tri_set)

        area = _signed_double_area(rest[i], rest[j], rest[k])
        if area == 0:
            raise InputValidationError(f"triangles[{t_idx}] is degenerate (zero area) in rest pose")
        triangles.append((i, j, k))
        rest_areas.append(area)

    raw_poses = data.get("poses")
    if not isinstance(raw_poses, list) or len(raw_poses) != 9:
        raise InputValidationError("'poses' must be a list of exactly 9 pose objects")

    expected_axis_names: tuple[str, str] | None = None
    pose_map: dict[tuple[Fraction, Fraction], tuple[Point2D, ...]] = {}
    axis0_values: set[Fraction] = set()
    axis1_values: set[Fraction] = set()

    for p_idx, pose in enumerate(raw_poses):
        if not isinstance(pose, dict):
            raise InputValidationError(f"poses[{p_idx}] must be an object")
        params = pose.get("parameters")
        if not isinstance(params, dict) or len(params) != 2:
            raise InputValidationError(
                f"poses[{p_idx}].parameters must be an object with exactly 2 axes"
            )
        for key in params:
            if not isinstance(key, str) or not key.strip():
                raise InputValidationError(f"poses[{p_idx}].parameters has an invalid axis name")
        sorted_names = tuple(sorted(params.keys()))
        if expected_axis_names is None:
            expected_axis_names = (sorted_names[0], sorted_names[1])
        elif sorted_names != expected_axis_names:
            raise InputValidationError(
                f"poses[{p_idx}].parameters axes {sorted_names} do not match {expected_axis_names}"
            )

        val0 = _to_exact_fraction(
            params[expected_axis_names[0]],
            f"poses[{p_idx}].parameters[{expected_axis_names[0]!r}]",
        )
        val1 = _to_exact_fraction(
            params[expected_axis_names[1]],
            f"poses[{p_idx}].parameters[{expected_axis_names[1]!r}]",
        )
        coord = (val0, val1)
        if coord in pose_map:
            raise InputValidationError(
                f"Duplicate pose parameter combination at poses[{p_idx}]: {coord}"
            )

        if "vertices" not in pose:
            raise InputValidationError(f"poses[{p_idx}] missing required field 'vertices'")
        verts = _parse_vertices(pose["vertices"], f"poses[{p_idx}].vertices")
        if len(verts) != num_vertices:
            raise InputValidationError(
                f"poses[{p_idx}].vertices length {len(verts)} does not match rest length {num_vertices}"
            )

        pose_map[coord] = verts
        axis0_values.add(val0)
        axis1_values.add(val1)

    assert expected_axis_names is not None
    if len(axis0_values) != 3 or len(axis1_values) != 3:
        raise InputValidationError(
            "Each parameter axis must have exactly 3 distinct finite values across the 9 poses"
        )

    levels0 = tuple(sorted(axis0_values))
    levels1 = tuple(sorted(axis1_values))
    expected_coords = {(x, y) for x in levels0 for y in levels1}
    if set(pose_map.keys()) != expected_coords:
        raise InputValidationError("Poses must cover all 9 combinations of the 3x3 parameter grid exactly once")

    mid_coord = (levels0[1], levels1[1])
    if pose_map[mid_coord] != rest:
        raise InputValidationError("Middle/middle pose vertices must exactly match 'rest' vertices")

    grid_vertices = tuple(
        tuple(pose_map[(levels0[ix], levels1[iy])] for iy in range(3))
        for ix in range(3)
    )

    return ValidatedGrid(
        mesh_id=mesh_id,
        rest=rest,
        triangles=tuple(triangles),
        rest_areas=tuple(rest_areas),
        axis_names=expected_axis_names,
        axis_levels=(
            (levels0[0], levels0[1], levels0[2]),
            (levels1[0], levels1[1], levels1[2]),
        ),
        grid_vertices=grid_vertices,
    )


def _bernstein_1d(f0: Fraction, fhalf: Fraction, f1: Fraction) -> tuple[Fraction, Fraction, Fraction]:
    b0 = f0
    b2 = f1
    b1 = 2 * fhalf - (b0 + b2) / 2
    return b0, b1, b2


def _split_1d(
    b0: Fraction, b1: Fraction, b2: Fraction
) -> tuple[tuple[Fraction, Fraction, Fraction], tuple[Fraction, Fraction, Fraction]]:
    l1 = (b0 + b1) / 2
    r1 = (b1 + b2) / 2
    mid = (l1 + r1) / 2
    return (b0, l1, mid), (mid, r1, b2)


def _controls_min_max(controls: Controls3x3) -> tuple[Fraction, Fraction]:
    flat = (
        controls[0][0], controls[0][1], controls[0][2],
        controls[1][0], controls[1][1], controls[1][2],
        controls[2][0], controls[2][1], controls[2][2],
    )
    return min(flat), max(flat)


def _make_patch(
    controls: Controls3x3,
    u0: Fraction,
    u1: Fraction,
    v0: Fraction,
    v1: Fraction,
    depth: int,
) -> Patch:
    min_b, max_b = _controls_min_max(controls)
    return Patch(
        controls=controls,
        min_b=min_b,
        max_b=max_b,
        u0=u0,
        u1=u1,
        v0=v0,
        v1=v1,
        depth=depth,
    )


def _subdivide_patch(patch: Patch) -> tuple[Patch, Patch, Patch, Patch]:
    b = patch.controls
    left_cols: list[tuple[Fraction, Fraction, Fraction]] = []
    right_cols: list[tuple[Fraction, Fraction, Fraction]] = []
    for c in range(3):
        l_col, r_col = _split_1d(b[0][c], b[1][c], b[2][c])
        left_cols.append(l_col)
        right_cols.append(r_col)

    q00_rows: list[tuple[Fraction, Fraction, Fraction]] = []
    q01_rows: list[tuple[Fraction, Fraction, Fraction]] = []
    q10_rows: list[tuple[Fraction, Fraction, Fraction]] = []
    q11_rows: list[tuple[Fraction, Fraction, Fraction]] = []
    for a in range(3):
        l_bot, l_top = _split_1d(left_cols[0][a], left_cols[1][a], left_cols[2][a])
        r_bot, r_top = _split_1d(right_cols[0][a], right_cols[1][a], right_cols[2][a])
        q00_rows.append(l_bot)
        q01_rows.append(l_top)
        q10_rows.append(r_bot)
        q11_rows.append(r_top)

    um = (patch.u0 + patch.u1) / 2
    vm = (patch.v0 + patch.v1) / 2
    next_depth = patch.depth + 1

    p00 = _make_patch((q00_rows[0], q00_rows[1], q00_rows[2]), patch.u0, um, patch.v0, vm, next_depth)
    p10 = _make_patch((q10_rows[0], q10_rows[1], q10_rows[2]), um, patch.u1, patch.v0, vm, next_depth)
    p01 = _make_patch((q01_rows[0], q01_rows[1], q01_rows[2]), patch.u0, um, vm, patch.v1, next_depth)
    p11 = _make_patch((q11_rows[0], q11_rows[1], q11_rows[2]), um, patch.u1, vm, patch.v1, next_depth)
    return p00, p10, p01, p11


def _patch_midpoint_samples(patch: Patch) -> tuple[SamplePoint, ...]:
    """Evaluate exact ratio at the 4 edge midpoints and center of a patch."""
    b = patch.controls
    um = (patch.u0 + patch.u1) / 2
    vm = (patch.v0 + patch.v1) / 2

    f_um_v0 = (b[0][0] + 2 * b[1][0] + b[2][0]) / 4
    f_um_v1 = (b[0][2] + 2 * b[1][2] + b[2][2]) / 4
    f_u0_vm = (b[0][0] + 2 * b[0][1] + b[0][2]) / 4
    f_u1_vm = (b[2][0] + 2 * b[2][1] + b[2][2]) / 4
    f_um_vm = (
        (b[0][0] + 2 * b[0][1] + b[0][2])
        + 2 * (b[1][0] + 2 * b[1][1] + b[1][2])
        + (b[2][0] + 2 * b[2][1] + b[2][2])
    ) / 16

    return (
        SamplePoint(f_um_v0, um, patch.v0),
        SamplePoint(f_um_v1, um, patch.v1),
        SamplePoint(f_u0_vm, patch.u0, vm),
        SamplePoint(f_u1_vm, patch.u1, vm),
        SamplePoint(f_um_vm, um, vm),
    )


def _interp_point_grid(
    p00: Point2D, p10: Point2D, p01: Point2D, p11: Point2D
) -> tuple[tuple[Point2D, Point2D, Point2D], ...]:
    """Return bilinearly interpolated point values on {0, 1/2, 1}^2."""
    mid_u_0 = ((p00[0] + p10[0]) / 2, (p00[1] + p10[1]) / 2)
    mid_u_1 = ((p01[0] + p11[0]) / 2, (p01[1] + p11[1]) / 2)
    mid_0_v = ((p00[0] + p01[0]) / 2, (p00[1] + p01[1]) / 2)
    mid_1_v = ((p10[0] + p11[0]) / 2, (p10[1] + p11[1]) / 2)
    center = ((mid_u_0[0] + mid_u_1[0]) / 2, (mid_u_0[1] + mid_u_1[1]) / 2)
    return (
        (p00, mid_0_v, p01),
        (mid_u_0, center, mid_u_1),
        (p10, mid_1_v, p11),
    )


def _build_root_patch_and_samples(
    v00: tuple[Point2D, ...],
    v10: tuple[Point2D, ...],
    v01: tuple[Point2D, ...],
    v11: tuple[Point2D, ...],
    tri: tuple[int, int, int],
    rest_area: Fraction,
) -> tuple[Patch, list[SamplePoint]]:
    i, j, k = tri
    gi = _interp_point_grid(v00[i], v10[i], v01[i], v11[i])
    gj = _interp_point_grid(v00[j], v10[j], v01[j], v11[j])
    gk = _interp_point_grid(v00[k], v10[k], v01[k], v11[k])

    coords = (Fraction(0), Fraction(1, 2), Fraction(1))
    f_vals: list[list[Fraction]] = [[Fraction(0)] * 3 for _ in range(3)]
    samples: list[SamplePoint] = []
    for a in range(3):
        for c in range(3):
            ratio = _signed_double_area(gi[a][c], gj[a][c], gk[a][c]) / rest_area
            f_vals[a][c] = ratio
            samples.append(SamplePoint(ratio, coords[a], coords[c]))

    g_cols: list[tuple[Fraction, Fraction, Fraction]] = [
        _bernstein_1d(f_vals[0][c], f_vals[1][c], f_vals[2][c]) for c in range(3)
    ]
    b_rows: list[tuple[Fraction, Fraction, Fraction]] = [
        _bernstein_1d(g_cols[0][a], g_cols[1][a], g_cols[2][a]) for a in range(3)
    ]
    controls: Controls3x3 = (b_rows[0], b_rows[1], b_rows[2])
    root = _make_patch(
        controls,
        Fraction(0),
        Fraction(1),
        Fraction(0),
        Fraction(1),
        0,
    )
    return root, samples


@dataclass
class PairResult:
    status: str  # "bounded", "violation", "unresolved"
    lower_bound: Fraction
    upper_bound: Fraction
    tightest_sample: SamplePoint
    violation_witness: SamplePoint | None
    unresolved_reason: str | None
    subdivisions_used: int
    work_cap_hit: bool


def _screen_pair(
    v00: tuple[Point2D, ...],
    v10: tuple[Point2D, ...],
    v01: tuple[Point2D, ...],
    v11: tuple[Point2D, ...],
    tri: tuple[int, int, int],
    rest_area: Fraction,
    threshold: Fraction,
    max_depth: int,
    max_subdivisions_per_pair: int,
    remaining_total_budget: int,
) -> PairResult:
    root, root_samples = _build_root_patch_and_samples(v00, v10, v01, v11, tri, rest_area)
    tightest = min(root_samples, key=lambda s: s.ratio)

    if tightest.ratio < threshold:
        return PairResult(
            status="violation",
            lower_bound=root.min_b,
            upper_bound=root.max_b,
            tightest_sample=tightest,
            violation_witness=tightest,
            unresolved_reason=None,
            subdivisions_used=0,
            work_cap_hit=False,
        )

    if root.min_b >= threshold:
        return PairResult(
            status="bounded",
            lower_bound=root.min_b,
            upper_bound=root.max_b,
            tightest_sample=tightest,
            violation_witness=None,
            unresolved_reason=None,
            subdivisions_used=0,
            work_cap_hit=False,
        )

    if max_depth <= 0:
        return PairResult(
            status="unresolved",
            lower_bound=root.min_b,
            upper_bound=root.max_b,
            tightest_sample=tightest,
            violation_witness=None,
            unresolved_reason="max_depth",
            subdivisions_used=0,
            work_cap_hit=False,
        )

    pair_budget = min(max_subdivisions_per_pair, remaining_total_budget)
    heap: list[tuple[Fraction, int, int, Patch]] = []
    seq = 0
    heapq.heappush(heap, (root.min_b, root.depth, seq, root))
    seq += 1

    finished_lower: Fraction | None = None
    finished_upper: Fraction | None = None
    has_max_depth_leaf = False
    subdivisions_used = 0
    work_cap_hit = False

    def _record_finished(patch: Patch) -> None:
        nonlocal finished_lower, finished_upper
        if finished_lower is None or patch.min_b < finished_lower:
            finished_lower = patch.min_b
        if finished_upper is None or patch.max_b > finished_upper:
            finished_upper = patch.max_b

    while heap:
        if subdivisions_used >= pair_budget:
            work_cap_hit = True
            break

        _, _, _, current = heapq.heappop(heap)
        children = _subdivide_patch(current)
        subdivisions_used += 1

        # Sample the 5 newly introduced midpoint/center points on each child.
        violation_in_step: SamplePoint | None = None
        for child in children:
            for sample in _patch_midpoint_samples(child):
                if sample.ratio < tightest.ratio:
                    tightest = sample
                if sample.ratio < threshold:
                    if violation_in_step is None or sample.ratio < violation_in_step.ratio:
                        violation_in_step = sample

        if violation_in_step is not None:
            for child in children:
                _record_finished(child)
            for _, _, _, pending in heap:
                _record_finished(pending)
            assert finished_lower is not None and finished_upper is not None
            return PairResult(
                status="violation",
                lower_bound=finished_lower,
                upper_bound=finished_upper,
                tightest_sample=tightest,
                violation_witness=violation_in_step,
                unresolved_reason=None,
                subdivisions_used=subdivisions_used,
                work_cap_hit=False,
            )

        for child in children:
            if child.min_b >= threshold:
                _record_finished(child)
            elif child.depth >= max_depth:
                has_max_depth_leaf = True
                _record_finished(child)
            else:
                heapq.heappush(heap, (child.min_b, child.depth, seq, child))
                seq += 1

    for _, _, _, pending in heap:
        _record_finished(pending)

    assert finished_lower is not None and finished_upper is not None
    if work_cap_hit:
        return PairResult(
            status="unresolved",
            lower_bound=finished_lower,
            upper_bound=finished_upper,
            tightest_sample=tightest,
            violation_witness=None,
            unresolved_reason="work_cap",
            subdivisions_used=subdivisions_used,
            work_cap_hit=True,
        )
    if has_max_depth_leaf:
        return PairResult(
            status="unresolved",
            lower_bound=finished_lower,
            upper_bound=finished_upper,
            tightest_sample=tightest,
            violation_witness=None,
            unresolved_reason="max_depth",
            subdivisions_used=subdivisions_used,
            work_cap_hit=False,
        )
    return PairResult(
        status="bounded",
        lower_bound=finished_lower,
        upper_bound=finished_upper,
        tightest_sample=tightest,
        violation_witness=None,
        unresolved_reason=None,
        subdivisions_used=subdivisions_used,
        work_cap_hit=False,
    )


def _map_cell_params(
    grid: ValidatedGrid,
    ix: int,
    iy: int,
    u: Fraction,
    v: Fraction,
) -> tuple[dict[str, int | float], dict[str, str]]:
    x0, x1 = grid.axis_levels[0][ix], grid.axis_levels[0][ix + 1]
    y0, y1 = grid.axis_levels[1][iy], grid.axis_levels[1][iy + 1]
    p0 = x0 + u * (x1 - x0)
    p1 = y0 + v * (y1 - y0)
    a0, a1 = grid.axis_names
    return (
        {a0: _fraction_to_number(p0), a1: _fraction_to_number(p1)},
        {a0: _fraction_to_str(p0), a1: _fraction_to_str(p1)},
    )


def review_mesh(
    data: Any,
    *,
    min_area_ratio: Fraction = DEFAULT_MIN_AREA_RATIO,
    input_sha256: str | None = None,
    max_depth: int = MAX_DEPTH,
    max_subdivisions_per_pair: int = DEFAULT_MAX_SUBDIVISIONS_PER_PAIR,
    max_total_subdivisions: int = DEFAULT_MAX_TOTAL_SUBDIVISIONS,
) -> dict[str, Any]:
    """Validate and screen a 3x3 mesh keyform grid dict."""
    threshold = _to_exact_fraction(min_area_ratio, "min_area_ratio")
    if threshold <= 0:
        raise InputValidationError("min_area_ratio must be strictly positive")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise InputValidationError("max_depth must be a non-negative integer")
    if (
        isinstance(max_subdivisions_per_pair, bool)
        or not isinstance(max_subdivisions_per_pair, int)
        or max_subdivisions_per_pair < 0
    ):
        raise InputValidationError("max_subdivisions_per_pair must be a non-negative integer")
    if (
        isinstance(max_total_subdivisions, bool)
        or not isinstance(max_total_subdivisions, int)
        or max_total_subdivisions < 0
    ):
        raise InputValidationError("max_total_subdivisions must be a non-negative integer")

    grid = _validate_and_normalize(data)

    if input_sha256 is None:
        canonical = json.dumps(
            data,
            sort_keys=True,
            default=_fraction_to_str,
            separators=(",", ":"),
        ).encode("utf-8")
        input_sha256 = hashlib.sha256(canonical).hexdigest()

    cells = ((0, 0), (1, 0), (0, 1), (1, 1))
    status_counts = {"bounded": 0, "violation": 0, "unresolved": 0}
    violations: list[dict[str, Any]] = []
    unresolved_entries: list[dict[str, Any]] = []

    agg_lower: Fraction | None = None
    agg_upper: Fraction | None = None
    agg_tightest: tuple[SamplePoint, int, int, int, int] | None = None  # (sample, tri_idx, cell_idx, ix, iy)

    total_subdivisions_used = 0
    any_work_cap_hit = False

    for cell_idx, (ix, iy) in enumerate(cells):
        v00 = grid.grid_vertices[ix][iy]
        v10 = grid.grid_vertices[ix + 1][iy]
        v01 = grid.grid_vertices[ix][iy + 1]
        v11 = grid.grid_vertices[ix + 1][iy + 1]

        for tri_idx, tri in enumerate(grid.triangles):
            remaining_budget = max(0, max_total_subdivisions - total_subdivisions_used)
            pair_res = _screen_pair(
                v00,
                v10,
                v01,
                v11,
                tri,
                grid.rest_areas[tri_idx],
                threshold,
                max_depth,
                max_subdivisions_per_pair,
                remaining_budget,
            )
            total_subdivisions_used += pair_res.subdivisions_used
            if pair_res.work_cap_hit:
                any_work_cap_hit = True

            status_counts[pair_res.status] += 1

            if agg_lower is None or pair_res.lower_bound < agg_lower:
                agg_lower = pair_res.lower_bound
            if agg_upper is None or pair_res.upper_bound > agg_upper:
                agg_upper = pair_res.upper_bound
            if agg_tightest is None or pair_res.tightest_sample.ratio < agg_tightest[0].ratio:
                agg_tightest = (pair_res.tightest_sample, tri_idx, cell_idx, ix, iy)

            if pair_res.status == "violation":
                assert pair_res.violation_witness is not None
                w = pair_res.violation_witness
                w_params, w_params_exact = _map_cell_params(grid, ix, iy, w.u, w.v)
                violations.append(
                    {
                        "triangle_index": tri_idx,
                        "cell_index": cell_idx,
                        "ratio": _fraction_to_number(w.ratio),
                        "ratio_exact": _fraction_to_str(w.ratio),
                        "parameters": w_params,
                        "parameters_exact": w_params_exact,
                    }
                )
            elif pair_res.status == "unresolved":
                unresolved_entries.append(
                    {
                        "triangle_index": tri_idx,
                        "cell_index": cell_idx,
                        "reason": pair_res.unresolved_reason,
                        "conservative_lower_ratio": _fraction_to_number(pair_res.lower_bound),
                        "conservative_lower_ratio_exact": _fraction_to_str(pair_res.lower_bound),
                        "tightest_observed_ratio": _fraction_to_number(pair_res.tightest_sample.ratio),
                        "tightest_observed_ratio_exact": _fraction_to_str(pair_res.tightest_sample.ratio),
                    }
                )

    assert agg_lower is not None and agg_upper is not None and agg_tightest is not None

    if status_counts["violation"] > 0:
        overall_status = "violation"
    elif status_counts["unresolved"] > 0:
        overall_status = "unresolved"
    else:
        overall_status = "bounded"

    t_sample, t_tri_idx, t_cell_idx, t_ix, t_iy = agg_tightest
    t_params, t_params_exact = _map_cell_params(grid, t_ix, t_iy, t_sample.u, t_sample.v)

    a0, a1 = grid.axis_names
    return {
        "accepted": False,
        "status": overall_status,
        "scope": HONEST_SCOPE,
        "input_sha256": input_sha256,
        "mesh_id": grid.mesh_id,
        "axis_names": [a0, a1],
        "axis_levels": {
            a0: [_fraction_to_number(v) for v in grid.axis_levels[0]],
            a1: [_fraction_to_number(v) for v in grid.axis_levels[1]],
        },
        "axis_levels_exact": {
            a0: [_fraction_to_str(v) for v in grid.axis_levels[0]],
            a1: [_fraction_to_str(v) for v in grid.axis_levels[1]],
        },
        "counts": {
            "triangles": len(grid.triangles),
            "cells": len(cells),
            "pairs": len(cells) * len(grid.triangles),
        },
        "threshold": _fraction_to_number(threshold),
        "threshold_exact": _fraction_to_str(threshold),
        "status_counts": status_counts,
        "limits": {
            "max_depth": max_depth,
            "max_subdivisions_per_pair": max_subdivisions_per_pair,
            "max_total_subdivisions": max_total_subdivisions,
            "total_subdivisions_used": total_subdivisions_used,
            "work_cap_hit": any_work_cap_hit,
        },
        "conservative_bounds": {
            "lower_ratio": _fraction_to_number(agg_lower),
            "lower_ratio_exact": _fraction_to_str(agg_lower),
            "upper_ratio": _fraction_to_number(agg_upper),
            "upper_ratio_exact": _fraction_to_str(agg_upper),
            "note": "Conservative Bernstein hull bounds over all triangles and cells; distinct from sampled values.",
        },
        "tightest_observed": {
            "ratio": _fraction_to_number(t_sample.ratio),
            "ratio_exact": _fraction_to_str(t_sample.ratio),
            "triangle_index": t_tri_idx,
            "cell_index": t_cell_idx,
            "parameters": t_params,
            "parameters_exact": t_params_exact,
            "note": "Minimum ratio among actually evaluated sample points; not a global lower bound.",
        },
        "violations": violations,
        "unresolved": unresolved_entries,
    }


def review_json_bytes(
    raw_bytes: bytes,
    *,
    min_area_ratio: Fraction = DEFAULT_MIN_AREA_RATIO,
    max_depth: int = MAX_DEPTH,
    max_subdivisions_per_pair: int = DEFAULT_MAX_SUBDIVISIONS_PER_PAIR,
    max_total_subdivisions: int = DEFAULT_MAX_TOTAL_SUBDIVISIONS,
) -> dict[str, Any]:
    input_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InputValidationError(f"Input file is not valid UTF-8: {exc}") from exc
    data = _json_loads_exact(raw_text)
    return review_mesh(
        data,
        min_area_ratio=min_area_ratio,
        input_sha256=input_sha256,
        max_depth=max_depth,
        max_subdivisions_per_pair=max_subdivisions_per_pair,
        max_total_subdivisions=max_total_subdivisions,
    )


def review_file(
    path: str | Path,
    *,
    min_area_ratio: Fraction = DEFAULT_MIN_AREA_RATIO,
    max_depth: int = MAX_DEPTH,
    max_subdivisions_per_pair: int = DEFAULT_MAX_SUBDIVISIONS_PER_PAIR,
    max_total_subdivisions: int = DEFAULT_MAX_TOTAL_SUBDIVISIONS,
) -> dict[str, Any]:
    file_path = Path(path)
    try:
        raw_bytes = file_path.read_bytes()
    except OSError as exc:
        raise InputValidationError(f"Unable to read input file {path!r}: {exc}") from exc
    return review_json_bytes(
        raw_bytes,
        min_area_ratio=min_area_ratio,
        max_depth=max_depth,
        max_subdivisions_per_pair=max_subdivisions_per_pair,
        max_total_subdivisions=max_total_subdivisions,
    )


class _StrictArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise InputValidationError(message)


def _build_parser() -> argparse.ArgumentParser:
    parser = _StrictArgumentParser(
        prog="python -m cell_review",
        description="Offline bilinear cell fold screening for a 3x3 Live2D keyform grid.",
    )
    parser.add_argument("input_path", help="Path to input JSON file")
    parser.add_argument(
        "--min-area-ratio",
        default="0.02",
        help="Positive minimum signed area ratio threshold (default: 0.02)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    raw_sha256: str | None = None
    try:
        args = parser.parse_args(argv)
        threshold = _parse_decimal_to_fraction(args.min_area_ratio)
        if threshold <= 0:
            raise InputValidationError("--min-area-ratio must be strictly positive")

        file_path = Path(args.input_path)
        try:
            raw_bytes = file_path.read_bytes()
        except OSError as exc:
            raise InputValidationError(f"Unable to read input file {args.input_path!r}: {exc}") from exc
        raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        report = review_json_bytes(raw_bytes, min_area_ratio=threshold)
    except InputValidationError as exc:
        error_report: dict[str, Any] = {
            "accepted": False,
            "status": "invalid_input",
            "scope": HONEST_SCOPE,
            "error": str(exc),
        }
        if raw_sha256 is not None:
            error_report["input_sha256"] = raw_sha256
        sys.stdout.write(json.dumps(error_report, indent=2) + "\n")
        return 2

    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0 if report["status"] == "bounded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
