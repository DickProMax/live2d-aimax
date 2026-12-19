from copy import deepcopy
from itertools import product
import json
import math

import pytest

from cubism_private.poses import pose_matrix


def parameter(key, low=-1, default=0, high=1):
    return {"id": key, "min": low, "default": default, "max": high}


def test_three_axis_grid_uses_observed_defaults_and_asymmetric_bounds():
    rows = [
        {"id": "ParamAngleX", "minimum": -31, "maximum": 25, "defaultValue": 2, "value": 10},
        {"id": "ParamAngleY", "minValue": -10, "maxValue": 17, "defaultValue": -1},
        parameter("ParamAngleZ", -8, 1, 11),
    ]
    result = pose_matrix(rows)
    assert result["defaults"] == {"ParamAngleX": 2, "ParamAngleY": -1, "ParamAngleZ": 1}
    assert result["poses"][0] == {"id": "neutral", "parameters": {}}
    assert len(result["poses"]) == 27
    frames = [result["defaults"] | pose["parameters"] for pose in result["poses"]]
    actual = {tuple(frame[row["id"]] for row in rows) for frame in frames}
    assert actual == set(product((-31, 2, 25), (-10, -1, 17), (-8, 1, 11)))


def test_side_turns_cover_expression_reach_and_cloth_risks():
    pairs = [
        "ParamEyeBallX", "ParamEyeBallY", "ParamMouthForm", "ParamBodyAngleX",
        "ParamBodyAngleY", "ParamBodyAngleZ", "ParamAngleY", "ParamAngleZ",
        "ParamBrowLY", "ParamBrowRY", "ParamArmLA", "ParamArmLB", "ParamArmRA", "ParamArmRB",
        "ParamHipX", "ParamLegL", "ParamLegR", "ParamSkirtSwing",
    ]
    rows = [parameter(key) for key in pairs] + [
        parameter("ParamAngleX", -24, 1, 20),
        parameter("ParamEyeLOpen", 0, 1, 1),
        parameter("ParamEyeROpen", 0, 1, 1),
        parameter("ParamMouthOpenY", 0, 0, 1),
        parameter("ParamBreath", 0, 0, 1),
        parameter("ParamShoulderL", 0, 0, 0.8),
        parameter("ParamShoulderR", 0, 0, 0.9),
        parameter("ParamHandL", 0, 0, 1),
        parameter("ParamHandR", 0, 0, 1),
    ]
    original = deepcopy(rows)
    result = pose_matrix(rows)
    assert rows == original
    assert not result["missing"] and not result["missing_optional"]
    frames = [result["defaults"] | pose["parameters"] for pose in result["poses"]]
    assert len(frames) == len({frozenset(frame.items()) for frame in frames})
    assert len(frames) == len({pose["id"] for pose in result["poses"]})
    for pose in result["poses"]:
        assert all(value != result["defaults"][key] for key, value in pose["parameters"].items())
    for row in rows:
        for limit in ("min", "max"):
            assert (result["defaults"] | {row["id"]: row[limit]}) in frames
        assert all(row["min"] <= frame[row["id"]] <= row["max"] for frame in frames)
    for turn in (-24, 20):
        side = [frame for frame in frames if frame["ParamAngleX"] == turn]
        assert any(f["ParamEyeLOpen"] == f["ParamEyeROpen"] == 0 and f["ParamMouthOpenY"] == 1 for f in side)
        assert any(f["ParamEyeBallX"] == -1 and f["ParamEyeBallY"] == 1 for f in side)
        assert any(f["ParamShoulderL"] == 0.8 and f["ParamShoulderR"] == 0.9
                   and f["ParamBodyAngleX"] == -1 for f in side)
        for arm in ("L", "R"):
            assert any(f[f"ParamArm{arm}A"] == f[f"ParamArm{arm}B"] == f[f"ParamHand{arm}"] == 1
                       for f in side)
        assert any(f["ParamHipX"] == f["ParamLegL"] == 1
                   and f["ParamLegR"] == f["ParamSkirtSwing"] == -1 for f in side)
    json.dumps(result, allow_nan=False)


def test_partial_inventory_reports_gaps_without_inventing_controls():
    rows = [parameter("ParamAngleX"), parameter("CustomRibbon", 0, 0.2, 1)]
    result = pose_matrix(rows)
    assert "ParamAngleX" not in result["missing"]
    assert "ParamEyeLOpen" in result["missing_by_group"]["face"]
    assert "ParamHandR" in result["missing_by_group"]["full_body"]
    assert "ParamSkirtSwing" in result["missing_optional"]
    assert "ParamSkirtSwing" not in result["missing"]
    assert len(result["poses"]) == 5
    assert all(p["parameters"].keys() <= {"ParamAngleX", "CustomRibbon"} for p in result["poses"])
    assert {"CustomRibbon": 0.0} in [p["parameters"] for p in result["poses"]]
    assert pose_matrix([])["defaults"] == {}


def test_many_independent_parameters_do_not_multiply_the_pose_count():
    rows = [parameter("ParamAngleX")] + [parameter(f"Extra{i}") for i in range(1000)]
    result = pose_matrix(rows)
    assert len(result["poses"]) == 1 + 2 * len(rows)
    assert max(len(p["parameters"]) for p in result["poses"]) == 1
    assert result == pose_matrix(rows[::-1])


@pytest.mark.parametrize("rows", [
    [parameter("duplicate"), parameter("duplicate")],
    [parameter(" ")],
    [parameter("angle", 2, 1, -2)],
    [parameter("angle", 1, 1, 1)],
    [parameter("angle", -2, 3, 2)],
    [parameter("angle", -2, -3, 2)],
    [parameter("angle", math.nan, 0, 2)],
    [parameter("angle", -1, math.inf, 2)],
    [parameter("angle", -1, 0, math.inf)],
    [parameter("angle", -1, 0, 10**500)],
    [parameter("angle", -1, True, 2)],
    [parameter("angle", "-1", 0, 2)],
    [{"id": "angle", "min": 0, "max": 1, "value": 0.5}],
    [{**parameter("angle"), "minimum": -10}],
])
def test_rejects_inconsistent_or_unusable_limits(rows):
    with pytest.raises(ValueError):
        pose_matrix(rows)
