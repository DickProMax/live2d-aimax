"""Build a sparse set of Cubism poses for inspecting movement and occlusion."""

import math
from collections.abc import Iterator
from itertools import product


HEAD = ("ParamAngleX", "ParamAngleY", "ParamAngleZ")
GAZE = ("ParamEyeBallX", "ParamEyeBallY")
LIDS = ("ParamEyeLOpen", "ParamEyeROpen")
MOUTH = ("ParamMouthOpenY", "ParamMouthForm")
BODY = ("ParamBodyAngleX", "ParamBodyAngleY", "ParamBodyAngleZ")
LEFT_ARM = ("ParamArmLA", "ParamArmLB", "ParamHandL")
RIGHT_ARM = ("ParamArmRA", "ParamArmRB", "ParamHandR")
CORE = {
    "face": (*HEAD, *GAZE, *LIDS, *MOUTH, "ParamBrowLY", "ParamBrowRY"),
    "full_body": (*BODY, "ParamBreath", *LEFT_ARM, *RIGHT_ARM),
}
# Project-specific candidates are reported separately from the streaming controls.
OPTIONAL = ("ParamHipX", "ParamLegL", "ParamLegR", "ParamSkirtSwing")


def _number(row: dict, *aliases: str) -> float:
    values = [row[key] for key in aliases if key in row]
    if not values or any(type(value) not in (float, int) for value in values):
        raise ValueError(f"{row['id']} requires a numeric {aliases[0]}.")
    if any(value != values[0] for value in values):
        raise ValueError(f"Conflicting {aliases[0]} values for {row['id']}.")
    try:
        number = float(values[0])
    except OverflowError as exc:
        raise ValueError(f"Out-of-range {aliases[0]} for {row['id']}.") from exc
    if not math.isfinite(number):
        raise ValueError(f"Nonfinite {aliases[0]} for {row['id']}.")
    return number


def _levels(parameters: list[dict]) -> dict[str, tuple[float, float, float]]:
    if not isinstance(parameters, list):
        raise ValueError("Expected the parameter list from inspect_model().")
    levels = {}
    for row in parameters:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError("Each Cubism parameter requires a nonempty ID.")
        key = row["id"]
        if key in levels:
            raise ValueError(f"Duplicate Cubism parameter {key}.")
        low = _number(row, "min", "minimum", "minValue", "minimumValue")
        high = _number(row, "max", "maximum", "maxValue", "maximumValue")
        default = _number(row, "default", "defaultValue")
        if low >= high or not low <= default <= high:
            raise ValueError(f"Invalid range or default for {key}.")
        levels[key] = low, default, high
    return levels


def _interactions(
    levels: dict[str, tuple[float, float, float]],
) -> Iterator[tuple[str, dict[str, float]]]:
    """Exercise occlusion-prone combinations without a full-body Cartesian product."""
    def extreme(keys: tuple[str, ...], index: int) -> dict[str, float]:
        return {key: levels[key][index] for key in keys if key in levels}

    shoulders = tuple(sorted(key for key in levels if key.startswith("ParamShoulder")))
    raised = extreme(shoulders, 2)
    blink = extreme(LIDS, 0)
    speaking = extreme(("ParamMouthOpenY",), 2)
    yield "blink", blink
    yield "blink_speak", {**blink, **speaking}
    yield "shoulders", raised
    yield "both_arms", {**raised, **extreme((*LEFT_ARM, *RIGHT_ARM), 2)}
    for direction, index, opposite in (("min", 0, 2), ("max", 2, 0)):
        body = extreme(("ParamBodyAngleX",), index)
        yield f"body_shoulders_{direction}", {**body, **raised}
        yield f"speak_{direction}", {**speaking, **extreme(("ParamMouthForm",), index)}
        for vertical, y_index in (("down", 0), ("up", 2)):
            yield f"gaze_{direction}_{vertical}", {
                **extreme(("ParamEyeBallX",), index),
                **extreme(("ParamEyeBallY",), y_index),
            }

        # Test each hand against the sleeve and shoulder, then both arms crossing.
        for side, arm in (("L", LEFT_ARM), ("R", RIGHT_ARM)):
            reach = extreme(arm, index)
            yield f"arm_{side}_{direction}", reach
            yield f"hand_{side}_{direction}", {
                **reach, **extreme((arm[2],), opposite), **extreme((f"ParamShoulder{side}",), 2),
            }
        yield f"counter_reach_{direction}", {
            **body, **extreme(LEFT_ARM, index), **extreme(RIGHT_ARM, opposite),
        }

        # Opposing steps and cloth swing expose gaps at the hip and hem.
        stride = {
            **extreme(("ParamHipX", "ParamLegL"), index),
            **extreme(("ParamLegR",), opposite),
        }
        cloth = extreme(("ParamSkirtSwing",), opposite)
        yield f"stride_{direction}", {**stride, **cloth}
        yield f"twist_{direction}", {**stride, **cloth, **extreme(("ParamBodyAngleX",), opposite)}
        yield f"hem_{direction}", {
            **body, **extreme(("ParamBodyAngleY", "ParamLegL", "ParamLegR"), index), **cloth,
        }


def pose_matrix(parameters: list[dict]) -> dict:
    """Return absolute parameter overrides. Reset to defaults before each pose.

    Only the three head angles are crossed exhaustively. Other axes get individual
    extremes and selected side-view checks, so the pose count grows linearly.
    """
    levels = _levels(parameters)
    defaults = {key: values[1] for key, values in levels.items()}
    poses = []
    seen = set()

    def add(label: str, changes: dict[str, float]) -> None:
        overrides = {key: value for key, value in changes.items() if value != defaults[key]}
        signature = frozenset(overrides.items())
        if signature not in seen:
            seen.add(signature)
            poses.append({"id": label, "parameters": overrides})

    add("neutral", {})
    head = [key for key in HEAD if key in levels]
    for index, values in enumerate(product(*(levels[key] for key in head))):
        add(f"head_{index:02d}", dict(zip(head, values)))

    for index, key in enumerate(sorted(levels)):
        low, _, high = levels[key]
        add(f"axis_{index:04d}_min", {key: low})
        add(f"axis_{index:04d}_max", {key: high})

    views = {"front": {}}
    yaw = "ParamAngleX"
    if yaw in levels:
        coupled = (*GAZE, *LIDS, *MOUTH, *CORE["full_body"], *OPTIONAL)
        for side, turn in (("min", levels[yaw][0]), ("max", levels[yaw][2])):
            views[f"turn_{side}"] = {yaw: turn}
            for index, key in enumerate(sorted(levels)):
                if key in coupled or key.startswith("ParamShoulder"):
                    low, _, high = levels[key]
                    add(f"turn_{side}_{index}_min", {yaw: turn, key: low})
                    add(f"turn_{side}_{index}_max", {yaw: turn, key: high})
    for label, changes in _interactions(levels):
        for view, base in views.items():
            add(f"{view}_{label}", {**base, **changes})

    missing = {group: [key for key in keys if key not in levels] for group, keys in CORE.items()}
    return {
        "defaults": defaults,
        "poses": poses,
        "missing": [key for keys in missing.values() for key in keys],
        "missing_by_group": missing,
        "missing_optional": [key for key in OPTIONAL if key not in levels],
    }
