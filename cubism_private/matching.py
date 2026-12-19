"""Read-only correspondence between a Link layer manifest and a Cubism inspection."""

from collections import Counter, defaultdict
from pathlib import PureWindowsPath


def _text(value: object) -> str | None:
    # Check for blanks without changing a significant space in a name or ID.
    return value if isinstance(value, str) and value.strip() else None


def _layer_path(layer: dict) -> PureWindowsPath:
    if not isinstance(layer, dict) or not _text(layer.get("name")):
        raise ValueError("Each Link layer needs a nonempty name.")
    groups = layer.get("groups")
    if not isinstance(groups, list) or not all(isinstance(group, str) for group in groups):
        raise ValueError("Layer groups must be a list of names.")
    if not isinstance(layer.get("visible"), bool):
        raise ValueError("Layer visibility must be a boolean.")
    mesh = _text(layer.get("mesh"))
    if not mesh or ":" in mesh or "\x00" in mesh:
        raise ValueError("Each layer needs a relative mesh path.")
    path = PureWindowsPath(mesh)
    if path.anchor or ".." in path.parts or not path.name:
        raise ValueError("Mesh paths must stay inside the Link project.")
    return path


def match_layers(layers: list[dict], model: dict) -> dict:
    """Match every layer, including hidden layers, by unique exact name.

    The editor's flattened inventory has no group paths. A duplicate name on
    either side cannot be resolved by group, visibility or traversal order.
    The adapter still verifies the live document and snapshot before each write.
    """
    if not isinstance(layers, list) or not isinstance(model, dict):
        raise ValueError("Expected a list of Link layers and a Cubism inspection.")
    meshes = model.get("meshes")
    if not isinstance(meshes, list) or not all(isinstance(row, dict) for row in meshes):
        raise ValueError("Expected the mesh list from inspect_model().")

    paths = [_layer_path(layer) for layer in layers]
    path_counts = Counter(paths)
    name_counts = Counter(layer["name"] for layer in layers)
    candidates = defaultdict(list)
    id_counts = Counter()
    extra = []
    for row in meshes:
        name = _text(row.get("name"))
        mesh_id = _text(row.get("id"))
        id_counts[mesh_id] += 1
        if name in name_counts:
            candidates[name].append(mesh_id)
        else:
            extra.append({"name": name, "mesh_id": mesh_id})

    matched, missing, ambiguous = [], [], []
    for layer, path in zip(layers, paths):
        name = layer["name"]
        entry = {"name": name, "mesh": layer["mesh"]}
        ids = candidates[name]
        if name_counts[name] > 1:
            reason = "duplicate_layer_name"
        elif path_counts[path] > 1:
            reason = "duplicate_mesh_path"
        elif not ids:
            missing.append(entry)
            continue
        elif len(ids) > 1:
            reason = "duplicate_editor_name"
        elif ids[0] is None:
            reason = "missing_mesh_id"
        elif id_counts[ids[0]] > 1:
            reason = "duplicate_mesh_id"
        else:
            matched.append({**entry, "mesh_id": ids[0]})
            continue
        ambiguous.append({**entry, "reason": reason, "mesh_ids": ids})

    # These are the document and authoring identities checked in PrivateCubism._owned.
    state = model.get("state") or {}
    active = state.get("activeDocument") or {}
    project = state.get("project") or {}
    history = state.get("authoringState") or {}
    document_id = _text(active.get("documentId"))
    model_id = _text(active.get("modelId"))
    managed = model.get("managed") is True
    issues = []
    if not managed:
        issues.append("unmanaged_model")
    if not layers:
        issues.append("empty_manifest")
    if not document_id or not model_id or active.get("kind") != "MODEL":
        issues.append("no_active_model")
    elif project.get("documents") != [active]:
        issues.append("document_inventory_mismatch")
    elif (history.get("documentId"), history.get("modelId")) != (document_id, model_id):
        issues.append("authoring_state_mismatch")

    return {
        "ready": not (issues or missing or ambiguous or extra),
        "managed": managed,
        "document_id": document_id,
        "model_id": model_id,
        "matched": matched,
        "missing": missing,
        "ambiguous": ambiguous,
        "extra": extra,
        "issues": issues,
    }
