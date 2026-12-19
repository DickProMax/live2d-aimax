"""Exercise Link matching without launching Cubism or connecting to an MCP endpoint."""

from contextlib import nullcontext
from copy import deepcopy
from unittest.mock import Mock

import pytest

from cubism_private.adapter import PrivateCubism
from cubism_private.matching import match_layers


@pytest.fixture
def layers():
    return [
        {"name": "左眼", "groups": ["脸", "眼睛"], "visible": True, "mesh": "meshes/0001.json"},
        {"name": "Hair", "groups": [], "visible": False, "mesh": "meshes/0002.json"},
    ]


@pytest.fixture
def model():
    active = {"kind": "MODEL", "documentId": "doc", "modelId": "model"}
    return {
        "managed": True,
        "state": {
            "activeDocument": active,
            "project": {"name": "copy.cmo3", "documents": [active.copy()]},
            "authoringState": {"documentId": "doc", "modelId": "model", "historyRevision": 1},
        },
        "meshes": [{"id": "ArtMesh11", "name": "Hair"}, {"id": "ArtMesh4", "name": "左眼"}],
        "parameters": [],
    }


def test_real_inspection_traverses_nested_meshes_and_keeps_manifest_order(layers, model):
    bridge = Mock()
    editor = PrivateCubism()
    editor.bridge = lambda: nullcontext(bridge)
    editor._observe = Mock(return_value=(model["state"], True))
    children = [
        {"kind": "ART_MESH", "parentId": "part", "children": [], **row}
        for row in model["meshes"]
    ]
    part = {"kind": "PART", "id": "part", "parentId": "model", "name": "Hair", "children": children}
    tree = {"kind": "MODEL", "id": "model", "parentId": None, "children": [part]}
    bridge.resource.side_effect = {
        "turboism://active/model/hierarchy": {"ok": True, "availability": "AVAILABLE", "root": tree},
        "turboism://active/model/parameters": {"ok": True, "availability": "AVAILABLE", "parameters": []},
    }.__getitem__

    snapshot = editor.inspect_model()
    before = deepcopy((layers, snapshot))
    result = match_layers(layers, snapshot)
    assert (layers, snapshot) == before
    assert result["ready"] is True
    assert (result["document_id"], result["model_id"]) == ("doc", "model")
    assert result["matched"] == [
        {"name": "左眼", "mesh": "meshes/0001.json", "mesh_id": "ArtMesh4"},
        {"name": "Hair", "mesh": "meshes/0002.json", "mesh_id": "ArtMesh11"},
    ]
    assert not any(result[key] for key in ("issues", "missing", "ambiguous", "extra"))
    bridge.call.assert_not_called()


@pytest.mark.parametrize("editor_name", ["hair", " Hair", "Hair.001", None])
def test_never_matches_by_case_space_suffix_or_id(layers, model, editor_name):
    model["meshes"][0] = {"id": "Hair", "name": editor_name}
    result = match_layers(layers, model)
    assert result["ready"] is False
    assert [row["name"] for row in result["matched"]] == ["左眼"]
    assert result["missing"] == [{"name": "Hair", "mesh": "meshes/0002.json"}]
    assert result["extra"] == [{"name": editor_name, "mesh_id": "Hair"}]


def test_duplicate_layer_names_even_across_groups(layers, model):
    layers[1]["name"] = "左眼"
    result = match_layers(layers, model)
    assert not result["ready"] and not result["matched"]
    assert [row["reason"] for row in result["ambiguous"]] == ["duplicate_layer_name"] * 2


def test_duplicate_editor_names_never_choose_first(layers, model):
    model["meshes"].append({"id": "ArtMesh99", "name": "Hair"})
    result = match_layers(layers, model)
    assert not result["ready"]
    assert result["ambiguous"] == [{
        "name": "Hair", "mesh": "meshes/0002.json",
        "reason": "duplicate_editor_name", "mesh_ids": ["ArtMesh11", "ArtMesh99"],
    }]


def test_duplicate_id_blocks_every_user_of_that_id(layers, model):
    model["meshes"][1]["id"] = model["meshes"][0]["id"]
    result = match_layers(layers, model)
    assert not result["ready"] and not result["matched"]
    assert [row["reason"] for row in result["ambiguous"]] == ["duplicate_mesh_id"] * 2


@pytest.mark.parametrize("bad_id", [None, "", " ", 17])
def test_absent_or_invalid_editor_id_cannot_be_invented(layers, model, bad_id):
    model["meshes"][0]["id"] = bad_id
    result = match_layers(layers, model)
    assert not result["ready"]
    assert result["ambiguous"][0]["reason"] == "missing_mesh_id"
    assert [row["mesh_id"] for row in result["matched"]] == ["ArtMesh4"]


def test_extra_editor_mesh_blocks_readiness(layers, model):
    model["meshes"].append({"name": "spare", "id": "other"})
    result = match_layers(layers, model)
    assert len(result["matched"]) == len(layers)
    assert result["extra"] == [{"name": "spare", "mesh_id": "other"}]
    assert not result["ready"]


def test_same_mesh_file_with_windows_aliases_is_ambiguous(layers, model):
    layers[1]["mesh"] = r"MESHES\0001.JSON"
    result = match_layers(layers, model)
    assert not result["ready"] and not result["matched"]
    assert [row["reason"] for row in result["ambiguous"]] == ["duplicate_mesh_path"] * 2


@pytest.mark.parametrize("managed", [False, "true", 1, None])
def test_requires_explicit_editor_ownership(layers, model, managed):
    model["managed"] = managed
    result = match_layers(layers, model)
    assert not result["ready"]
    assert "unmanaged_model" in result["issues"]


@pytest.mark.parametrize("key", ["activeDocument", "project", "authoringState"])
def test_inconsistent_editor_state_blocks_matching(layers, model, key):
    model["state"][key] = {"documentId": "doc", "modelId": "changed"}
    result = match_layers(layers, model)
    assert not result["ready"] and result["issues"]


def test_empty_inventory_cannot_be_ready(model):
    model["meshes"] = []
    assert not match_layers([], model)["ready"]


@pytest.mark.parametrize("bad_path", ["../outside.json", r"\outside.json", "D:/mesh.json", None])
def test_invalid_manifest_path_is_rejected(layers, model, bad_path):
    layers[1]["mesh"] = bad_path
    with pytest.raises(ValueError):
        match_layers(layers, model)
