from __future__ import annotations

from contextlib import nullcontext
import hashlib
import os
import secrets
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cubism_private import adapter
from cubism_private.safety import (
    backup_before_write,
    check_handoff,
    inherit_handoff,
    lock_handoff,
    require_managed,
    verify_hierarchy,
)


def _make_managed_pair(
    tmp_path: Path, hex_id: str = "0123456789abcdef" * 2
) -> tuple[Path, Path, Path]:
    ws = tmp_path / "workspace"
    ws.mkdir()
    source = ws / "character.cmo3"
    source.write_bytes(b"source-model-bytes")
    edits = ws / "mcp-edits"
    edits.mkdir()
    working = edits / f"cubism-{hex_id}.cmo3"
    working.write_bytes(b"working-model-bytes")
    return ws, source, working


def _clean_hierarchy(
    part_id: str = "part", mesh_id: str = "mesh", extra_root_children: list[dict] | None = None
) -> dict:
    children = [
        {
            "kind": "PART",
            "id": part_id,
            "parentId": "model",
            "children": [
                {
                    "kind": "ART_MESH",
                    "id": mesh_id,
                    "parentId": part_id,
                    "children": [],
                }
            ],
        }
    ]
    if extra_root_children:
        children.extend(extra_root_children)
    return {
        "ok": True,
        "availability": "AVAILABLE",
        "root": {
            "kind": "MODEL",
            "id": "model",
            "parentId": None,
            "children": children,
        },
    }


def _parent_row(part_id: str = "part", deformer_id: str | None = None) -> dict:
    return {
        "kind": "parent_space",
        "parentPartId": part_id,
        "parentDeformerId": deformer_id,
    }


def test_allowed_copy_and_valid_mesh_write(tmp_path: Path) -> None:
    ws, source, working = _make_managed_pair(tmp_path)
    require_managed(ws, source, working)

    # Reused ID strings across non-ART_MESH types are allowed
    tree = {
        "ok": True,
        "availability": "AVAILABLE",
        "root": {
            "kind": "MODEL",
            "id": "shared",
            "parentId": None,
            "children": [
                {
                    "kind": "PART",
                    "id": "shared",
                    "parentId": "shared",
                    "children": [
                        {
                            "kind": "PART",
                            "id": "inner",
                            "parentId": "shared",
                            "children": [
                                {
                                    "kind": "ART_MESH",
                                    "id": "shared",
                                    "parentId": "inner",
                                    "children": [],
                                }
                            ],
                        }
                    ],
                }
            ],
        },
    }
    verify_hierarchy(tree, working, "shared", _parent_row("inner"))


def test_require_managed_bad_paths(tmp_path: Path) -> None:
    ws, source, working = _make_managed_pair(tmp_path)

    # Outside workspace
    outside = tmp_path / "outside.cmo3"
    outside.write_bytes(b"outside")
    with pytest.raises(ValueError):
        require_managed(ws, outside, working)

    # Wrong directory name
    other_dir = ws / "other"
    other_dir.mkdir()
    wrong_dir_working = other_dir / working.name
    wrong_dir_working.write_bytes(b"data")
    with pytest.raises(ValueError):
        require_managed(ws, source, wrong_dir_working)

    # Nested under mcp-edits
    nested = ws / "mcp-edits" / "sub"
    nested.mkdir()
    nested_working = nested / working.name
    nested_working.write_bytes(b"data")
    with pytest.raises(ValueError):
        require_managed(ws, source, nested_working)

    # Bad working filename (uppercase hex, wrong length, wrong extension)
    for bad_name in (
        f"cubism-{'A' * 32}.cmo3",
        f"cubism-{'a' * 31}.cmo3",
        f"other-{'a' * 32}.cmo3",
        f"cubism-{'a' * 32}.moc3",
    ):
        bad_file = ws / "mcp-edits" / bad_name
        bad_file.write_bytes(b"data")
        with pytest.raises(ValueError):
            require_managed(ws, source, bad_file)

    # Non-.cmo3 source
    bad_src = ws / "character.txt"
    bad_src.write_bytes(b"data")
    with pytest.raises(ValueError):
        require_managed(ws, bad_src, working)

    # Empty working file
    empty_working = ws / "mcp-edits" / f"cubism-{'b' * 32}.cmo3"
    empty_working.write_bytes(b"")
    with pytest.raises(ValueError):
        require_managed(ws, source, empty_working)

    # Missing working file
    with pytest.raises(ValueError):
        require_managed(ws, source, ws / "mcp-edits" / f"cubism-{'c' * 32}.cmo3")


def test_require_managed_rejects_hardlink(tmp_path: Path) -> None:
    ws, source, _ = _make_managed_pair(tmp_path)

    # Working hardlinked to source
    linked_to_source = ws / "mcp-edits" / f"cubism-{'1' * 32}.cmo3"
    os.link(source, linked_to_source)
    with pytest.raises(ValueError):
        require_managed(ws, source, linked_to_source)

    # Working hardlinked to a third file
    extra = ws / "extra.cmo3"
    extra.write_bytes(b"extra-data")
    linked_to_extra = ws / "mcp-edits" / f"cubism-{'2' * 32}.cmo3"
    os.link(extra, linked_to_extra)
    with pytest.raises(ValueError):
        require_managed(ws, source, linked_to_extra)


def test_require_managed_rejects_reparse_and_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, source, working = _make_managed_pair(tmp_path)
    real_lstat = os.lstat

    def fake_junction_on_parent(path: os.PathLike[str] | str) -> object:
        if Path(path) == working.parent:
            return SimpleNamespace(
                st_mode=stat.S_IFDIR | 0o755,
                st_size=0,
                st_nlink=1,
                st_ino=999,
                st_dev=1,
                st_file_attributes=0x400,
                st_reparse_tag=0xA0000003,
            )
        return real_lstat(path)

    monkeypatch.setattr(os, "lstat", fake_junction_on_parent)
    with pytest.raises(ValueError):
        require_managed(ws, source, working)

    def fake_symlink_on_working(path: os.PathLike[str] | str) -> object:
        if Path(path) == working:
            return SimpleNamespace(
                st_mode=stat.S_IFLNK | 0o777,
                st_size=10,
                st_nlink=1,
                st_ino=998,
                st_dev=1,
            )
        return real_lstat(path)

    monkeypatch.setattr(os, "lstat", fake_symlink_on_working)
    with pytest.raises(ValueError):
        require_managed(ws, source, working)


def test_verify_hierarchy_missing_or_deformed_parent(tmp_path: Path) -> None:
    _, _, working = _make_managed_pair(tmp_path)
    tree = _clean_hierarchy()

    # Missing parent row
    with pytest.raises(ValueError):
        verify_hierarchy(tree, working, "mesh", None)

    # Missing parentDeformerId key
    with pytest.raises(ValueError):
        verify_hierarchy(tree, working, "mesh", {"kind": "parent_space", "parentPartId": "part"})

    # Non-null parentDeformerId (including Rotation)
    with pytest.raises(ValueError):
        verify_hierarchy(tree, working, "mesh", _parent_row("part", "rot_1"))

    # Unknown parent row kind
    with pytest.raises(ValueError):
        verify_hierarchy(
            tree,
            working,
            "mesh",
            {"kind": "unknown_space", "parentPartId": "part", "parentDeformerId": None},
        )

    # Rotation deformer ancestor in hierarchy
    rot_tree = {
        "ok": True,
        "availability": "AVAILABLE",
        "root": {
            "kind": "MODEL",
            "id": "model",
            "parentId": None,
            "children": [
                {
                    "kind": "PART",
                    "id": "part",
                    "parentId": "model",
                    "children": [
                        {
                            "kind": "ROTATION_DEFORMER",
                            "id": "rot_1",
                            "parentId": "part",
                            "children": [
                                {
                                    "kind": "ART_MESH",
                                    "id": "mesh",
                                    "parentId": "rot_1",
                                    "children": [],
                                }
                            ],
                        }
                    ],
                }
            ],
        },
    }
    with pytest.raises(ValueError):
        verify_hierarchy(rot_tree, working, "mesh", _parent_row("part"))
    # Rotation alone must not create a permanent warp handoff lock
    check_handoff(working)

    # ART_MESH directly under MODEL (no PART ancestor)
    no_part_tree = {
        "ok": True,
        "availability": "AVAILABLE",
        "root": {
            "kind": "MODEL",
            "id": "model",
            "parentId": None,
            "children": [
                {"kind": "ART_MESH", "id": "mesh", "parentId": "model", "children": []}
            ],
        },
    }
    with pytest.raises(ValueError):
        verify_hierarchy(no_part_tree, working, "mesh", _parent_row("model"))


def test_verify_hierarchy_parent_mismatch(tmp_path: Path) -> None:
    _, _, working = _make_managed_pair(tmp_path)

    nested_tree = {
        "ok": True,
        "availability": "AVAILABLE",
        "root": {
            "kind": "MODEL",
            "id": "model",
            "parentId": None,
            "children": [
                {
                    "kind": "PART",
                    "id": "outer",
                    "parentId": "model",
                    "children": [
                        {
                            "kind": "PART",
                            "id": "inner",
                            "parentId": "outer",
                            "children": [
                                {
                                    "kind": "ART_MESH",
                                    "id": "mesh",
                                    "parentId": "inner",
                                    "children": [],
                                }
                            ],
                        }
                    ],
                }
            ],
        },
    }
    # parentPartId matches grandparent instead of direct parent
    with pytest.raises(ValueError):
        verify_hierarchy(nested_tree, working, "mesh", _parent_row("outer"))

    # child.parentId does not match enclosing parent.id
    bad_parent_id_tree = _clean_hierarchy()
    bad_parent_id_tree["root"]["children"][0]["children"][0]["parentId"] = "wrong"
    with pytest.raises(ValueError):
        verify_hierarchy(bad_parent_id_tree, working, "mesh", _parent_row("part"))


def test_verify_hierarchy_duplicated_mesh(tmp_path: Path) -> None:
    _, _, working = _make_managed_pair(tmp_path)
    dup_tree = _clean_hierarchy(
        extra_root_children=[
            {
                "kind": "PART",
                "id": "part2",
                "parentId": "model",
                "children": [
                    {"kind": "ART_MESH", "id": "mesh", "parentId": "part2", "children": []}
                ],
            }
        ]
    )
    with pytest.raises(ValueError):
        verify_hierarchy(dup_tree, working, "mesh", _parent_row("part"))
    with pytest.raises(ValueError):
        verify_hierarchy(dup_tree, working)


def test_verify_hierarchy_malformed_tree(tmp_path: Path) -> None:
    _, _, working = _make_managed_pair(tmp_path)
    bad_trees = [
        {"ok": False, "availability": "AVAILABLE", "root": _clean_hierarchy()["root"]},
        {"ok": True, "availability": "UNAVAILABLE", "root": _clean_hierarchy()["root"]},
        {"ok": True, "availability": "AVAILABLE"},
        {
            "ok": True,
            "availability": "AVAILABLE",
            "root": {"kind": "PART", "id": "p", "parentId": None, "children": []},
        },
        {
            "ok": True,
            "availability": "AVAILABLE",
            "root": {"kind": "MODEL", "id": "m", "parentId": "x", "children": []},
        },
        {
            "ok": True,
            "availability": "AVAILABLE",
            "root": {"kind": "MODEL", "id": "m", "parentId": None, "children": "not-a-list"},
        },
        {
            "ok": True,
            "availability": "AVAILABLE",
            "root": {
                "kind": "MODEL",
                "id": "model",
                "parentId": None,
                "children": [{"kind": "UNKNOWN_KIND", "id": "u", "parentId": "model", "children": []}],
            },
        },
        {
            "ok": True,
            "availability": "AVAILABLE",
            "root": {
                "kind": "MODEL",
                "id": "model",
                "parentId": None,
                "children": [{"kind": "MODEL", "id": "m2", "parentId": "model", "children": []}],
            },
        },
    ]
    for bad in bad_trees:
        with pytest.raises(ValueError):
            verify_hierarchy(bad, working)


def test_persistent_handoff_after_warp_disappears_and_cloning(tmp_path: Path) -> None:
    ws, _, working = _make_managed_pair(tmp_path)
    warp_tree = _clean_hierarchy(
        extra_root_children=[
            {
                "kind": "Warp_Deformer",
                "id": "warp_1",
                "parentId": "model",
                "children": [],
            }
        ]
    )
    with pytest.raises(ValueError):
        verify_hierarchy(warp_tree, working, "mesh", _parent_row("part"))

    # Handoff marker persists even after warp disappears
    clean = _clean_hierarchy()
    with pytest.raises(ValueError):
        verify_hierarchy(clean, working, "mesh", _parent_row("part"))
    with pytest.raises(ValueError):
        check_handoff(working)

    # Idempotent lock
    lock_handoff(working)

    # Cloning inherits handoff lock
    cloned = ws / "mcp-edits" / f"cubism-{'f' * 32}.cmo3"
    cloned.write_bytes(working.read_bytes())
    inherit_handoff(working, cloned)
    with pytest.raises(ValueError):
        verify_hierarchy(clean, cloned, "mesh", _parent_row("part"))

    # Inheriting from an unlocked file does not unlock a locked copy
    unlocked = ws / "mcp-edits" / f"cubism-{'e' * 32}.cmo3"
    unlocked.write_bytes(b"fresh")
    inherit_handoff(unlocked, cloned)
    with pytest.raises(ValueError):
        check_handoff(cloned)


def test_save_allowed_during_lock_and_persists_warp_marker(tmp_path: Path) -> None:
    _, _, working = _make_managed_pair(tmp_path)
    warp_tree = _clean_hierarchy(
        extra_root_children=[
            {"kind": "warp_Deformer", "id": "w1", "parentId": "model", "children": []}
        ]
    )
    # Save call with warp persists lock and still succeeds
    verify_hierarchy(warp_tree, working)
    with pytest.raises(ValueError):
        check_handoff(working)

    # Save call remains allowed while locked
    verify_hierarchy(_clean_hierarchy(), working)

    # Mesh write is still blocked
    with pytest.raises(ValueError):
        verify_hierarchy(_clean_hierarchy(), working, "mesh", _parent_row("part"))


def test_check_handoff_rejects_broken_symlink_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, working = _make_managed_pair(tmp_path)
    marker = working.parent / f"{working.name}.handoff.lock"
    try:
        os.symlink(tmp_path / "nonexistent-target", marker)
    except OSError:
        real_lstat = os.lstat

        def fake_broken_symlink(path: os.PathLike[str] | str) -> object:
            if Path(path) == marker:
                return SimpleNamespace(
                    st_mode=stat.S_IFLNK | 0o777,
                    st_size=0,
                    st_nlink=1,
                    st_ino=555,
                    st_dev=1,
                )
            return real_lstat(path)

        monkeypatch.setattr(os, "lstat", fake_broken_symlink)

    with pytest.raises(ValueError):
        check_handoff(working)


def test_backup_before_write_exclusive_twice_and_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, working = _make_managed_pair(tmp_path)
    original_bytes = working.read_bytes()
    expected_sha = hashlib.sha256(original_bytes).hexdigest()
    backup_root = tmp_path / "backups" / "nested"

    b1 = backup_before_write(working, backup_root)
    b2 = backup_before_write(working, backup_root)

    assert b1 != b2
    assert b1.parent == backup_root and b2.parent == backup_root
    assert b1.suffix == ".cmo3" and b2.suffix == ".cmo3"
    assert hashlib.sha256(b1.read_bytes()).hexdigest() == expected_sha
    assert hashlib.sha256(b2.read_bytes()).hexdigest() == expected_sha
    assert working.read_bytes() == original_bytes

    # Collision retries without overwriting or deleting existing backup
    existing_token = "a" * 32
    existing = backup_root / f"{working.stem}.{existing_token}.cmo3"
    existing.write_bytes(b"do-not-touch")
    tokens = iter([existing_token, "b" * 32])
    monkeypatch.setattr(secrets, "token_hex", lambda n: next(tokens))
    b3 = backup_before_write(working, backup_root)
    assert b3 != existing
    assert existing.read_bytes() == b"do-not-touch"
    assert b3.read_bytes() == original_bytes

    # Error during write removes only own partial backup and preserves OSError
    before_files = set(backup_root.iterdir())
    monkeypatch.setattr(secrets, "token_hex", lambda n: "c" * 32)

    def failing_write(fd: int, data: object) -> int:
        raise OSError("simulated disk full")

    monkeypatch.setattr(os, "write", failing_write)
    with pytest.raises(OSError, match="simulated disk full"):
        backup_before_write(working, backup_root)
    assert set(backup_root.iterdir()) == before_files

    # Redirected backup_root through reparse point rejected
    real_lstat = os.lstat

    def fake_reparse_root(path: os.PathLike[str] | str) -> object:
        if Path(path) == backup_root:
            return SimpleNamespace(
                st_mode=stat.S_IFDIR | 0o755,
                st_size=0,
                st_nlink=1,
                st_ino=777,
                st_dev=1,
                st_file_attributes=0x400,
                st_reparse_tag=0xA0000003,
            )
        return real_lstat(path)

    monkeypatch.setattr(os, "lstat", fake_reparse_root)
    with pytest.raises(ValueError):
        backup_before_write(working, backup_root)


@pytest.fixture
def managed_editor(tmp_path, monkeypatch):
    """Only exercise the public adapter against a synthetic bridge and synthetic files."""
    workspace = tmp_path / "projects"
    backups = tmp_path / "backups"
    monkeypatch.setattr(adapter, "MANAGED_ROOT", workspace)
    monkeypatch.setattr(adapter, "BACKUP_ROOT", backups)
    monkeypatch.setenv("AIMAX_WORKSPACE", str(workspace))
    editor = adapter.PrivateCubism()
    editor.source = workspace / "source.cmo3"
    editor.working = workspace / "mcp-edits" / ("cubism-" + "1" * 32 + ".cmo3")
    editor.working.parent.mkdir(parents=True)
    editor.source.write_bytes(b"original")
    editor.working.write_bytes(b"checkpoint")
    editor._launcher_proc = Mock()
    editor._launcher_proc.poll.return_value = None
    bridge = Mock(identity=(42, "start", 3456))
    editor._target = (bridge.identity, "doc", "model")
    editor.bridge = lambda: nullcontext(bridge)
    active = {"documentId": "doc", "modelId": "model", "kind": "MODEL"}
    history = {"documentId": "doc", "modelId": "model", "historyRevision": 4}
    state = {"activeDocument": active, "authoringState": history,
             "project": {"name": editor.working.name, "documents": [active]}}
    parent_space = {"kind": "parent_space", "parentPartId": "part", "parentDeformerId": None}
    mesh = {"kind": "ART_MESH", "id": "m", "parentId": "part", "children": []}
    part = {"kind": "PART", "id": "part", "parentId": "root", "children": [mesh]}
    tree = {"kind": "MODEL", "id": "root", "parentId": None, "children": [part]}
    bridge.resource.return_value = {"ok": True, "availability": "AVAILABLE", "root": tree}
    mutations = []

    def rpc(name, args):
        if name == "turboism.documents.read":
            return {"state": state}
        if name == "turboism.parameters.structure.read":
            return {"structure": {"parameters": [{"id": "axis", "guid": "g"}]}}
        if name == "turboism.authoring.meshes.read":
            rows = [parent_space, {"kind": "source_position"},
                    {"kind": "cell", "coordinates": [], "formGuid": "form"}]
            return {"rows": rows[:args["limit"]], "snapshotId": "s", "objectId": "m", "state": history}
        if name == "turboism.authoring.bindings.initialize_plan":
            return {"target": {}, "planId": "plan"}
        assert name in {"turboism.authoring.bindings.initialize",
                        "turboism.authoring.keyforms.write", "turboism.editor_commands.execute"}
        assert len(list(backups.glob("*.cmo3"))) == len(mutations) + 1
        mutations.append(name)
        if name == "turboism.editor_commands.execute":
            editor.working.write_bytes(b"saved")
        return {"ok": True}

    bridge.call.side_effect = rpc
    return editor, (str(editor.working), "doc", "model"), parent_space, state, mutations


def test_every_native_write_has_a_prior_disk_checkpoint(managed_editor):
    editor, scope, _, _, mutations = managed_editor
    receipts = [
        editor.bind_axis(*scope, "m", "axis", [-1, 0, 1]),
        editor.write_keyform(*scope, "m", "s", "form", [[1, 2]]),
        editor.save(*scope, handoff_to_gui=True),
    ]
    paths = {Path(r["backupPath"]) for r in receipts}
    assert len(paths) == 3
    assert all(p.parent == adapter.BACKUP_ROOT and p.read_bytes() == b"checkpoint" for p in paths)
    assert editor.source.read_bytes() == b"original"
    assert editor.working.read_bytes() == b"saved"
    with pytest.raises(ValueError):
        editor.write_keyform(*scope, "m", "s", "form", [[1, 2]])
    assert len(mutations) == 3


def test_editor_rejects_deformed_parent_and_stale_document(managed_editor):
    editor, scope, parent, state, mutations = managed_editor
    parent["parentDeformerId"] = "unresolved"
    with pytest.raises(ValueError):
        editor.write_keyform(*scope, "m", "s", "form", [[1, 2]])
    with pytest.raises(ValueError):
        editor.bind_axis(*scope, "m", "axis", [-1, 0, 1])
    state["project"]["documents"] = [{"documentId": "foreign"}]
    with pytest.raises(ValueError):
        editor.save(*scope)
    assert not mutations


def test_editor_rechecks_document_after_backup(managed_editor, monkeypatch):
    editor, scope, _, state, mutations = managed_editor
    copy_file = adapter.safety.backup_before_write

    def switch_document(working, root):
        path = copy_file(working, root)
        state["project"]["name"] = "other.cmo3"
        return path

    monkeypatch.setattr(adapter.safety, "backup_before_write", switch_document)
    with pytest.raises(ValueError):
        editor.bind_axis(*scope, "m", "axis", [-1, 0, 1])
    assert not mutations
