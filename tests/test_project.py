"""Portable project checks with generated local assets and an offline inspection."""

import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from cubism_private.project import load_project, main


def _save(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "project"
    (folder / "layers").mkdir(parents=True)
    (folder / "meshes").mkdir()
    psd = folder / "avatar.psd"
    header = struct.pack(">4sH6sHIIHH", b"8BPS", 1, bytes(6), 3, 6, 8, 8, 3)
    psd.write_bytes(header + bytes(12) + bytes(2) + bytes(3 * 8 * 6))
    layers = []
    for i, name in enumerate(["左眼", "手"], 1):
        png = f"layers/{i:04d}.png"
        path = f"meshes/{i:04d}.json"
        image = Image.new("RGBA", (8, 6), (255, 255, 255, 0))
        image.paste((20, 110, 123, 50), (0, 0, 4, 4))
        image.save(folder / png)
        stats = {
            "components": 1, "vertices": 4, "triangles": 2,
            "min_signed_area2": 16.0, "max_aspect_ratio": 2.0,
        }
        mesh = {
            "name": name, "width": 8, "height": 6, "stats": stats,
            "vertices": [[0, 0], [4, 0], [4, 4], [0, 4]],
            "triangles": [[0, 1, 2], [0, 2, 3]],
        }
        _save(folder / path, mesh)
        layers.append({
            "name": name, "groups": ["组"], "visible": i == 1, "bbox": [0, 0, 4, 4],
            "opacity": 125, "clipping": False, "blend_mode": "normal",
            "png": png, "png_sha256": _hash(folder / png),
            "mesh": path, "mesh_sha256": _hash(folder / path), "stats": stats,
        })
    data = {
        "format": "live2d-link.project.v1", "status": "unreviewed_candidate",
        "source": {"kind": "psd", "sha256": _hash(psd)}, "warnings": [],
        "psd": psd.name, "psd_sha256": _hash(psd), "width": 8, "height": 6, "layers": layers,
    }
    filename = folder / "project.json"
    _save(filename, data)
    return filename, data


@pytest.fixture
def inspection(tmp_path):
    active = {"kind": "MODEL", "documentId": "doc", "modelId": "model"}
    model = {
        "managed": True, "state": {
            "activeDocument": active, "project": {"documents": [active]},
            "authoringState": {"documentId": "doc", "modelId": "model"},
        },
        "meshes": [{"id": "A", "name": "手"}, {"id": "B", "name": "左眼"}],
        "parameters": [{"id": "ParamAngleX", "min": -30, "max": 30, "default": 0}],
    }
    path = tmp_path / "inspect.json"
    _save(path, model)
    return path


@pytest.mark.parametrize("kind", ["psd", "layout", "colab"])
def test_original_manifest_also_preserves_hidden_layers(project, kind):
    path, data = project
    if kind != "psd":
        data["source"] = {"kind": kind, "sha256": "a" * 64}
    if kind == "colab":
        data["source"]["plan_sha256"] = "b" * 64
        data["character_sha256"] = "c" * 64
    _save(path, data)
    original = path.read_bytes()
    assert load_project(path) == data
    assert path.read_bytes() == original


@pytest.mark.parametrize("key,value", [
    ("format", "live2d-link.project.v2"), ("layers", []), ("height", 6.0), ("width", 9),
    ("psd", "../avatar.psd"), ("psd", r"C:\avatar.psd"), ("source", {"kind": "psd"}),
    ("source", {"kind": "psd", "sha256": "0" * 64}),
])
def test_rejects_bad_manifest(project, key, value):
    path, data = project
    data[key] = value
    _save(path, data)
    with pytest.raises(ValueError):
        load_project(path)


@pytest.mark.parametrize("key,value", [
    ("png", "layers/0002.png"), ("mesh", "meshes/0002.json"),
    ("png", "../layers/0001.png"), ("mesh", r"..\meshes\0001.json"),
    ("png", "layers/../layers/0001.png"), ("mesh", "meshes/0001.json:other"),
    ("png_sha256", None), ("mesh_sha256", "0" * 64), ("stats", {}),
    ("opacity", True), ("visible", 1), ("clipping", 0), ("groups", "坏分组"),
    ("bbox", [False, 0, 4, 4]), ("bbox", [0, 0, 5, 4]), ("bbox", None),
])
def test_rejects_wrong_layer_or_unsafe_path(project, key, value):
    path, data = project
    data["layers"][0][key] = value
    _save(path, data)
    with pytest.raises(ValueError, match="第 1 层"):
        load_project(path)


@pytest.mark.parametrize("file", ["avatar.psd", "layers/0002.png", "meshes/0002.json"])
def test_checks_every_asset_digest_including_hidden(project, file):
    path, _ = project
    with (path.parent / file).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        load_project(path)


def _simulate_link(monkeypatch, target, **metadata):
    # Restricted Windows accounts can inspect links but cannot create them.
    original = Path.lstat
    info = SimpleNamespace(st_mode=target.stat().st_mode, **metadata)
    monkeypatch.setattr(Path, "lstat", lambda path: info if path == target else original(path))


@pytest.mark.parametrize("file", ["project.json", "avatar.psd", "layers/0001.png", "meshes/0001.json"])
def test_external_hard_link_rejected_even_with_same_bytes(project, file, tmp_path, monkeypatch):
    path, _ = project
    target = path.parent / file
    try:
        (tmp_path / "external").hardlink_to(target)
    except PermissionError:
        _simulate_link(monkeypatch, target, st_nlink=2)
    with pytest.raises(ValueError, match="普通文件"):
        load_project(path)


def test_linked_directory_cannot_escape(project, tmp_path, monkeypatch):
    path, _ = project
    folder = path.parent / "meshes"
    moved = tmp_path / "other"
    folder.rename(moved)
    try:
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(moved), str(folder))
        else:
            folder.symlink_to(moved, target_is_directory=True)
    except PermissionError:
        folder.mkdir(exist_ok=True)
        _simulate_link(monkeypatch, folder, st_reparse_tag=0xA0000003)
    with pytest.raises(ValueError, match="重解析点"):
        load_project(path)


@pytest.mark.parametrize("payload", [b"{}", b"8BPS", bytes(500)])
def test_psd_structure_is_checked_after_rehash(project, payload):
    path, data = project
    psd = path.parent / data["psd"]
    psd.write_bytes(payload)
    data["source"]["sha256"] = data["psd_sha256"] = _hash(psd)
    _save(path, data)
    with pytest.raises(ValueError, match="PSD"):
        load_project(path)


@pytest.mark.parametrize("mode,size", [("RGB", (8, 6)), ("RGBA", (8, 6)), ("RGBA", (4, 4))])
def test_png_mode_alpha_and_dimensions_after_rehash(project, mode, size):
    path, data = project
    layer = data["layers"][0]
    png = path.parent / layer["png"]
    Image.new(mode, size).save(png)
    layer["png_sha256"] = _hash(png)
    _save(path, data)
    with pytest.raises(ValueError, match="PNG"):
        load_project(path)


@pytest.mark.parametrize("key,value,reason", [
    ("name", "右眼", "名称"), ("width", 7, "尺寸"),
    ("vertices", [[0, 0], [4, 0], [4, 4], [-1, 4]], "网格范围"),
    ("vertices", [[0, 0], [4, 0], [2, 4 / 14], [0, 4]], "长宽比"),
    ("vertices", [[0, 0], [4, 0], [2, 0], [0, 4]], "面积"),
    ("vertices", [[0, 0], [True, 0], [4, 4], [0, 4]], "顶点"),
    ("vertices", [[0, 0], [float("inf"), 0], [4, 4], [0, 4]], "数值"),
    ("triangles", [[0, 1, -1]], "索引"), ("triangles", [[0, 1, 4]], "索引"),
    ("triangles", [[0, 1, True]], "索引"), ("triangles", [[0, 1, 1]], "索引"),
    ("triangles", [[0, 2, 1]], "面积"), ("triangles", [[0, 1, 2]], "孤立"),
    ("triangles", [[0, 1, 2], [1, 2, 0]], "重复"),
    ("stats", {"components": 2}, "统计"), ("stats", {"min_signed_area2": 14}, "统计"),
])
def test_mesh_checks_independent_of_saved_digest(project, key, value, reason):
    path, data = project
    layer = data["layers"][0]
    mesh_path = path.parent / layer["mesh"]
    mesh = json.loads(mesh_path.read_bytes())
    if key == "stats":
        mesh["stats"].update(value)
        layer["stats"].update(value)
    else:
        mesh[key] = value
    _save(mesh_path, mesh)
    layer["mesh_sha256"] = _hash(mesh_path)
    _save(path, data)
    with pytest.raises(ValueError, match=reason):
        load_project(path)


def test_cli_matching_poses_and_no_overwrite(project, inspection, tmp_path):
    path, _ = project
    poses = tmp_path / "poses.json"
    command = [
        sys.executable, "-B", "-X", "utf8", "-m", "cubism_private.project", str(path),
        "--model", str(inspection), "--poses", str(poses),
    ]
    result = subprocess.run(command, capture_output=True, cwd=Path(__file__).parents[1])
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["ready"] and report["matched"] == 2 and report["triangles"] == 4
    assert report["poses"] == 3
    matrix = json.loads(poses.read_bytes())
    assert matrix["defaults"] == {"ParamAngleX": 0.0}
    assert len(matrix["poses"]) == 3
    poses.write_bytes(b"keep")
    original = set(tmp_path.iterdir())
    result = subprocess.run(command, capture_output=True, cwd=Path(__file__).parents[1])
    assert result.returncode == 2 and "已存在" in json.loads(result.stderr)["error"]
    assert poses.read_bytes() == b"keep" and set(tmp_path.iterdir()) == original


def test_cli_mismatch_is_not_ready(project, inspection, capsys):
    path, _ = project
    model = json.loads(inspection.read_bytes())
    model["meshes"].pop()
    _save(inspection, model)
    assert main([str(path), "--model", str(inspection)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["ready"] and report["missing"] == 1


def test_project_only_summary(project, capsys):
    path, _ = project
    assert main([str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "width": 8, "height": 6, "status": "unreviewed_candidate", "warnings": 0,
        "layers": 2, "triangles": 4,
    }


def test_cli_error_never_publishes_partial_output(project, inspection, tmp_path, capsys):
    path, _ = project
    poses = tmp_path / "poses.json"
    args = [str(path), "--poses", str(poses)]
    assert main(args) == 2 and not poses.exists()
    assert "--model" in capsys.readouterr().err
    model = json.loads(inspection.read_bytes())
    model["parameters"][0]["default"] = 40
    _save(inspection, model)
    assert main([*args, "--model", str(inspection)]) == 2 and not poses.exists()
    assert "默认值" in capsys.readouterr().err
    inspection.write_bytes(b'{"meshes":[],"meshes":[]}')
    assert main([*args, "--model", str(inspection)]) == 2 and not poses.exists()
    assert "JSON" in capsys.readouterr().err
