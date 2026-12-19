"""Offline verification of the files published together by Live2D Link."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import stat
import struct
import sys
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from typing import BinaryIO, Iterator

from PIL import Image

from motion_acceptance import _parse_triangles, _parse_vertices, _signed_area2

from .matching import _layer_path, match_layers
from .poses import pose_matrix
from .safety import _hash_fd, _is_link_or_reparse


_MAX_JSON = 32 * 1024 * 1024
_PSD_HEADER = struct.Struct(">4sH6sHIIHH")


def _json_path(path: Path) -> Path:
    win = PureWindowsPath(path)
    if (path.suffix.lower() != ".json" or win.drive.startswith("\\") or win.is_reserved()
            or (win.drive and not win.root) or ".." in win.parts
            or any(":" in part or "\0" in part for part in win.parts if part != win.anchor)):
        raise ValueError("请指定本地 JSON 文件路径，禁止设备名、数据流和路径穿越")
    return path.absolute()


def _check_parents(path: Path) -> None:
    for parent in reversed(path.parents):
        info = parent.lstat()
        if _is_link_or_reparse(info) or not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"{path.name} 的目录含链接或重解析点")


@contextmanager
def _read(path: Path, digest: str | None = None) -> Iterator[BinaryIO]:
    """Hash and decode the same open file, rejecting linked or replaced inputs."""
    try:
        _check_parents(path)
        info = path.lstat()
        if _is_link_or_reparse(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"{path.name} 必须是独立的普通文件")
        if path.suffix.lower() == ".json" and info.st_size > _MAX_JSON:
            raise ValueError(f"{path.name} 超过 JSON 大小限制 32 MiB")
        with path.open("rb") as stream:
            if not os.path.samestat(info, os.fstat(stream.fileno())):
                raise ValueError(f"{path.name} 在打开时已被替换")
            if digest is not None:
                if _hash_fd(stream.fileno()) != (digest, info.st_size):
                    raise ValueError(f"{path.name} 的 SHA-256 摘要不匹配")
                stream.seek(0)
            yield stream
            end = path.lstat()
            if (not os.path.samestat(info, end) or info.st_size != end.st_size
                    or info.st_mtime_ns != end.st_mtime_ns):
                raise ValueError(f"{path.name} 在读取时发生变化")
    except OSError as exc:
        raise ValueError(f"无法读取 {path.name}，请检查文件和权限") from exc


def _digest(record: dict, field: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"{field} 需要完整的 SHA-256 摘要")
    return value


def _unique(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("JSON 字段重复")
    return result


def _finite(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("数值必须有限")
    return value


def _read_json(path: Path, digest: str | None = None) -> dict:
    with _read(path, digest) as stream:
        try:
            data = json.load(stream, object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"{path.name} 的 JSON 格式、字段或数值无效") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} 须为 JSON 对象")
    return data


def _size(record: dict) -> tuple[int, int]:
    width, height = record.get("width"), record.get("height")
    if (any(type(v) is not int or v < 2 for v in (width, height))
            or Image.MAX_IMAGE_PIXELS and width * height > 2 * Image.MAX_IMAGE_PIXELS):
        raise ValueError("画布尺寸无效或超出 PNG 读取限制")
    return width, height


def _check_psd(stream: BinaryIO, size: tuple[int, int]) -> None:
    # Skip the variable-size PSD/PSB sections without retaining their contents.
    try:
        header = _PSD_HEADER.unpack(stream.read(_PSD_HEADER.size))
        magic, version, reserved, channels, height, width, depth, mode = header
        if (magic != b"8BPS" or version not in (1, 2) or reserved != bytes(6)
                or not 1 <= channels <= 56 or depth not in (1, 8, 16, 32)
                or mode not in (0, 1, 2, 3, 4, 7, 8, 9) or (width, height) != size):
            raise ValueError("PSD 文件头或画布尺寸与清单不符")
        length = os.fstat(stream.fileno()).st_size
        for field in (">I", ">I", ">I" if version == 1 else ">Q"):
            block, = struct.unpack(field, stream.read(struct.calcsize(field)))
            if stream.tell() + block >= length:
                raise ValueError("PSD 数据段超出文件边界")
            stream.seek(block, os.SEEK_CUR)
        compression, = struct.unpack(">H", stream.read(2))
        remaining = length - stream.tell()
        if compression == 0 and remaining < height * channels * ((width * depth + 7) // 8):
            raise ValueError("PSD 原始像素数据不完整")
        if compression == 1 and remaining <= height * channels * (2 if version == 1 else 4):
            raise ValueError("PSD 行压缩数据不完整")
        if compression > 3 or not remaining:
            raise ValueError("PSD 合成图像数据无效")
    except struct.error as exc:
        raise ValueError("PSD 文件不完整") from exc


def _check_png(stream: BinaryIO, size: tuple[int, int], bbox: list[int]) -> None:
    try:
        with Image.open(stream, formats=["PNG"]) as image:
            if image.size != size or image.mode != "RGBA" or image.is_animated:
                raise ValueError("图层须为画布同尺寸的静态 RGBA PNG")
            image.verify()
        stream.seek(0)
        with Image.open(stream, formats=["PNG"]) as image:
            if image.getbbox(alpha_only=True) != tuple(bbox):
                raise ValueError("PNG 的非透明像素边界与 bbox 不符")
    except (Image.DecompressionBombError, SyntaxError, OSError, struct.error) as exc:
        raise ValueError("PNG 文件损坏或无法解码") from exc


def _geometry(mesh: dict, bbox: list[int]) -> dict:
    try:
        vertices = _parse_vertices(mesh.pop("vertices", None), "vertices")
        faces = _parse_triangles(mesh.pop("triangles", None), len(vertices))
    except ValueError as exc:
        raise ValueError("顶点坐标或三角形索引无效") from exc
    bounds = [op(point[axis] for point in vertices) for op in (min, max) for axis in (0, 1)]
    if bounds != bbox:
        raise ValueError("网格范围与图层 bbox 不符")

    # Link numbers each alpha island independently. Count connected vertices
    # rather than assuming its saved component count is correct.
    parents = {}

    def root(index: int) -> int:
        parents.setdefault(index, index)
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    minimum, maximum = math.inf, 0.0
    seen = set()
    for i, j, k in faces:
        indices = tuple(sorted((i, j, k)))
        if indices in seen:
            raise ValueError("存在重复三角形")
        seen.add(indices)
        a, b, c = vertices[i], vertices[j], vertices[k]
        area = _signed_area2(a, b, c, "triangle")
        if area <= 0:
            raise ValueError("三角形有向面积须为正")
        longest = max((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 for p, q in ((a, b), (b, c), (c, a)))
        minimum, maximum = min(minimum, area), max(maximum, longest / area)
        if maximum >= 14:
            raise ValueError("三角形长宽比须小于 14")
        component = root(i)
        parents[root(j)] = component
        parents[root(k)] = component
    if len(parents) != len(vertices):
        raise ValueError("网格存在孤立顶点")
    return {
        "vertices": len(vertices), "triangles": len(faces),
        "components": sum(i == parent for i, parent in parents.items()),
        "min_signed_area2": minimum, "max_aspect_ratio": maximum,
    }


def _check_layer(folder: Path, layer: dict, number: int, size: tuple[int, int]) -> None:
    try:
        _layer_path(layer)
    except ValueError as exc:
        raise ValueError("图层名称、分组、可见性或网格路径无效") from exc
    png, mesh_name = f"layers/{number:04d}.png", f"meshes/{number:04d}.json"
    if layer.get("png") != png or layer["mesh"] != mesh_name:
        raise ValueError(f"文件路径须为 {png} 和 {mesh_name}")
    opacity, mode = layer.get("opacity"), layer.get("blend_mode")
    if (type(opacity) is not int or not 0 <= opacity <= 255
            or not isinstance(layer.get("clipping"), bool) or not isinstance(mode, str) or not mode.strip()):
        raise ValueError("图层透明度、剪贴或混合模式无效")
    bbox = layer.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4 or any(type(n) is not int for n in bbox):
        raise ValueError("bbox 须包含四个整数")
    with _read(folder / png, _digest(layer, "png_sha256")) as stream:
        _check_png(stream, size, bbox)
    mesh = _read_json(folder / mesh_name, _digest(layer, "mesh_sha256"))
    if mesh.get("name") != layer["name"] or _size(mesh) != size:
        raise ValueError("网格名称或画布尺寸与图层不符")
    actual = _geometry(mesh, bbox)
    if mesh.get("stats") != layer.get("stats"):
        raise ValueError("网格统计与清单不符")
    for stats in (layer.get("stats"), mesh.get("stats")):
        if not isinstance(stats, dict):
            raise ValueError("缺少网格统计")
        for key, expected in actual.items():
            value = stats.get(key)
            valid = type(value) is int and expected == value
            if type(expected) is float and type(value) is float:
                valid = math.isclose(value, expected)
            if not valid:
                raise ValueError(f"网格统计 {key} 与实测值不符")


def load_project(path: Path) -> dict:
    """Verify a Link project in place and return the original manifest."""
    path = _json_path(path)
    project = _read_json(path)
    if project.get("format") != "live2d-link.project.v1" or project.get("psd") != "avatar.psd":
        raise ValueError("需要 Live2D Link v1 项目和同目录的 avatar.psd")
    status, warnings = project.get("status"), project.get("warnings")
    if not isinstance(status, str) or not status.strip():
        raise ValueError("项目缺少审核状态")
    if not isinstance(warnings, list) or not all(isinstance(item, str) for item in warnings):
        raise ValueError("项目提示列表无效")
    layers = project.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("项目缺少图层")
    size = _size(project)
    digest = _digest(project, "psd_sha256")
    source = project.get("source")
    if not isinstance(source, dict) or source.get("kind") not in ("psd", "layout", "colab"):
        raise ValueError("项目来源无效")
    original = _digest(source, "sha256")
    if source["kind"] == "psd" and original != digest:
        raise ValueError("PSD 与来源摘要不一致")
    if source["kind"] == "colab":
        _digest(source, "plan_sha256")
    if "character_sha256" in project:
        _digest(project, "character_sha256")
    with _read(path.parent / "avatar.psd", digest) as stream:
        _check_psd(stream, size)
    for number, layer in enumerate(layers, 1):
        try:
            _check_layer(path.parent, layer, number, size)
        except ValueError as exc:
            raise ValueError(f"第 {number} 层校验失败，{exc}") from exc
    return project


def _export(path: Path, model: dict) -> int:
    path = _json_path(path)
    _check_parents(path)
    try:
        matrix = pose_matrix(model.get("parameters"))
    except ValueError as exc:
        raise ValueError("快照参数无效，请检查 ID、范围和默认值") from exc
    pending = NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
    temp = Path(pending.name)
    try:
        with pending:
            json.dump(matrix, pending, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        # Windows rename and POSIX hardlink both refuse an existing destination.
        if os.name == "nt":
            temp.rename(path)
        else:
            path.hardlink_to(temp)
    finally:
        temp.unlink(missing_ok=True)
    return len(matrix["poses"])


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.exit(2, "请检查参数，运行 python -m cubism_private.project --help 查看用法\n")


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(
        prog="python -m cubism_private.project",
        description="离线校验 Link 项目，对照 Cubism 模型快照并导出姿态矩阵。",
        allow_abbrev=False, add_help=False,
    )
    args = parser.add_argument_group("参数")
    args.add_argument("project", type=Path, metavar="project.json", help="Link 项目清单")
    args.add_argument("--model", type=Path, metavar="inspect.json", help="Cubism 模型检查快照")
    args.add_argument("--poses", type=Path, metavar="poses.json", help="导出到新文件，需要 --model")
    args.add_argument("-h", "--help", action="help", help="显示用法")
    options = parser.parse_args(argv)
    try:
        if options.poses and not options.model:
            raise ValueError("--poses 需要同时提供 --model")
        project = load_project(options.project)
        layers = project["layers"]
        report = {
            "status": project["status"], "warnings": len(project["warnings"]),
            "width": project["width"], "height": project["height"], "layers": len(layers),
            "triangles": sum(layer["stats"]["triangles"] for layer in layers),
        }
        if options.model:
            model = _read_json(_json_path(options.model))
            try:
                match = match_layers(layers, model)
            except (ValueError, AttributeError) as exc:
                raise ValueError("Cubism 模型快照的网格清单或编辑器状态无效") from exc
            report.update(ready=match["ready"], issues=match["issues"])
            for key in ("matched", "missing", "ambiguous", "extra"):
                report[key] = len(match[key])
            if options.poses:
                report["poses"] = _export(options.poses, model)
    except (ValueError, OSError) as exc:
        if isinstance(exc, FileExistsError):
            message = "姿态文件已存在，请指定新文件"
        elif isinstance(exc, OSError):
            message = "无法导出姿态矩阵，请检查目录和写入权限"
        else:
            message = str(exc)
        print(json.dumps({"error": message}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(report, separators=(",", ":")))
    return 0 if report.get("ready", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
