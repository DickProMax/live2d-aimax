from __future__ import annotations

import hashlib
import os
import re
import secrets
import stat
from pathlib import Path

_WORKING_NAME_RE = re.compile(r"^cubism-[0-9a-f]{32}\.cmo3$")
_KIND_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_STEM_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]")
_CHUNK_SIZE = 1024 * 1024
_O_BINARY = getattr(os, "O_BINARY", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_REPARSE_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)


def _is_link_or_reparse(st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    if _REPARSE_ATTR and (getattr(st, "st_file_attributes", 0) & _REPARSE_ATTR):
        return True
    if getattr(st, "st_reparse_tag", 0):
        return True
    return False


def _lstat_or_value_error(path: Path, label: str) -> os.stat_result:
    try:
        return os.lstat(path)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ValueError(f"{label} does not exist: {path}") from exc


def _check_chain_inside_workspace(
    path: Path,
    ws_real: Path,
    ws_real_st: os.stat_result,
    ws_abs: Path,
    label: str,
) -> None:
    ws_abs_norm = os.path.normcase(str(ws_abs))
    ws_real_norm = os.path.normcase(str(ws_real))
    cur = path.absolute()
    while True:
        cur_norm = os.path.normcase(str(cur))
        if cur_norm == ws_abs_norm or cur_norm == ws_real_norm:
            return
        st = _lstat_or_value_error(cur, label)
        if _is_link_or_reparse(st):
            raise ValueError(f"{label} traverses symlink or reparse point: {cur}")
        if cur.name != ".." and os.path.samestat(st, ws_real_st):
            return
        parent = cur.parent
        if parent == cur:
            raise ValueError(f"{label} is outside workspace: {path}")
        cur = parent


def require_managed(workspace: Path, source: Path, working: Path) -> None:
    workspace = Path(workspace)
    source = Path(source)
    working = Path(working)

    try:
        ws_real = workspace.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ValueError(f"workspace does not exist: {workspace}") from exc
    ws_real_st = _lstat_or_value_error(ws_real, "workspace")
    if not stat.S_ISDIR(ws_real_st.st_mode):
        raise ValueError(f"workspace must be a directory: {workspace}")
    ws_abs = workspace.absolute()

    source_st = _lstat_or_value_error(source, "source")
    if _is_link_or_reparse(source_st) or not stat.S_ISREG(source_st.st_mode):
        raise ValueError(f"source must be a real regular file: {source}")
    if source_st.st_size <= 0:
        raise ValueError(f"source must be non-empty: {source}")
    if source.suffix.lower() != ".cmo3":
        raise ValueError(f"source must be a .cmo3 file: {source}")

    working_parent_st = _lstat_or_value_error(working.parent, "working directory")
    if _is_link_or_reparse(working_parent_st) or not stat.S_ISDIR(working_parent_st.st_mode):
        raise ValueError(f"working directory must be a real directory: {working.parent}")

    working_st = _lstat_or_value_error(working, "working")
    if _is_link_or_reparse(working_st) or not stat.S_ISREG(working_st.st_mode):
        raise ValueError(f"working must be a real regular file: {working}")
    if working_st.st_size <= 0:
        raise ValueError(f"working must be non-empty: {working}")
    if working_st.st_nlink != 1:
        raise ValueError(f"working must not have multiple hardlinks: {working}")
    if not _WORKING_NAME_RE.fullmatch(working.name):
        raise ValueError(f"working filename is invalid: {working.name}")

    _check_chain_inside_workspace(source, ws_real, ws_real_st, ws_abs, "source")
    _check_chain_inside_workspace(working, ws_real, ws_real_st, ws_abs, "working")

    try:
        source_real = source.resolve(strict=True)
        working_real = working.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ValueError("managed path could not be resolved") from exc

    if not source_real.is_relative_to(ws_real):
        raise ValueError(f"source escapes workspace: {source}")
    if not working_real.is_relative_to(ws_real):
        raise ValueError(f"working escapes workspace: {working}")
    if source_real == working_real or os.path.samestat(source_st, working_st):
        raise ValueError("source and working must be distinct files")

    expected_dir = source_real.parent / "mcp-edits"
    if working.parent.name != "mcp-edits" or working_real.parent != expected_dir:
        raise ValueError(f"working must reside in {source.parent / 'mcp-edits'}")
    expected_dir_st = _lstat_or_value_error(source.parent / "mcp-edits", "mcp-edits directory")
    if _is_link_or_reparse(expected_dir_st) or not os.path.samestat(working_parent_st, expected_dir_st):
        raise ValueError("working directory does not match source mcp-edits directory")


def _ensure_safe_backup_root(backup_root: Path) -> None:
    root = backup_root.absolute()
    missing: list[Path] = []
    cur = root
    while True:
        try:
            st = os.lstat(cur)
            break
        except FileNotFoundError:
            parent = cur.parent
            if parent == cur:
                raise ValueError(f"backup_root has no existing ancestor: {backup_root}")
            missing.append(cur)
            cur = parent

    if _is_link_or_reparse(st) or not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"backup_root ancestor is not a real directory: {cur}")

    if not missing and cur.parent != cur and cur.parent.parent != cur.parent.parent.parent:
        try:
            parent_st = os.lstat(cur.parent)
        except FileNotFoundError as exc:
            raise ValueError(f"backup_root parent missing: {cur.parent}") from exc
        if _is_link_or_reparse(parent_st) or not stat.S_ISDIR(parent_st.st_mode):
            raise ValueError(f"backup_root parent is redirected: {cur.parent}")

    for part in reversed(missing):
        try:
            os.mkdir(part)
        except FileExistsError:
            pass
        part_st = os.lstat(part)
        if _is_link_or_reparse(part_st) or not stat.S_ISDIR(part_st.st_mode):
            raise ValueError(f"backup_root component is not a real directory: {part}")

    final_st = os.lstat(root)
    if _is_link_or_reparse(final_st) or not stat.S_ISDIR(final_st.st_mode):
        raise ValueError(f"backup_root must be a real directory: {backup_root}")


def _hash_fd(fd: int) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    while True:
        chunk = os.read(fd, _CHUNK_SIZE)
        if not chunk:
            break
        digest.update(chunk)
        total += len(chunk)
    return digest.hexdigest(), total


def backup_before_write(working: Path, backup_root: Path) -> Path:
    working = Path(working)
    backup_root = Path(backup_root)

    before_path_st = os.lstat(working)
    if _is_link_or_reparse(before_path_st) or not stat.S_ISREG(before_path_st.st_mode):
        raise ValueError(f"working must be a real regular file: {working}")
    if before_path_st.st_size <= 0:
        raise ValueError(f"working must be non-empty: {working}")
    if working.suffix.lower() != ".cmo3":
        raise ValueError(f"working must be a .cmo3 file: {working}")

    _ensure_safe_backup_root(backup_root)

    src_fd: int | None = None
    dst_fd: int | None = None
    ver_fd: int | None = None
    created_dest: Path | None = None

    try:
        src_fd = os.open(working, os.O_RDONLY | _O_BINARY | _O_NOFOLLOW)
        before_fd_st = os.fstat(src_fd)
        if not stat.S_ISREG(before_fd_st.st_mode) or not os.path.samestat(before_path_st, before_fd_st):
            raise ValueError(f"working changed or is not a real regular file: {working}")
        if before_fd_st.st_size != before_path_st.st_size or before_fd_st.st_size <= 0:
            raise ValueError(f"working size invalid or changed: {working}")

        root_st = os.lstat(backup_root)
        if _is_link_or_reparse(root_st) or not stat.S_ISDIR(root_st.st_mode):
            raise ValueError(f"backup_root must be a real directory: {backup_root}")

        stem = _STEM_SAFE_RE.sub("_", working.stem) or "backup"
        dest: Path | None = None
        for _ in range(32):
            candidate = backup_root / f"{stem}.{secrets.token_hex(16)}.cmo3"
            try:
                dst_fd = os.open(
                    candidate,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY,
                    0o600,
                )
            except FileExistsError:
                continue
            dest = candidate
            created_dest = candidate
            break
        if dst_fd is None or dest is None:
            raise ValueError("failed to allocate unique backup filename")

        created_st = os.fstat(dst_fd)

        copy_hasher = hashlib.sha256()
        copied = 0
        while True:
            chunk = os.read(src_fd, _CHUNK_SIZE)
            if not chunk:
                break
            view = memoryview(chunk)
            written = 0
            while written < len(view):
                n = os.write(dst_fd, view[written:])
                if n <= 0:
                    raise OSError("short write during backup")
                written += n
            copy_hasher.update(chunk)
            copied += len(chunk)

        os.fsync(dst_fd)
        os.close(dst_fd)
        dst_fd = None

        if copied != before_fd_st.st_size:
            raise ValueError("source size changed during backup")

        after_fd_st = os.fstat(src_fd)
        after_path_st = os.lstat(working)
        if _is_link_or_reparse(after_path_st) or not os.path.samestat(before_fd_st, after_path_st):
            raise ValueError("source path changed during backup")
        if (
            after_fd_st.st_size != before_fd_st.st_size
            or after_fd_st.st_mtime_ns != before_fd_st.st_mtime_ns
            or after_path_st.st_size != before_fd_st.st_size
            or after_path_st.st_mtime_ns != before_fd_st.st_mtime_ns
        ):
            raise ValueError("source modified during backup")

        os.lseek(src_fd, 0, os.SEEK_SET)
        src_verify_digest, src_verify_size = _hash_fd(src_fd)
        os.close(src_fd)
        src_fd = None

        copy_digest = copy_hasher.hexdigest()
        if src_verify_size != copied or src_verify_digest != copy_digest:
            raise ValueError("source content changed during backup")

        dest_path_st = os.lstat(dest)
        if _is_link_or_reparse(dest_path_st) or not os.path.samestat(created_st, dest_path_st):
            raise ValueError("backup file was replaced during verification")

        ver_fd = os.open(dest, os.O_RDONLY | _O_BINARY | _O_NOFOLLOW)
        ver_fd_st = os.fstat(ver_fd)
        if not os.path.samestat(created_st, ver_fd_st):
            raise ValueError("backup file mismatch during verification")
        dst_digest, dst_size = _hash_fd(ver_fd)
        os.close(ver_fd)
        ver_fd = None

        if dst_size != copied or dst_digest != copy_digest:
            raise ValueError("backup SHA-256 verification failed")

        return dest
    except BaseException:
        for fd in (ver_fd, dst_fd, src_fd):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if created_dest is not None:
            try:
                os.unlink(created_dest)
            except OSError:
                pass
        raise


def _handoff_marker(working: Path) -> Path:
    working = Path(working)
    name = working.name
    if not name or name in (".", ".."):
        raise ValueError(f"invalid working file path: {working}")
    return working.parent / f"{name}.handoff.lock"


def _has_handoff_marker(path: Path) -> bool:
    path = Path(path)
    marker = _handoff_marker(path)
    try:
        parent_st = os.lstat(path.parent)
    except FileNotFoundError:
        return False
    if _is_link_or_reparse(parent_st) or not stat.S_ISDIR(parent_st.st_mode):
        raise ValueError(f"invalid directory for handoff marker: {path.parent}")
    try:
        os.lstat(marker)
    except FileNotFoundError:
        return False
    return True


def lock_handoff(working: Path) -> None:
    working = Path(working)
    marker = _handoff_marker(working)
    parent_st = os.lstat(working.parent)
    if _is_link_or_reparse(parent_st) or not stat.S_ISDIR(parent_st.st_mode):
        raise ValueError(f"working directory must be a real directory: {working.parent}")
    try:
        working_st = os.lstat(working)
    except FileNotFoundError:
        working_st = None
    if working_st is not None and _is_link_or_reparse(working_st):
        raise ValueError(f"working cannot be a symlink or junction: {working}")

    try:
        fd = os.open(
            marker,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY,
            0o600,
        )
    except FileExistsError:
        existing_st = os.lstat(marker)
        if _is_link_or_reparse(existing_st) or not stat.S_ISREG(existing_st.st_mode):
            raise ValueError(f"invalid existing handoff marker: {marker}")
        return
    try:
        os.write(fd, b"handoff_locked=1\n")
        os.fsync(fd)
    finally:
        os.close(fd)


def check_handoff(working: Path) -> None:
    if _has_handoff_marker(working):
        raise ValueError(f"handoff lock active for {working}")


def inherit_handoff(source: Path, working: Path) -> None:
    if _has_handoff_marker(source):
        lock_handoff(working)


def _is_warp_kind(kind: str) -> bool:
    return bool(_KIND_RE.fullmatch(kind)) and "warp" in kind.lower()


def _is_deformer_kind(kind: str) -> bool:
    if not _KIND_RE.fullmatch(kind):
        return False
    low = kind.lower()
    return "rotation" in low or "deformer" in low


def _parse_hierarchy(hierarchy: dict) -> tuple[bool, dict[str, list[dict]]]:
    if not isinstance(hierarchy, dict):
        raise ValueError("hierarchy must be a dict")
    if hierarchy.get("ok") is not True:
        raise ValueError("hierarchy ok must be True")
    if hierarchy.get("availability") != "AVAILABLE":
        raise ValueError("hierarchy availability must be AVAILABLE")
    root = hierarchy.get("root")
    if not isinstance(root, dict):
        raise ValueError("hierarchy root must be a dict")

    for key in ("kind", "id", "parentId", "children"):
        if key not in root:
            raise ValueError(f"root missing required key: {key}")
    if root["kind"] != "MODEL":
        raise ValueError(f"root kind must be MODEL, got {root['kind']!r}")
    if not isinstance(root["id"], str) or not root["id"].strip():
        raise ValueError("root id must be a non-empty string")
    if root["parentId"] is not None:
        raise ValueError("root parentId must be None")
    if not isinstance(root["children"], list):
        raise ValueError("root children must be a list")

    has_warp = False
    art_meshes: dict[str, list[dict]] = {}
    seen_objs: set[int] = {id(root)}
    stack: list[tuple[object, str, list[dict]]] = [
        (child, root["id"], [root]) for child in reversed(root["children"])
    ]

    while stack:
        node, expected_parent_id, ancestors = stack.pop()
        if not isinstance(node, dict):
            raise ValueError("hierarchy node must be a dict")
        obj_id = id(node)
        if obj_id in seen_objs:
            raise ValueError("hierarchy contains cyclic or aliased node reference")
        seen_objs.add(obj_id)

        for key in ("kind", "id", "parentId", "children"):
            if key not in node:
                raise ValueError(f"hierarchy node missing required key: {key}")

        kind = node["kind"]
        node_id = node["id"]
        parent_id = node["parentId"]
        children = node["children"]

        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("hierarchy node kind must be a non-empty string")
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError("hierarchy node id must be a non-empty string")
        if not isinstance(parent_id, str) or parent_id != expected_parent_id:
            raise ValueError(
                f"node {node_id!r} parentId {parent_id!r} != {expected_parent_id!r}"
            )
        if not isinstance(children, list):
            raise ValueError(f"node {node_id!r} children must be a list")

        if kind == "MODEL":
            raise ValueError("nested MODEL node is not allowed")
        if _is_warp_kind(kind):
            has_warp = True
        elif kind == "ART_MESH":
            if node_id in art_meshes:
                raise ValueError(f"duplicate ART_MESH id: {node_id}")
            art_meshes[node_id] = [*ancestors, node]
        elif kind == "PART" or _is_deformer_kind(kind):
            pass
        else:
            raise ValueError(f"unsupported hierarchy node kind: {kind!r}")

        next_ancestors = [*ancestors, node]
        for child in reversed(children):
            stack.append((child, node_id, next_ancestors))

    return has_warp, art_meshes


def verify_hierarchy(
    hierarchy: dict,
    working: Path,
    mesh_id: str | None = None,
    parent: dict | None = None,
) -> None:
    working = Path(working)
    if mesh_id is None and parent is None:
        has_warp, _ = _parse_hierarchy(hierarchy)
        if has_warp:
            lock_handoff(working)
        return

    if mesh_id is None or not isinstance(mesh_id, str) or not mesh_id.strip():
        raise ValueError("mesh_id must be a non-empty string for mesh writes")

    check_handoff(working)
    has_warp, art_meshes = _parse_hierarchy(hierarchy)

    if has_warp:
        lock_handoff(working)
        raise ValueError("warp node detected; working copy permanently locked for handoff")

    if not isinstance(parent, dict):
        raise ValueError("parent row must be a dict")
    if "ok" in parent and parent["ok"] is not True:
        raise ValueError("parent row ok must be True")
    if "availability" in parent and parent["availability"] != "AVAILABLE":
        raise ValueError("parent row availability must be AVAILABLE")
    if parent.get("kind") != "parent_space":
        raise ValueError(f"parent row kind must be 'parent_space', got {parent.get('kind')!r}")
    if "meshId" in parent and parent["meshId"] != mesh_id:
        raise ValueError("parent row meshId does not match target mesh_id")
    if "artMeshId" in parent and parent["artMeshId"] != mesh_id:
        raise ValueError("parent row artMeshId does not match target mesh_id")

    parent_part_id = parent.get("parentPartId")
    if not isinstance(parent_part_id, str) or not parent_part_id.strip():
        raise ValueError("parent row must include non-empty parentPartId")
    if "parentDeformerId" not in parent or parent["parentDeformerId"] is not None:
        raise ValueError("parent row must explicitly include null parentDeformerId")

    if mesh_id not in art_meshes:
        raise ValueError(f"target ART_MESH not found: {mesh_id}")

    chain = art_meshes[mesh_id]
    ancestors = chain[1:-1]
    if not ancestors:
        raise ValueError(f"target ART_MESH {mesh_id!r} must have a PART ancestor below MODEL")
    for anc in ancestors:
        if anc["kind"] != "PART":
            raise ValueError(
                f"target ART_MESH {mesh_id!r} has non-PART ancestor {anc['id']!r} ({anc['kind']!r})"
            )

    direct_parent = ancestors[-1]
    if direct_parent["id"] != parent_part_id:
        raise ValueError(
            f"parentPartId {parent_part_id!r} does not match direct parent {direct_parent['id']!r}"
        )
