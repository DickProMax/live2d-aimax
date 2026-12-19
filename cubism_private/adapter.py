"""Private Cubism controller for the installed Turboism loopback MCP endpoint."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

from . import safety

MANAGED_ROOT = Path(r"D:\AIwork\aimax_projects")
BACKUP_ROOT = Path(r"D:\AIwork\Live2D_Cubism_Backups")


class EditorBridge:
    """Keep the vendor session alive: mesh snapshots belong to that session."""

    def __init__(self, state_dir: Path):
        info = json.loads((state_dir / "mcp-connection.json").read_text(encoding="utf-8-sig"))
        match = re.fullmatch(r"http://127\.0\.0\.1:(\d{1,5})/mcp", info["endpoint"])
        if not match or not 0 < int(match[1]) <= 65535:
            raise ValueError("Expected Turboism's local IPv4 MCP endpoint.")
        self.port = int(match[1])
        self.identity = (info["pid"], info["startedAt"], self.port)
        self.headers = {
            "Authorization": "Bearer " + (state_dir / "mcp.token").read_text().strip(),
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        self.counter = 0
        hello = self.request("initialize", {
            "protocolVersion": "2025-11-25", "capabilities": {},
            "clientInfo": {"name": "cubism-private", "version": "1.0"},
        })
        self.headers["MCP-Protocol-Version"] = hello["protocolVersion"]
        self.request("notifications/initialized", {}, notify=True)

    def request(self, method: str, params: dict, notify: bool = False):
        self.counter += 1
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notify:
            msg["id"] = self.counter
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=25)) as conn:
            conn.request("POST", "/mcp", json.dumps(msg, allow_nan=False).encode(), self.headers)
            resp = conn.getresponse()
            if not 200 <= resp.status < 300:
                raise RuntimeError(f"Cubism bridge returned HTTP {resp.status} for {method}.")
            if method == "initialize":
                session = resp.getheader("MCP-Session-Id")
                if not session:
                    raise RuntimeError("The Cubism bridge did not establish an MCP session.")
                self.headers["MCP-Session-Id"] = session
            data = resp.read(10_000_001)
        if notify:
            return None
        if len(data) > 10_000_000:
            raise ValueError("Editor reply exceeded the response budget.")
        frame = json.loads(data)
        if frame.get("id") != self.counter:
            raise RuntimeError("Cubism bridge response did not match this request.")
        if "error" in frame:
            raise RuntimeError(str(frame["error"].get("message", "Cubism RPC error"))[:1500])
        return frame["result"]

    def call_raw(self, name: str, arguments: dict):
        return self.request("tools/call", {"name": name, "arguments": arguments})

    def call(self, name: str, arguments: dict):
        result = self.call_raw(name, arguments)
        note = next((x["text"] for x in result.get("content", []) if x["type"] == "text"), "")
        if result.get("isError"):
            raise RuntimeError(f"{name}: {note[:1500]}")
        payload = result["structuredContent"] if "structuredContent" in result else json.loads(note)
        if payload.get("ok") is False:
            raise RuntimeError(f"{name}: {str(payload)[:1500]}")
        return payload

    def resource(self, uri):
        result = self.request("resources/read", {"uri": uri})
        return json.loads(result["contents"][0]["text"])

    def close(self):
        with (contextlib.suppress(OSError, http.client.HTTPException),
              contextlib.closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)) as conn):
            conn.request("DELETE", "/mcp", headers=self.headers)
            conn.getresponse().read()


def _fingerprint(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _desktop_environment() -> dict[str, str]:
    # Stdio clients often omit normal Windows desktop environment variables.
    # Restore only machine paths and identity needed by the existing installation.
    environment = os.environ.copy()
    needed = {"PROGRAMDATA", "ALLUSERSPROFILE", "WINDIR", "COMSPEC", "COMPUTERNAME",
              "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "COMMONPROGRAMFILES",
              "COMMONPROGRAMFILES(X86)", "COMMONPROGRAMW6432", "NUMBER_OF_PROCESSORS"}
    block = ctypes.c_void_p()
    userenv = ctypes.windll.userenv
    if not userenv.CreateEnvironmentBlock(ctypes.byref(block), None, False):
        raise ctypes.WinError()
    try:
        address = block.value
        while entry := ctypes.wstring_at(address):
            name, _, value = entry.partition("=")
            if name.upper() in needed:
                environment.setdefault(name.upper(), value)
            address += len(entry.encode("utf-16-le")) + 2
    finally:
        userenv.DestroyEnvironmentBlock(block)
    return environment


def _started_by(editor_pid: int, launcher_pid: int) -> bool:
    # Turboism can reuse the same port before it publishes the new PID file.
    # Pin the model only after the advertised editor belongs to this launch.
    command = (
        f"$next={int(editor_pid)}; $launcher={int(launcher_pid)}; "
        "for ($i=0; $i -lt 12 -and $next -gt 0; $i++) {"
        "if ($next -eq $launcher) { exit 0 }; "
        "$p=Get-CimInstance Win32_Process -Filter ('ProcessId='+$next); "
        "if (!$p) { break }; $next=$p.ParentProcessId }; exit 1"
    )
    return subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW, timeout=10, check=False,
    ).returncode == 0


class PrivateCubism:
    def __init__(self):
        self.workspace = Path(os.environ.get("AIMAX_WORKSPACE", r"D:\AIwork\aimax_projects")).resolve()
        self.cubism = Path(os.environ.get("AIMAX_CUBISM_ROOT", r"D:\app\Live2D Cubism 5.3"))
        self.turboism = Path(os.environ.get("AIMAX_TURBOISM_ROOT",
            r"D:\AIwork\live2d-ai-factory-runtime\tools\turboism\portable"))
        self.launcher = self.turboism / "launch-cubism-turboism.ps1"
        self.state_dir = self.turboism / "state/dev.turboism.plugin.mcp"
        self._lock = threading.RLock()
        self._bridge: EditorBridge | None = None
        self._launcher_proc = None
        self.source: Path | None = None
        self.working: Path | None = None
        self._target: tuple | None = None

    @contextlib.contextmanager
    def bridge(self):
        with self._lock:
            info = json.loads((self.state_dir / "mcp-connection.json").read_text(encoding="utf-8-sig"))
            if self._bridge and (info["pid"], info["startedAt"]) != self._bridge.identity[:2]:
                self._bridge.close()
                self._bridge = None
            if not self._bridge:
                self._bridge = EditorBridge(self.state_dir)
            yield self._bridge

    def close(self):
        with self._lock:
            if self._bridge:
                self._bridge.close()
                self._bridge = None

    def status(self):
        status = {
            "workspace": str(self.workspace), "launcher": str(self.launcher),
            "launcherPresent": self.launcher.is_file(),
            "editorPresent": (self.cubism / "CubismEditor5.bat").is_file(),
            "pluginPresent": (self.turboism / "plugins/dev.turboism.plugin.mcp.jar").is_file(),
            "connected": False,
        }
        try:
            with self.bridge() as br:
                docs = br.call("turboism.documents.read", {})
                status.update(connected=True, activeDocument=docs["state"].get("activeDocument"))
        except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
            status["detail"] = str(exc)
        if self._launcher_proc is not None:
            status["launcherExitCode"] = self._launcher_proc.poll()
        return status

    def _file(self, path: str):
        file = (self.workspace / path).resolve(strict=True)
        if not file.is_relative_to(MANAGED_ROOT) or not file.is_relative_to(self.workspace) or not file.is_file():
            raise ValueError("Choose a file within AIMAX_WORKSPACE.")
        return file

    def launch(self, project_path=None):
        if not self.launcher.is_file() or not (self.cubism / "CubismEditor5.bat").is_file():
            raise FileNotFoundError("Missing configured Cubism 5 launcher or portable Turboism.")
        source = self._file(project_path) if project_path else None
        if source and source.suffix.lower() not in {".psd", ".cmo3"}:
            raise ValueError("An existing workspace .cmo3 or .psd is required.")
        with self._lock:
            if self._launcher_proc and self._launcher_proc.poll() is None:
                if self.source != source:
                    raise RuntimeError("This MCP session already owns a live editor launch.")
                return {"status": "already_launched", "workingPath": str(self.working) if self.working else None}
            opened = source
            if source:
                folder = source.parent / "mcp-edits"
                if folder.resolve() != folder:
                    raise ValueError("Working copy would leave the configured workspace.")
                folder.mkdir(exist_ok=True)
                opened = folder / f"cubism-{uuid.uuid4().hex}{source.suffix.lower()}"
            # The installed launcher ultimately passes this path through a Windows BAT.
            if opened and re.search(r'[&|%!"^<>\r\n]', str(opened)):
                raise ValueError("Project path contains a character unsupported by the Cubism BAT.")
            if opened != source:
                with source.open("rb") as original, opened.open("xb") as copy:
                    shutil.copyfileobj(original, copy)
                if opened.suffix == ".cmo3":
                    safety.require_managed(self.workspace, source, opened)
                    safety.inherit_handoff(source, opened)
            args = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                    "-File", str(self.launcher), "-HomePath", str(self.turboism),
                    "-CubismRoot", str(self.cubism)]
            if opened:
                args.extend(["-ProjectPath", str(opened)])
            self._launcher_proc = subprocess.Popen(
                args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW, env=_desktop_environment(),
            )
            self.source, self.working, self._target = source, opened, None
            return {"status": "starting", "launcherPid": self._launcher_proc.pid,
                    "sourcePath": str(source) if source else None,
                    "workingPath": str(opened) if opened else None}

    def _observe(self, br):
        state = br.call("turboism.documents.read", {})["state"]
        active = state.get("activeDocument") or {}
        identity = (br.identity, active.get("documentId"), active.get("modelId"))
        matched = bool(self.working and self.working.suffix.lower() == ".cmo3"
                       and self.working != self.source and self._launcher_proc
                       and self._launcher_proc.poll() is None
                       and (state.get("project") or {}).get("name") == self.working.name
                       and len((state.get("project") or {}).get("documents", [])) == 1 and all(identity[1:]))
        if matched and self._target is None and _started_by(br.identity[0], self._launcher_proc.pid):
            self._target = identity
        return state, matched and identity == self._target

    def inspect_model(self):
        with self.bridge() as br:
            state, owned = self._observe(br)
            active = state.get("activeDocument") or {}
            result = {"state": state, "managed": owned, "meshes": [], "parameters": []}
            if active.get("modelId"):
                hierarchy = br.resource("turboism://active/model/hierarchy")
                if hierarchy.get("ok") is not True or hierarchy.get("availability") != "AVAILABLE":
                    raise ValueError("Cubism model hierarchy unavailable. Inspect again.")
                nodes = [hierarchy.get("root") or {}]
                while nodes:
                    node = nodes.pop()
                    if node.get("kind") == "ART_MESH":
                        result["meshes"].append({"id": node.get("id"), "name": node.get("name")})
                    nodes.extend(reversed(node.get("children") or []))
                result["parameters"] = br.resource("turboism://active/model/parameters")["parameters"]
                after, still_owned = self._observe(br)
                if (after.get("activeDocument") != active or owned != still_owned
                        or after.get("authoringState") != state.get("authoringState")):
                    raise ValueError("Model changed while reading the hierarchy. Inspect again.")
            return result

    def check_project(self, manifest: str, compare_active: bool = False):
        """Verify the bundle and optionally compare with one live editor snapshot."""
        from .matching import match_layers
        from .poses import pose_matrix
        from .project import load_project

        path = self._file(manifest)
        if path.name != "project.json":
            raise ValueError("Select the Link project.json in your managed workspace.")
        project = load_project(path)
        layers = project["layers"]
        report = {
            "psd": str(path.parent / project["psd"]),
            "width": project["width"], "height": project["height"],
            "layers": len(layers), "warnings": project["warnings"],
            "triangles": sum(layer["stats"]["triangles"] for layer in layers),
        }
        if compare_active:
            with self._lock:
                model = self.inspect_model()
                match = match_layers(layers, model)
                if not self.source or self.source.parent != path.parent:
                    match["issues"].append("different_project_directory")
                    match["ready"] = False
                poses = pose_matrix(model["parameters"])
                report.update(match=match, poseCount=len(poses["poses"]),
                              missingParameters=poses["missing"],
                              missingOptional=poses["missing_optional"])
        return report

    @staticmethod
    def _mesh(br, doc, model, mesh, offset=0, limit=128, snapshot=None):
        args = {"documentId": doc, "modelId": model, "objectId": mesh, "offset": offset, "limit": limit}
        if snapshot:
            args["snapshotId"] = snapshot
        return br.call("turboism.authoring.meshes.read", args)

    def read_mesh(self, document_id, model_id, mesh_id, offset=0, limit=128, snapshot_id=None):
        if not 1 <= limit <= 512 or offset < 0 or (offset and not snapshot_id):
            raise ValueError("Use a 1–512 row page and supply its snapshotId for subsequent pages.")
        with self.bridge() as br:
            return self._mesh(br, document_id, model_id, mesh_id, offset, limit, snapshot_id)

    def _owned(self, br, path, doc, model):
        if self.source is None or self.working is None:
            raise ValueError("No managed Cubism document is open.")
        if self._file(path) not in (self.source, self.working):
            raise ValueError("The path is outside the current managed edit session.")
        safety.require_managed(self.workspace, self.source, self.working)
        state, owned = self._observe(br)
        active = state.get("activeDocument") or {}
        observed = (active.get("documentId"), active.get("modelId"))
        if (doc, model) != observed:
            raise ValueError(f"Expected active document/model {(doc, model)}, found {observed}. Inspect again.")
        if not owned:
            project = state.get("project") or {}
            raise ValueError(f"Working copy identity check failed: expected {self.working.name}, "
                             f"observed {project.get('name')}, document count {len(project.get('documents', []))}, "
                             f"editor identity {br.identity}, pinned {self._target}, "
                             f"launcher exit {self._launcher_proc.poll() if self._launcher_proc else None}.")
        history = state.get("authoringState") or {}
        if state["project"]["documents"][0] != active or active.get("kind") != "MODEL":
            raise ValueError("Document inventory does not identify this active model.")
        if (history.get("documentId"), history.get("modelId")) != (doc, model):
            raise ValueError("No matching authoring history for this document.")
        return history

    def _checkpoint(self, br, path, doc, model, mesh_id=None, snapshot=None, *, handoff=False):
        history = self._owned(br, path, doc, model)
        hierarchy = br.resource("turboism://active/model/hierarchy")
        parent = None
        if mesh_id is not None:
            page = self._mesh(br, doc, model, mesh_id, limit=1, snapshot=snapshot)
            if (not snapshot or page.get("snapshotId") != snapshot or page.get("objectId") != mesh_id
                    or page.get("state") != history or len(page.get("rows", [])) != 1):
                raise ValueError("Mesh snapshot does not match the active model and history.")
            parent = page["rows"][0]
        safety.verify_hierarchy(hierarchy, self.working, mesh_id, parent)
        if handoff:
            safety.lock_handoff(self.working)
        backup = safety.backup_before_write(self.working, BACKUP_ROOT)
        if self._owned(br, path, doc, model) != history:
            raise ValueError("Document changed during the backup. Inspect again.")
        if mesh_id is not None:
            safety.check_handoff(self.working)
        return backup

    def bind_axis(self, project_path, document_id, model_id, mesh_id, parameter_id, keys):
        if not 3 <= len(keys) <= 9 or not all(math.isfinite(k) for k in keys) or keys != sorted(set(keys)):
            raise ValueError("Provide 3–9 finite, strictly increasing keys.")
        with self.bridge() as br:
            self._owned(br, project_path, document_id, model_id)
            scope = {"documentId": document_id, "modelId": model_id}
            params = br.call("turboism.parameters.structure.read", scope)["structure"]["parameters"]
            matches = [p for p in params if p["id"] == parameter_id]
            if len(matches) != 1:
                raise ValueError("Expected a unique existing parameter.")
            page = self._mesh(br, document_id, model_id, mesh_id, limit=1)
            plan = br.call("turboism.authoring.bindings.initialize_plan", {
                **scope, "objectId": mesh_id, "kind": "art_mesh", "authoringSnapshotId": page["snapshotId"],
                "axes": [{"parameterGuid": matches[0]["guid"], "parameterId": parameter_id, "keys": keys}],
            })
            backup = self._checkpoint(br, project_path, document_id, model_id, mesh_id, page["snapshotId"])
            receipt = br.call("turboism.authoring.bindings.initialize", {
                **scope, "operationId": uuid.uuid4().hex, "planId": plan["planId"], "target": plan["target"],
            })
            return {**receipt, "backupPath": str(backup)}

    def write_keyform(self, project_path, document_id, model_id, mesh_id, snapshot_id, form_guid, positions):
        if not 1 <= len(positions) <= 16384 or any(len(p) != 2 or not all(map(math.isfinite, p)) for p in positions):
            raise ValueError("Expected a complete list of finite canvas positions.")
        with self.bridge() as br:
            self._owned(br, project_path, document_id, model_id)
            offset = 0
            count = 0
            cell = None
            while True:
                page = self._mesh(br, document_id, model_id, mesh_id, offset, 512, snapshot_id)
                for row in page["rows"]:
                    if row["kind"] == "source_position":
                        count += 1
                    if row["kind"] == "cell" and row["formGuid"] == form_guid:
                        if cell is not None:
                            raise ValueError("Shared keyforms cannot be edited.")
                        cell = row
                next_offset = page.get("nextOffset")
                if next_offset is None:
                    break
                if next_offset <= offset:
                    raise RuntimeError("Invalid mesh pagination.")
                offset = next_offset
            if cell is None or count != len(positions):
                raise ValueError("The keyform or its vertex count differs from the supplied snapshot.")
            args = {
                "documentId": document_id, "modelId": model_id, "operationId": uuid.uuid4().hex,
                "targets": [{"kind": "art_mesh", "objectId": mesh_id, "snapshotId": snapshot_id,
                             "edits": [{"formGuid": form_guid, "coordinates": cell["coordinates"],
                                        "positions": [{"x": x, "y": y} for x, y in positions]}]}],
            }
            backup = self._checkpoint(br, project_path, document_id, model_id, mesh_id, snapshot_id)
            receipt = br.call("turboism.authoring.keyforms.write", args)
            return {**receipt, "backupPath": str(backup)}

    def save(self, project_path, document_id, model_id, handoff_to_gui=False):
        with self.bridge() as br:
            backup = self._checkpoint(br, project_path, document_id, model_id, handoff=handoff_to_gui)
            file = self.working
            receipt = br.call("turboism.editor_commands.execute", {"kind": "direct", "commandId": "save"})
            before = _fingerprint(backup)
            deadline = time.monotonic() + 5
            while True:
                try:
                    after = _fingerprint(file)
                except (FileNotFoundError, PermissionError):
                    after = None
                if (after and after != before) or time.monotonic() >= deadline:
                    break
                time.sleep(0.2)
            return {"receipt": receipt, "workingPath": str(file), "backupPath": str(backup),
                    "sha256Before": before, "sha256After": after, "fileChanged": bool(after and before != after)}
