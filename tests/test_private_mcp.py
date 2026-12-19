"""Exercise the public stdio entry point and transport-specific tool behavior."""

import asyncio
import base64
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp.exceptions import ToolError

from cubism_private import server
from cubism_private.adapter import PrivateCubism


def test_stale_pid_at_reused_port_cannot_claim_working_copy(tmp_path, monkeypatch):
    editor = PrivateCubism()
    editor.source = tmp_path / "source.cmo3"
    editor.working = tmp_path / "unique.cmo3"
    editor._launcher_proc = Mock(pid=123)
    editor._launcher_proc.poll.return_value = None
    active = {"documentId": "doc", "modelId": "model"}
    bridge = Mock(identity=(50, "earlier", 43123))
    bridge.call.return_value = {"state": {
        "activeDocument": active,
        "project": {"name": editor.working.name, "documents": [active]},
    }}
    monkeypatch.setattr("cubism_private.adapter._started_by", lambda pid, parent: (pid, parent) == (51, 123))
    assert not editor._observe(bridge)[1]
    bridge.identity = (51, "current", 43123)
    assert editor._observe(bridge)[1]
    bridge.identity = (52, "another", 43123)
    assert not editor._observe(bridge)[1]


def test_stdio_discovery_and_read_only_call(tmp_path):
    async def run():
        # Keep the stdio exercise offline, even when a real editor is active.
        params = StdioServerParameters(
            command=sys.executable, args=["-B", "-m", "cubism_private"],
            cwd=Path(__file__).resolve().parents[1],
            env={
                "AIMAX_WORKSPACE": str(tmp_path / "projects"),
                "AIMAX_TURBOISM_ROOT": str(tmp_path / "portable"),
                "AIMAX_CUBISM_ROOT": str(tmp_path / "editor"),
            },
        )
        async with (
            stdio_client(params) as (reader, writer),
            ClientSession(reader, writer) as client,
        ):
            info = await client.initialize()
            assert info.serverInfo.name == "cubism-private"
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            assert set(tools) == {
                "cubism_status", "cubism_launch", "cubism_inspect_model", "cubism_read_mesh",
                "cubism_bind_axis", "cubism_write_keyform", "cubism_preview", "cubism_save",
                "cubism_check_project",
            }
            assert tools["cubism_preview"].annotations.readOnlyHint
            assert tools["cubism_check_project"].annotations.readOnlyHint
            assert not tools["cubism_bind_axis"].annotations.readOnlyHint
            status = await client.call_tool("cubism_status", {})
            assert not status.isError
            assert isinstance(status.structuredContent, dict)
            assert status.structuredContent["connected"] is False
            assert Path(status.structuredContent["workspace"]) == tmp_path / "projects"
            bad = await client.call_tool("cubism_write_keyform", {"positions": [[0, 1]]})
            assert bad.isError

    asyncio.run(asyncio.wait_for(run(), timeout=45))


def test_project_inspection_flags_a_different_source_directory(tmp_path, monkeypatch):
    editor = PrivateCubism()
    manifest = tmp_path / "project.json"
    monkeypatch.setattr(editor, "_file", lambda path: manifest)
    monkeypatch.setattr("cubism_private.project.load_project", lambda path: {
        "psd": "avatar.psd", "width": 100, "height": 200, "warnings": [],
        "layers": [{"name": "Coat", "groups": [], "visible": True, "mesh": "meshes/0001.json",
                    "stats": {"triangles": 3}}],
    })
    active = {"documentId": "doc", "modelId": "model", "kind": "MODEL"}
    model = {"state": {"project": {"documents": [active]}, "activeDocument": active,
                       "authoringState": active}, "managed": True,
             "meshes": [{"id": "real-mesh-id", "name": "Coat"}], "parameters": []}
    inspect = Mock(return_value=model)
    monkeypatch.setattr(editor, "inspect_model", inspect)
    assert editor.check_project(str(manifest))["triangles"] == 3
    inspect.assert_not_called()
    editor.source = tmp_path / "other" / "different.cmo3"
    assert editor.check_project(str(manifest), True)["match"]["ready"] is False
    editor.source = tmp_path / "coat.cmo3"
    match = editor.check_project(str(manifest), True)["match"]
    assert match["ready"] and match["matched"][0]["mesh_id"] == "real-mesh-id"


def test_preview_sends_native_image_block(monkeypatch):
    controller = Mock()
    png = b"\x89PNG\r\n\x1a\n"
    capture = Mock(return_value=png)
    monkeypatch.setattr(server, "capture_preview", capture)
    local = server.make_server(controller)
    blocks = asyncio.run(local.call_tool("cubism_preview", {"document_id": "D", "model_id": "M"}))
    capture.assert_called_once_with(controller, "D", "M", 512, 512)
    assert len(blocks) == 1
    assert blocks[0].type == "image"
    assert blocks[0].mimeType == "image/png"
    assert base64.b64decode(blocks[0].data, validate=True) == png


def test_invalid_vertex_shape_never_reaches_editor():
    controller = Mock()
    local = server.make_server(controller)
    with pytest.raises(ToolError):
        asyncio.run(local.call_tool("cubism_write_keyform", {
            "project_path": "work.cmo3", "document_id": "D", "model_id": "M",
            "mesh_id": "face", "form_guid": "form", "snapshot_id": "snapshot",
            "positions": [[0.0, 1.0, 2.0]],
        }))
    controller.write_keyform.assert_not_called()
