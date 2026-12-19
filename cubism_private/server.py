"""Expose a single local editor to one MCP client over stdio."""

import base64
from typing import TYPE_CHECKING, Annotated, Any

from anyio import CapacityLimiter, to_thread
from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, ToolAnnotations
from pydantic import Field

from .preview import capture_preview

if TYPE_CHECKING:
    from .adapter import PrivateCubism

Identifier = Annotated[str, Field(min_length=1)]
Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
AxisKeys = Annotated[list[Number], Field(min_length=3, max_length=9)]
Vertex = Annotated[list[Number], Field(min_length=2, max_length=2)]
Vertices = Annotated[list[Vertex], Field(min_length=1)]
ReadLimit = Annotated[int, Field(ge=1, le=512, strict=True)]
ReadOffset = Annotated[int, Field(ge=0, strict=True)]
ImageSize = Annotated[int, Field(ge=1, le=1024, strict=True)]

READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
EDIT = ToolAnnotations(readOnlyHint=False, openWorldHint=False)


def make_server(editor: "PrivateCubism") -> FastMCP:
    server = FastMCP(
        "cubism-private",
        instructions=(
            "Inspect the editor and active model first. Use IDs returned by the editor. "
            "Read the target mesh again after binding or changing its keyforms. "
            "Save the intended workspace file explicitly after verifying edits."
        ),
        log_level="WARNING",
    )
    # The editor has one active selection. Keep a complete adapter operation
    # together, while still letting the MCP transport process protocol messages.
    serial = CapacityLimiter(1)

    async def call(method, *args):
        return await to_thread.run_sync(method, *args, limiter=serial)

    @server.tool(annotations=READ)
    async def cubism_status() -> dict[str, Any]:
        """Check the local launcher and editor bridge."""
        return await call(editor.status)

    @server.tool(annotations=EDIT)
    async def cubism_launch(project_path: str | None = None) -> dict[str, Any]:
        """Start the configured local editor, optionally with a workspace PSD or CMO3."""
        return await call(editor.launch, project_path)

    @server.tool(annotations=READ)
    async def cubism_inspect_model() -> dict[str, Any]:
        """Read the active document, model, meshes and parameter identifiers."""
        return await call(editor.inspect_model)

    @server.tool(annotations=READ)
    async def cubism_check_project(manifest: Identifier, compare_active: bool = False) -> dict[str, Any]:
        """Verify a Link project.json and optionally match layers to the current managed model."""
        return await call(editor.check_project, manifest, compare_active)

    @server.tool(annotations=READ)
    async def cubism_read_mesh(
        document_id: Identifier,
        model_id: Identifier,
        mesh_id: Identifier,
        offset: ReadOffset = 0,
        limit: ReadLimit = 128,
        snapshot_id: Identifier | None = None,
    ) -> dict[str, Any]:
        """Read a page of vertices, keyforms and the snapshot identifier for this mesh."""
        return await call(editor.read_mesh, document_id, model_id, mesh_id, offset, limit, snapshot_id)

    @server.tool(annotations=EDIT)
    async def cubism_bind_axis(
        project_path: Identifier,
        document_id: Identifier,
        model_id: Identifier,
        mesh_id: Identifier,
        parameter_id: Identifier,
        keys: AxisKeys,
    ) -> dict[str, Any]:
        """Bind an unbound mesh to one existing normal parameter, including default and keys on both sides."""
        return await call(
            editor.bind_axis, project_path, document_id, model_id, mesh_id, parameter_id, keys
        )

    @server.tool(annotations=EDIT)
    async def cubism_write_keyform(
        project_path: Identifier,
        document_id: Identifier,
        model_id: Identifier,
        mesh_id: Identifier,
        snapshot_id: Identifier,
        form_guid: Identifier,
        positions: Vertices,
    ) -> dict[str, Any]:
        """Update one keyform from its observed snapshot using all vertices in mesh order."""
        return await call(
            editor.write_keyform, project_path, document_id, model_id, mesh_id,
            snapshot_id, form_guid, positions,
        )

    @server.tool(annotations=EDIT)
    async def cubism_save(
        project_path: Identifier, document_id: Identifier, model_id: Identifier,
        handoff_to_gui: bool = False,
    ) -> dict[str, Any]:
        """Save the private CMO3 copy. Set handoff_to_gui before GUI Warp edits to lock mesh writes permanently."""
        return await call(editor.save, project_path, document_id, model_id, handoff_to_gui)

    @server.tool(annotations=READ, structured_output=False)
    async def cubism_preview(
        document_id: Identifier, model_id: Identifier, width: ImageSize = 512, height: ImageSize = 512
    ) -> ImageContent:
        """Capture the active model render as an inline PNG image."""
        data = await call(capture_preview, editor, document_id, model_id, width, height)
        return ImageContent(type="image", mimeType="image/png", data=base64.b64encode(data).decode("ascii"))

    return server


def main() -> None:
    from .adapter import PrivateCubism

    editor = PrivateCubism()
    try:
        make_server(editor).run(transport="stdio")
    finally:
        editor.close()
