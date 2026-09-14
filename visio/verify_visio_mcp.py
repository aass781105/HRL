"""Verify the globally installed Visio MCP server over stdio."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


PYTHON = Path(r"C:\Users\123\.codex\tools\visio-mcp\env\python.exe")
REQUIRED_TOOLS = {
    "create_document",
    "open_document",
    "save_document_as",
    "batch_draw_shapes",
    "batch_connect_shapes",
    "list_shapes",
    "set_shape_format",
    "export_page_as_image",
}


async def call_json(
    session: ClientSession, tool_name: str, arguments: dict[str, Any] | None = None
) -> Any:
    result = await session.call_tool(tool_name, arguments or {})
    if result.isError:
        raise RuntimeError(f"{tool_name} failed: {result.content}")

    text = "".join(
        item.text for item in result.content if getattr(item, "text", None) is not None
    )
    payload = json.loads(text)
    if isinstance(payload, dict) and "error" in payload:
        raise RuntimeError(f"{tool_name} failed: {payload['error']}")
    return payload


async def run_integration_test(session: ClientSession) -> tuple[Path, Path, int]:
    output_dir = Path(__file__).resolve().parent / "mcp_smoke_test"
    output_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    vsdx_path = output_dir / f"visio_mcp_smoke_{stamp}.vsdx"
    png_path = output_dir / f"visio_mcp_smoke_{stamp}.png"

    document_open = False
    try:
        await call_json(session, "create_document")
        document_open = True
        await call_json(
            session, "save_document_as", {"file_path": str(vsdx_path)}
        )
        shape_result = await call_json(
            session,
            "batch_draw_shapes",
            {
                "shapes": json.dumps(
                    [
                        {
                            "id": "source",
                            "type": "rectangle",
                            "x1": 1.0,
                            "y1": 4.0,
                            "x2": 3.0,
                            "y2": 5.0,
                            "text": "Visio MCP",
                        },
                        {
                            "id": "target",
                            "type": "rectangle",
                            "x1": 5.0,
                            "y1": 4.0,
                            "x2": 7.0,
                            "y2": 5.0,
                            "text": "Connected",
                        },
                    ]
                )
            },
        )
        await call_json(
            session,
            "batch_connect_shapes",
            {
                "connections": json.dumps([{"from": "source", "to": "target"}]),
                "ref_map": json.dumps(shape_result["ref_map"]),
            },
        )
        shapes = await call_json(session, "list_shapes")
        await call_json(session, "save_document")
        await call_json(
            session, "export_page_as_image", {"output_path": str(png_path)}
        )
        await call_json(session, "close_document")
        document_open = False
    finally:
        if document_open:
            await session.call_tool("save_document", {})
            await session.call_tool("close_document", {})

    if not vsdx_path.is_file() or vsdx_path.stat().st_size == 0:
        raise RuntimeError(f"Visio file was not created: {vsdx_path}")
    if not png_path.is_file() or png_path.stat().st_size == 0:
        raise RuntimeError(f"PNG export was not created: {png_path}")
    return vsdx_path, png_path, len(shapes)


async def inspect_document(session: ClientSession, file_path: Path) -> int:
    resolved = file_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Visio document not found: {resolved}")

    await call_json(session, "open_document", {"file_path": str(resolved)})
    try:
        shapes = await call_json(session, "list_shapes")
    finally:
        await call_json(session, "close_document")
    return len(shapes)


async def verify(
    integration: bool, document_to_inspect: Path | None = None
) -> None:
    if not PYTHON.is_file():
        raise FileNotFoundError(f"Visio MCP Python runtime not found: {PYTHON}")

    server = StdioServerParameters(
        command=str(PYTHON),
        args=["-m", "visio_mcp"],
    )
    async with stdio_client(server) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            initialized = await session.initialize()
            response = await session.list_tools()

            integration_result = None
            if integration:
                integration_result = await run_integration_test(session)

            inspected_shape_count = None
            if document_to_inspect is not None:
                inspected_shape_count = await inspect_document(
                    session, document_to_inspect
                )

    tool_names = {tool.name for tool in response.tools}
    missing = sorted(REQUIRED_TOOLS - tool_names)
    if missing:
        raise RuntimeError(f"Missing required MCP tools: {', '.join(missing)}")

    print(f"Server: {initialized.serverInfo.name} {initialized.serverInfo.version}")
    print(f"Protocol: {initialized.protocolVersion}")
    print(f"Tools: {len(tool_names)}")
    print("Required Visio tools: OK")
    if integration_result is not None:
        vsdx_path, png_path, shape_count = integration_result
        print(f"Integration shapes: {shape_count}")
        print(f"VSDX: {vsdx_path}")
        print(f"PNG: {png_path}")
    if inspected_shape_count is not None:
        print(f"Inspected document shapes: {inspected_shape_count}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--integration",
        action="store_true",
        help="Create, connect, save, export, and close a real Visio document.",
    )
    parser.add_argument(
        "--inspect-document",
        type=Path,
        help="Open an existing Visio document through MCP and count its shapes.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(verify(args.integration, args.inspect_document))
