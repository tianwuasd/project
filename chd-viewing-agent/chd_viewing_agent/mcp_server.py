# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 标准MCP stdio宿主工具
import argparse
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys

from mcp.server.lowlevel import NotificationOptions, Server
from mcp.server.models import InitializationOptions
from mcp.server.stdio import stdio_server
from mcp.types import ImageContent, TextContent, Tool

from .cli import select_case
from .contracts import AgentAction, read_config
from .runtime import ViewingSession
from .toolbox import images_in, tool_schemas, without_images


def build_server(config_path, dataset, case_key, checkpoint=None, resume=False, expert_tools=False):
    config = read_config(config_path)
    case = select_case(config, dataset, case_key)
    from .segmentation_config import read_segmentation_config
    segmentation = read_segmentation_config(config.segmentation_config_file) if config.segmentation_config_file else None
    session = None

    @asynccontextmanager
    async def lifespan(server):
        try:
            yield {}
        finally:
            if session is not None:
                session.close()

    server = Server("chd-viewing-agent", lifespan=lifespan)

    @server.list_tools()
    async def list_tools():
        schemas = session.schemas() if session is not None else tool_schemas(expert_tools, ct_only=not (segmentation and segmentation.enabled), segmentation_enabled=bool(segmentation and segmentation.enabled))
        if session is not None and session.status == "finalizing":
            schemas = [item for item in schemas if item["function"]["name"] == "finish_diagnosis"]
        return [Tool(name=item["function"]["name"], description=item["function"]["description"],
                     inputSchema=item["function"]["parameters"]) for item in schemas]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict):
        nonlocal session
        try:
            if session is None:
                if name != "look_whole_heart":
                    raise ValueError("首次调用必须为look_whole_heart")
                if arguments:
                    raise ValueError("全心清点不接收参数")
                session = ViewingSession(case, config.backend, config.budget, checkpoint, resume, control_mode="host", expert_tools=expert_tools, segmentation_config=segmentation)
                result = session.overview_response()
            else:
                result = session.execute(AgentAction(tool_name=name, arguments=arguments, call_id=f"mcp_{session.used_calls}"))
            session.save()
            if session.final is not None:
                result["report"] = session.report()
            content = [TextContent(type="text", text=json.dumps(without_images(result), ensure_ascii=False))]
            content.extend(ImageContent(type="image", data=b64, mimeType="image/png") for b64 in images_in(result))
            return content
        finally:
            if sys.exception() is not None and session is not None:
                session.close()

    return server


async def serve(server):
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, InitializationOptions(server_name="chd-viewing-agent", server_version="0.1.0",
            capabilities=server.get_capabilities(notification_options=NotificationOptions(), experimental_capabilities={})))


def main():
    parser = argparse.ArgumentParser(description="CHD viewing tools over standard MCP stdio")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", choices=["imagechd", "chd1282"], required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--expert-tools", action="store_true")
    args = parser.parse_args()
    asyncio.run(serve(build_server(args.config, args.dataset, args.case_id, args.checkpoint, args.resume, args.expert_tools)))


if __name__ == "__main__":
    main()
