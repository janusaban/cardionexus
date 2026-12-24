"""Verify communication with the CardioNexus MCP server."""

import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():

    server_parameters = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "cardionexus.mcp_server",
        ],
    )

    async with stdio_client(
        server_parameters
    ) as (read, write), ClientSession(
        read,
        write,
    ) as session:

        await session.initialize()

        print("\nConnected to CardioNexus MCP Server")

        tools = await session.list_tools()

        print("\nAvailable MCP tools:")

        for tool in tools.tools:

            print(f"  - {tool.name}")

        print(f"\nTotal tools: {len(tools.tools)}")

        requests = [

            (
                "get_dataset_summary",
                {},
            ),

            (
                "get_model_performance",
                {
                    "model": "cnn",
                    "stage": "S3",
                },
            ),

            (
                "get_heartbeat_prediction",
                {
                    "row_index": 0,
                    "model": "cnn",
                    "stage": "S3",
                },
            ),
        ]

        for tool_name, arguments in requests:

            print("\n" + "=" * 60)
            print(f"Calling tool: {tool_name}")

            result = await session.call_tool(
                tool_name,
                arguments=arguments,
            )

            if result.isError:

                raise RuntimeError(
                    f"MCP tool failed: {result}"
                )

            print(
                result.model_dump_json(
                    indent=2
                )
            )

            print("Tool execution: PASSED")

        print("\nMCP verification completed.")


if __name__ == "__main__":
    asyncio.run(main())