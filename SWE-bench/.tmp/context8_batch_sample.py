import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    server_params = StdioServerParameters(command="npx", args=["-y", "context8-mcp"])
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                "batch-get-solutions",
                arguments={"solutionIds": ["cf6a2c6ceda27b6755a6701fcd5b4c70"]},
            )
            print(result)

asyncio.run(main())
