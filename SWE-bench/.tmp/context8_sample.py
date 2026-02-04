import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    server_params = StdioServerParameters(command="npx", args=["-y", "context8-mcp"])
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                "search-solutions-expanded",
                arguments={
                    "queries": ["django migration error", "root cause for migration failure", "fix steps for django migration error"],
                    "limit": 3,
                    "perQueryLimit": 3,
                    "mode": "hybrid",
                },
            )
            print(result)

asyncio.run(main())
