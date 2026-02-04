import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    server_params = StdioServerParameters(command="npx", args=["-y", "context8-mcp"])
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("TOOLS:")
            for t in tools.tools:
                print(f"- {t.name}")
            try:
                resources = await session.list_resources()
                print("RESOURCES:")
                for r in resources.resources:
                    print(f"- {r.name}: {r.uri}")
            except Exception as e:
                print("list_resources error:", e)

asyncio.run(main())
