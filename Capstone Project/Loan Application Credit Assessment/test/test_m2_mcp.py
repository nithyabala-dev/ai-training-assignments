import asyncio
import json
import os
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def find_mcp_server() -> Path:
    """Finds m2_bureau_mcp.py inside the sibling 'mcp_servers' folder."""
    here = Path(__file__).resolve().parent
    server_path = here.parent / "mcp_servers" / "m2_bureau_mcp.py"
    if server_path.exists():
        return server_path
    raise FileNotFoundError(f"Could not find MCP server at: {server_path}")


async def main():
    server_path = find_mcp_server()
    print("Using MCP server:", server_path)

    env = os.environ.copy()
    env["USE_MOCK_BACKEND"] = "true"

    server_params = StdioServerParameters(
        command="python",
        args=[str(server_path)],
        cwd=str(server_path.parent),
        env=env,
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("Available tools:", [t.name for t in tools.tools])

            bureau_res = await session.call_tool(
                "get_credit_bureau_report",
                arguments={"application_id": "APP-2091"},
            )
            bureau_data = json.loads(bureau_res.content[0].text)
            print("\n--- Bureau Report ---")
            print(json.dumps(bureau_data, indent=2))
            assert "ABCDE1234F" not in json.dumps(bureau_data)
            assert bureau_data["bureau_remarks"].startswith("<untrusted>")

            bank_res = await session.call_tool(
                "get_bank_statement_summary",
                arguments={"application_id": "APP-2091"},
            )
            bank_data = json.loads(bank_res.content[0].text)
            print("\n--- Bank Statement ---")
            print(json.dumps(bank_data, indent=2))
            assert "918273645012" not in json.dumps(bank_data)
            assert all(n.startswith("<untrusted>") for n in bank_data["recent_narrations"])

            ratios_res = await session.call_tool(
                "calculate_financial_ratios",
                arguments={
                    "application_id": "APP-2091",
                    "requested_amount": 1500000.0,
                    "tenure_months": 36,
                    "annual_interest_rate": 10.5,
                },
            )
            print("\n--- Financial Ratios ---")
            print(ratios_res.content[0].text)


if __name__ == "__main__":
    asyncio.run(main())