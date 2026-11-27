"""
NYC 311 chatbot: MCP client. Connects to BetaNYC's nyc-311-mcp server and turns
its tools into tools our agent loop can use. Not wired into chatbot_311.py yet.

    chatbot_311.py (agent loop)
        -> MCPToolbox.specs        what Claude sees  (same shape as TOOL_SPECS)
        -> MCPToolbox.call(...)    run a tool        (same job as TOOLS[name](...))
              -> nyc-311-mcp server (Node program on this machine, talks over stdin/stdout)
                    -> NYC 311 Public API / BetaNYC data

Without MCP we wrote each tool ourselves. With MCP the server tells us what tools
exist ("list tools") and runs them ("call tool"); we just pass messages through.

How to run the demo at the bottom (from this folder):
    python3 -m pip install mcp            # the official Python MCP library
    # needs Node.js 18+ (for npx), and a free key from api-portal.nyc.gov
    NYC_311_API_KEY=your_key python3 mcp_tools.py
"""

import asyncio
import os
import threading
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


# ---------------------------------------------------------------------------
# SETTINGS: which server to start and which of its tools Claude may use.
# ---------------------------------------------------------------------------
SERVER = StdioServerParameters(
    command="npx",                                               # starts the server as a local program
    args=["-y", "@betanyc/nyc-311-mcp"],                         # BetaNYC's published package
    env={**os.environ},                                          # passes NYC_311_API_KEY (and PATH) through
)

# The server has 24 tools; fewer choices = better picks by Claude. Tune this list.
ALLOWED_TOOLS = {
    "how_to_report",        # problem in plain words -> City's 311 article, agency, how to report
    "get_service_request",  # one 311 request by number -> status in words
    "get_calendar",         # city-services calendar: alternate side parking, trash, schools
    "find_district",        # address -> community district + Council district
}


# ---------------------------------------------------------------------------
# MCP TOOLBOX: one live connection to the server, usable from normal (non-async) code.
# The MCP library is async, but our agent loop isn't, so the connection lives on
# its own background thread and we hand it work with _run().
# ---------------------------------------------------------------------------
class MCPToolbox:
    def __init__(self, server=SERVER, allowed=ALLOWED_TOOLS):
        self.server = server
        self.allowed = allowed
        self.loop = asyncio.new_event_loop()                     # a private async "engine" for MCP work
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self._run(self._connect())                               # start the server once, keep it running

    def _run(self, coroutine, timeout=60):
        # Send async work to the background thread and wait for the result.
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(timeout)

    async def _connect(self):
        self._stack = AsyncExitStack()                           # keeps the connection open until close()
        read, write = await self._stack.enter_async_context(stdio_client(self.server))   # launch server, open pipes
        self.session = await self._stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()                          # MCP handshake: "hello, here's what I support"

        listed = await self.session.list_tools()                 # MCP "list tools": the server describes itself
        self.specs = [                                           # convert to Claude's tool format (same as TOOL_SPECS)
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in listed.tools
            if t.name in self.allowed                            # only expose the tools we chose
        ]
        self.names = {s["name"] for s in self.specs}

    def call(self, name, arguments):
        # MCP "call tool": the server runs it (usually by calling an API) and sends back content blocks.
        result = self._run(self.session.call_tool(name, arguments))
        content = getattr(result, "content", None) or []                     # a tool result normally has content blocks
        text = "\n".join(c.text for c in content if c.type == "text")        # keep the text parts
        return {"is_error": bool(getattr(result, "is_error", False)), "text": text}

    def close(self):
        self._run(self._stack.aclose())                          # stops the server program
        self.loop.call_soon_threadsafe(self.loop.stop)


# ---------------------------------------------------------------------------
# HOW chatbot_311.py WOULD USE IT (not wired in yet; 3 small changes):
#
#   toolbox = MCPToolbox()                                       # once, when the server starts
#
#   1. Tool list Claude sees:
#        TOOL_SPECS = toolbox.specs                              # instead of our hand-written specs
#
#   2. Running a tool inside agent_loop (replaces TOOLS[block.name](**block.input)):
#        out = toolbox.call(block.name, block.input)
#        results.append({"type": "tool_result", "tool_use_id": block.id,
#                        "content": out["text"], "is_error": out["is_error"]})
#
#   3. Citation check: collect real links from the tool text instead of search_policies' urls:
#        sources += re.findall(r"https://portal\.311\.nyc\.gov/\S+", out["text"])
#
# The loop itself (tool_use -> run, end_turn -> answer, max 5 steps) doesn't change.
# Note: the server ends every answer with its own disclaimer + "call 911" line;
# the system prompt should tell Claude to keep the 911 advice but not repeat the boilerplate.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# DEMO: start the server, show the tools Claude would see, try one call.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    toolbox = MCPToolbox()
    print("Tools Claude would see:", sorted(toolbox.names))
    out = toolbox.call("how_to_report", {"description": "loud music from my neighbor every night"})
    print("is_error:", out["is_error"])
    print(out["text"][:800])                                     # first part of the answer
    toolbox.close()
