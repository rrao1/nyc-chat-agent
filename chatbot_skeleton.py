"""
How the boxes in the NYC 311 diagram map to code. Placeholders only.

    Client -> API gateway -> [ AGENT RUNTIME (orchestrator)            ]
                             [   handle_message()                      ]
                             [     -> agent_loop()  <-> call_llm()     ]  LLM = outside service
                             [          -> TOOLS["search_policies"]    ]  -> RAG index

"Agent runtime" and "orchestrator" are two names for the same thing:
the service (this whole file) that handles one incoming message.
The agent loop is the `for` loop inside it.
(Conversation store + action log left out for now.)
"""


# ---------------------------------------------------------------------------
# RAG index (cylinder in the diagram). Placeholder.
# ---------------------------------------------------------------------------
def rag_index_search(query):
    return [{"text": "Call 311 for noise complaints...", "url": "portal.311.nyc.gov/article/KA-01"}]


# ---------------------------------------------------------------------------
# TOOLS box: functions our code runs when the LLM asks for them.
# ---------------------------------------------------------------------------
def search_policies(query):
    return rag_index_search(query)

TOOLS = {"search_policies": search_policies}

# What the LLM sees about each tool: name, description, input schema.
TOOL_SPECS = [{
    "name": "search_policies",
    "description": "Search NYC 311 articles. Returns top passages with links.",
    "input_schema": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
}]

SYSTEM_PROMPT = (
    "You answer NYC 311 questions. Use search_policies to find articles. "
    "Answer ONLY from the search results and cite their links. "
    "If they don't answer the question, say you don't know and point to 311."
)

FALLBACK = "I don't know. Please call 311 or visit portal.311.nyc.gov."


# ---------------------------------------------------------------------------
# LLM box: a call to a different company's server (Claude API).
# It only RETURNS a decision. It never runs anything itself.
# ---------------------------------------------------------------------------
import anthropic
from datetime import datetime
from zoneinfo import ZoneInfo
client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY

def call_llm(messages):
    today = datetime.now(ZoneInfo("America/New_York")).strftime("%A, %B %d, %Y")
    return client.messages.create(
        model="claude-haiku-5-5",                                # fast + cheap to start
        max_tokens=16000,
        cache_control={"type": "ephemeral"},                     # prompt caching (kicks in once prompt is big enough)
        system=SYSTEM_PROMPT + f" Today is {today} (New York time).",
        tools=TOOL_SPECS,
        messages=messages,
    )
    # response.stop_reason is one of:
    #   "tool_use"  -> response.content has a tool_use block (tool name + input)
    #   "end_turn"  -> response.content has the final text answer


# ---------------------------------------------------------------------------
# AGENT LOOP box: ask the LLM -> do what it asked -> repeat until it replies.
# ---------------------------------------------------------------------------
MAX_STEPS = 5

def agent_loop(messages):
    for step in range(MAX_STEPS):
        response = call_llm(messages)                            # LLM decides
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "tool_use":                   # loop runs the tool
            results = []
            for block in response.content:
                if block.type == "tool_use":
                    output = TOOLS[block.name](**block.input)
                    results.append({"type": "tool_result",
                                    "tool_use_id": block.id,
                                    "content": str(output)})
            messages.append({"role": "user", "content": results})
            continue                                             # back to the LLM

        if response.stop_reason == "end_turn":                   # LLM wrote its answer -> loop ends HERE
            return "".join(b.text for b in response.content if b.type == "text")

        return FALLBACK                                          # "max_tokens", "refusal", etc.

    return FALLBACK                                              # too many steps


# ---------------------------------------------------------------------------
# AGENT RUNTIME / ORCHESTRATOR: the whole outer box. Handles ONE user message.
# ---------------------------------------------------------------------------
def handle_message(user_text):
    if len(user_text) > 2000:                                    # input check
        return "Message too long."

    messages = [{"role": "user", "content": user_text}]
    answer = agent_loop(messages)                                # the loop

    if "portal.311.nyc.gov" not in answer:                       # output check: no citation -> fallback
        answer = FALLBACK
    return answer                                                # back to the client
