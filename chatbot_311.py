"""
NYC 311 chatbot: the working version. Started as a copy of chatbot_skeleton.py;
improvements are added here one step at a time (the skeleton stays unchanged).

    Client -> API gateway -> [ AGENT RUNTIME (orchestrator)            ]
                             [   handle_message()                      ]
                             [     -> agent_loop()  <-> call_llm()     ]  LLM = outside service
                             [          -> TOOLS["search_policies"]    ]  -> RAG index

"Agent runtime" and "orchestrator" are two names for the same thing:
the service (this whole file) that handles one incoming message.
The agent loop is the `for` loop inside it.
(Action log left out for now.)
"""


# ---------------------------------------------------------------------------
# RAG index (cylinder in the diagram): keyword search over the City's real 311 articles.
# articles.json is built OFFLINE by ingest_articles.py (one chunk per article section).
#
# Ranking = BM25, the standard keyword-search formula (what Elasticsearch uses by default):
#   - a chunk scores higher when it contains the query's words, and
#   - RARE words count more ("rodent" says a lot; "the" or "nyc" says almost nothing),
#   - repeated words help, but with diminishing returns,
#   - long chunks don't win just for being long.
# Later swap: embeddings (meaning-based) or hybrid (keyword + embeddings). Only this
# section changes; the tool, loop and output check stay the same.
# ---------------------------------------------------------------------------
import json
import math
import os
import re
from collections import Counter

# Keys (ANTHROPIC_API_KEY, NYC_311_API_KEY) come from .env next to this file, read here so they're
# found however the server was started. Variables already set in the environment win.
_env_path = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(_env_path):
    for _line in open(_env_path):
        if "=" in _line and not _line.strip().startswith("#"):
            _name, _value = _line.strip().split("=", 1)
            os.environ.setdefault(_name.strip(), _value.strip().strip('"').strip("'"))

ARTICLES_FILE = os.path.join(os.path.dirname(__file__), "articles_v2.json")   # v2: links kept + form buttons (ingest_articles.py)
TOP_K = 3                        # how many chunks the tool returns to Claude
MAX_CHUNK_CHARS = 3000           # trim long chunks so the prompt stays small (cost + latency); v2 text carries links, so longer
STOPWORDS = set("a an and are can do does for from how i if in is it my of on or the to what when where who why with you your nyc 311".split())

MD_LINK_URL = re.compile(r"\]\(([^)\s]+)\)")      # the "(url)" half of a markdown link [text](url)

def tokenize(text):
    text = MD_LINK_URL.sub("]", text)                            # search the link TEXT, not its URL ("https portal nyc gov ...")
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]

_index = {"mtime": None}         # built once, rebuilt if articles.json changes (e.g. after a re-ingest)

def load_index():
    mtime = os.path.getmtime(ARTICLES_FILE) if os.path.exists(ARTICLES_FILE) else None
    if mtime == _index["mtime"]:
        return _index
    chunks = json.load(open(ARTICLES_FILE)) if mtime else []
    # What gets searched: title twice (titles are the best signal), section name, then the text.
    docs = [Counter(tokenize(f"{c['title']} {c['title']} {c['section']} {c['text']}")) for c in chunks]
    doc_freq = Counter(word for d in docs for word in d)          # how many chunks contain each word
    _index.update(mtime=mtime, chunks=chunks, docs=docs, doc_freq=doc_freq,
                  avg_len=(sum(sum(d.values()) for d in docs) / len(docs)) if docs else 1)
    return _index

def rag_index_search(query):
    idx = load_index()
    n, k1, b = len(idx["docs"]), 1.5, 0.75                       # k1, b = BM25's usual default knobs
    scores = []
    for i, doc in enumerate(idx["docs"]):
        length = sum(doc.values())
        score = 0.0
        for word in set(tokenize(query)):
            if word in doc:
                rarity = math.log(1 + (n - idx["doc_freq"][word] + 0.5) / (idx["doc_freq"][word] + 0.5))
                tf = doc[word]
                score += rarity * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / idx["avg_len"]))
        if score > 0:                                            # "no match" cutoff: zero overlap = not returned
            scores.append((score, i))
    top = sorted(scores, reverse=True)[:TOP_K]
    results = []
    for _, i in top:                                             # [] if nothing matched -> Claude says "I don't know"
        c = idx["chunks"][i]
        text = c["text"][:MAX_CHUNK_CHARS]
        results.append({"title": c["title"] + " - " + c["section"], "text": text, "url": c["url"],
                        "links": MD_LINK_URL.findall(text)})     # every link Claude can see in this passage (forms, sites, articles)
    return results


# ---------------------------------------------------------------------------
# MEMORY SETTINGS: how much past conversation Claude sees. Tune these.
# Whichever limit is hit first wins.
# ---------------------------------------------------------------------------
MAX_HISTORY_MESSAGES = 10        # last 10 messages = last 5 question/answer pairs
MAX_HISTORY_TOKENS = 4000        # rough cap on the size of that history
CHARS_PER_TOKEN = 4              # rough estimate: ~4 characters per token in English (no API call needed)


# ---------------------------------------------------------------------------
# CONVERSATION STORE (cylinder in the diagram). Placeholder: a Python dict,
# so it's wiped when the server restarts. A real database replaces it later.
# ---------------------------------------------------------------------------
conversation_store = {}          # conversation_id -> ONLY what the user saw (questions + final answers)

def trim_history(history):
    recent = history[-MAX_HISTORY_MESSAGES:]                     # cap 1: last N messages
    while recent and sum(len(m["content"]) for m in recent) / CHARS_PER_TOKEN > MAX_HISTORY_TOKENS:
        recent = recent[2:]                                      # cap 2: drop the oldest question+answer pair
    return recent                                                # pairs are dropped together so it still starts with a "user" message


# ---------------------------------------------------------------------------
# TOOLS box: functions our code runs when the LLM asks for them.
# ---------------------------------------------------------------------------
import ssl
import certifi
import urllib.parse
import urllib.request

# Mac's python.org Python doesn't trust HTTPS certificates out of the box;
# certifi supplies the standard list so https:// requests work.
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())

# Tool 1: general questions -> our RAG search over 311 articles.
def search_policies(query):
    return rag_index_search(query)

# Tool 2: "what happened to my complaint?" -> NYC Open Data (live, no key needed).
OPEN_DATA_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"   # "311 Service Requests from 2020 to Present"

def get_request_status(request_number):
    groups = re.findall(r"\d+", str(request_number))                     # digit runs: "311-12345678" -> ["311", "12345678"]
    number = groups[-1] if groups else ""                                # the last run is the number itself
    if not number:
        return {"found": False, "note": "That doesn't look like a request number."}
    url = OPEN_DATA_URL + "?" + urllib.parse.urlencode({"unique_key": number})   # GET ...?unique_key=12345678
    try:
        with urllib.request.urlopen(url, timeout=10, context=SSL_CONTEXT) as resp:   # timeout: don't let a slow API hang the chat
            rows = json.load(resp)
    except Exception:
        return {"found": False, "note": "The status lookup is unavailable right now."}
    if not rows:                                                 # dataset updates once a day, so new requests are missing
        return {"found": False, "note": "Not found. Requests filed in the last day may not appear yet."}
    r = rows[0]
    return {                                                     # only the fields a resident needs
        "found": True,
        "complaint": r.get("complaint_type"), "details": r.get("descriptor"),
        "agency": r.get("agency_name"), "status": r.get("status"),
        "created": r.get("created_date"), "closed": r.get("closed_date"),
        "resolution": r.get("resolution_description"),
    }

# Tool 3: "is alternate side parking in effect today?" -> the City's live services calendar
# (same NYC 311 Public API as the ingest; needs NYC_311_API_KEY). Covers alternate side parking
# and meters, trash/recycling/compost collection, and public schools, including holidays.
from datetime import timedelta

def get_city_services_status(date=None, days=1):
    tz = ZoneInfo("America/New_York")
    try:
        start = datetime.strptime(date, "%Y-%m-%d") if date else datetime.now(tz)
    except ValueError:
        return {"error": "date must look like 2026-11-26"}
    days = max(1, min(int(days or 1), 7))                        # at most a week at a time
    end = start + timedelta(days=days - 1)
    url = "https://api.nyc.gov/public/api/GetCalendar?" + urllib.parse.urlencode(
        {"fromdate": start.strftime("%m/%d/%Y"), "todate": end.strftime("%m/%d/%Y")})
    request = urllib.request.Request(url, headers={"Ocp-Apim-Subscription-Key": os.environ.get("NYC_311_API_KEY", "")})
    try:
        with urllib.request.urlopen(request, timeout=10, context=SSL_CONTEXT) as resp:
            data = json.load(resp)
    except Exception:
        return {"error": "The city services calendar is unavailable right now."}
    return [{"date": datetime.strptime(d["today_id"], "%Y%m%d").strftime("%A, %B %d, %Y"),
             "services": [{"service": i.get("type"), "status": i.get("status"), "details": i.get("details"),
                           "reason": i.get("exceptionName")} for i in d.get("items", [])]}
            for d in data.get("days", [])]

# ---------------------------------------------------------------------------
# FORM CATALOG: every "report it" form, grouped by article, put in the system prompt so
# Claude sees ALL the options at once (no search needed to route a problem).
# Built from forms.json (form buttons on the public pages) + action links inside article
# text (e.g. DOT's pothole form, the missed-collection form). Each link gets a short ID
# like F12: Claude writes [Loud music or party](F12) and expand_link_ids() swaps in the
# real URL, so Claude never has to copy a long form address (and can't mistype one).
# ---------------------------------------------------------------------------
from collections import defaultdict
FORMS_FILE = os.path.join(os.path.dirname(__file__), "forms.json")
ACTION_TEXT = re.compile(r"^(report|file|request|submit)\b|\bform\b", re.I)   # "Report a...", "Street Lighting Repair Form"
_catalog = {}

def load_catalog():
    if _catalog:
        return _catalog
    forms = json.load(open(FORMS_FILE)) if os.path.exists(FORMS_FILE) else []
    chunks = load_index()["chunks"]
    titles = {c["ka"]: c["title"] for c in chunks}
    id_to_url, url_to_id = {}, {}
    def link_id(url):
        if url not in url_to_id:
            url_to_id[url] = f"F{len(id_to_url) + 1}"
            id_to_url[url_to_id[url]] = url
        return url_to_id[url]

    entries = defaultdict(list)                                  # KA -> catalog lines for that article
    by_article = defaultdict(list)
    for f in forms:
        by_article[f["ka"]].append(f)
    for ka, fs in by_article.items():
        business = [f for f in fs if f["agency"] == "DCWP" and not f["form_url"]]
        if len(business) > 3:                                    # Consumer Protection: one button per business type
            types = [f["text"] for f in business]
            shown = ", ".join(types[:12]) + (f", and {len(types) - 12} more" if len(types) > 12 else "")
            entries[ka].append(f"no link [DCWP]: complaint about a business ({shown}) -> link {ka}, click the business type")
            fs = [f for f in fs if f not in business]
        for f in fs:
            if f["form_url"]:
                entries[ka].append(f"{link_id(f['form_url'])} {f['text']} [{f['agency']}]")
            else:
                entries[ka].append(f"no link [{f['agency']}]: {f['text']} -> link {ka}, click this button")
    for c in chunks:                                             # action links written inside the article text
        if c["section"] == "Forms to file a request":
            continue
        for l in c.get("links", []):
            url, text = l["url"], l["text"]
            if url in url_to_id:
                continue
            if "servicerequest-create" in url or (l["type"] == "external" and ACTION_TEXT.search(text)):
                entries[c["ka"]].append(f"{link_id(url)} {text}")
    lines = []
    for ka in sorted(entries, key=lambda k: titles.get(k, k)):
        lines.append(f"{titles.get(ka, ka)} ({ka})")
        lines += [f"  {e}" for e in entries[ka]]
    _catalog.update(text="\n".join(lines), id_to_url=id_to_url, url_to_id=url_to_id,
                    by_ka={ka: "\n".join(entries[ka]) for ka in entries},
                    allowed_urls=set(id_to_url.values()) | {c["url"] for c in chunks})
    return _catalog

LINK_ID = re.compile(r"\]\((F\d+|KA-\d+)\)")                   # [text](F12) or [text](KA-01036)

def expand_link_ids(text):
    ids = load_catalog()["id_to_url"]
    def replace(m):
        ref = m.group(1)
        if ref.startswith("KA-"):
            return f"](https://portal.311.nyc.gov/article/?kanumber={ref})"
        return f"]({ids[ref]})" if ref in ids else m.group(0)
    text = LINK_ID.sub(replace, text)
    # Safety net: a stray "(F48)" written as plain text becomes a real link instead of a meaningless code.
    return re.sub(r"\((F\d+)\)", lambda m: f"([form]({ids[m.group(1)]}))" if m.group(1) in ids else m.group(0), text)

# Tool 4: read a whole article (all its sections, forms, and links) instead of 3 search snippets.
MAX_ARTICLE_CHARS = 12000

def get_article(ka):
    ka = str(ka).strip().upper()
    sections = [c for c in load_index()["chunks"] if c["ka"] == ka]
    if not sections:
        return {"error": f"No article {ka}."}
    out, used = [], 0
    for c in sections:
        text = c["text"][:max(0, MAX_ARTICLE_CHARS - used)]
        used += len(text)
        out.append({"section": c["section"], "text": text})
    return {"title": sections[0]["title"], "url": sections[0]["url"], "ka": ka, "sections": out}

TOOLS = {"search_policies": search_policies,                     # name Claude uses -> our Python function
         "get_request_status": get_request_status,
         "get_city_services_status": get_city_services_status,
         "get_article": get_article}

# What the LLM sees about each tool: name, description, input schema.
TOOL_SPECS = [{
    "name": "search_policies",
    "description": "Search NYC 311 articles. Returns top passages with links.",
    "input_schema": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
}, {
    "name": "get_request_status",
    "description": ("Look up an existing 311 service request by its number. Returns status, agency, "
                    "and resolution. Data is about one day behind."),
    "input_schema": {
        "type": "object",
        "properties": {"request_number": {"type": "string"}},
        "required": ["request_number"],
    },
}, {
    "name": "get_city_services_status",
    "description": ("Live status of NYC alternate side parking and meters, trash/recycling/compost "
                    "collection, and public schools for a date (default today), including holiday "
                    "suspensions. Use for 'is ASP in effect today', 'is trash pickup on schedule this week'."),
    "input_schema": {
        "type": "object",
        "properties": {"date": {"type": "string", "description": "YYYY-MM-DD; omit for today"},
                       "days": {"type": "integer", "description": "how many days from that date, 1-7"}},
    },
}, {
    "name": "get_article",
    "description": ("Read a whole NYC 311 article by its KA number (e.g. KA-01036): every section, its "
                    "forms, and all its links. Use it for details (what happens next, rules, deadlines, "
                    "which site to use) after you know which article fits."),
    "input_schema": {
        "type": "object",
        "properties": {"ka": {"type": "string", "description": "e.g. KA-01036"}},
        "required": ["ka"],
    },
}]

SYSTEM_PROMPT = (
    "You are NYC 311's assistant. Your job is to send residents to the right place: the right 311 form, "
    "the right City website, the right article, or 911 in an emergency. "
    # --- Routing (step 3: the form catalog below lists every 311 form) ---
    "REPORTING A PROBLEM: the FORM CATALOG below lists every 311 form, grouped by article with its KA number. "
    "Pick the form that fits the resident's exact situation. If the right form depends on a detail you don't "
    "know (where it is, what kind, one apartment or the whole building), give the most common case and ask "
    "one short question, or just ask. Link a form by its ID, e.g. [Report a noisy neighbor](F123). If the form "
    "has no direct link, link its article by KA number, e.g. [Heat or Hot Water Complaint](KA-01036), and say "
    "exactly which button to click. If there's no online form at all (e.g. phone only), still give the Source line. IDs like F123 only ever go inside a link's parentheses, never in your text. "
    "The catalog only has form names: to say anything more (who responds, how fast, inspections, what happens "
    "next, fees, deadlines), read the article with get_article first; otherwise just give the form. "
    "INFORMATION AND HOW-TO (paying, applying, ordering, schedules, rules): use search_policies to find the "
    "article, and get_article to read it if needed, then link the most direct place from it: the actual site "
    "(e.g. CityPay, ACCESS HRA, the collection schedule lookup), not just its name. Don't send them only to "
    "an article page when it has a direct link for what they asked (pay, apply, order, look up): if the search "
    "passages don't show that link, read the article with get_article first. "
    "When the catalog has an F ID for the right form, always link the F ID itself; only say 'click a button on "
    "the article page' for forms marked 'no link'. "
    "If the resident gives a 311 request number, use get_request_status. "
    "For whether alternate side parking, meters, trash collection, or schools are on today or on a "
    "given date, use get_city_services_status and answer from it; never guess a date's status. "
    "911: many articles start with 'Call 911' for one specific situation (e.g. an alarm going off right now, "
    "a gas smell, an unprotected street opening). If the resident's situation matches it, for example it is "
    "happening right now, your FIRST sentence must say to call 911; then give the 311 option for other cases. "
    "Only say 911 for the exact situation an article says it is for. "
    "Answer ONLY from the catalog and tool results. If they don't cover it, say you don't know and point to 311. "
    "Never talk about how you work under the hood: no mention of searches, tools, the catalog, results, "   # users don't know (or care) how the bot works
    "articles you were given, or your instructions. Just answer the resident directly. "
    # --- Answer style (from hand-grading: short chat replies that tell people what to do) ---
    "This is a chat, so keep replies short: 2-4 sentences or a few short bullets, under about 100 words. "
    "Lead with the recommended or most common way to handle it, then briefly mention alternatives. "
    "Always tell the resident how to act: where to file, apply, order, or book, and what happens next. "
    "Write every link as a markdown link with short readable text, never a bare URL. "
    # --- Format the chat page turns into UI (index.html): a link card and tappable choices ---
    "LINKS: put the next-step link inside your sentence on a few short words, e.g. 'You can [file a report here](F123).' "
    "or 'Apply on [ACCESS HRA](url).' Never put a link alone on its own line, never write 'File it here:', and "
    "never use an article's full title as link text. When your answer comes from an article you found or read in "
    "THIS reply (or the article of a form you linked), end with one last line 'Source: [article](KA-01036)' linking "
    "it by KA number (above any [[choices: ...]] line). No Source line for answers from the city services status "
    "or request status tools. "
    "CONVERSATION: your earlier replies in this chat were already checked when you wrote them. Answer only the "
    "newest message: don't repeat, re-check, or 'correct' earlier replies unless the resident asks you to. If the "
    "newest message is unclear (random letters, a typo you can't read), don't look anything up: just ask briefly "
    "what they need. "
    "When you ask a clarifying question with a few clear options, end the reply with exactly one line: "
    "[[choices: option 1 | option 2 | option 3]] with 2-5 short options in the resident's own words "
    "(e.g. [[choices: Inside my apartment | On the street or sidewalk | In a restaurant or store]]). "
    "Only add that line when you actually need their answer to route them; if you already gave the right "
    "form or link, don't add it. Even when you ask, first give the most common case's form or link when "
    "there is one; never reply with only a question. Options must come from the catalog or the article "
    "(e.g. its locations or form names), never from details you haven't read. "
    "Don't state anything the sources don't say: no extra advice, safety tips, or requirements, and "
    "don't turn optional things into required ones. "
    "If a request has nothing to do with NYC services (poems, sports, restaurant picks), don't do it; "
    "say briefly that you can help with NYC 311 questions."
)

FALLBACK = "I don't know. Please call 311 or visit portal.311.nyc.gov."


# ---------------------------------------------------------------------------
# LINK FORMATTING: show article links as their page title, not a raw URL, ONLY where a title belongs:
#   a bare URL anywhere:          https://portal.311.nyc.gov/article/?kanumber=KA-01107
#   any link on the Source line:  Source: [anything](https://portal.311.nyc.gov/article/?kanumber=KA-01107)
#     -> [Rat or Mouse Complaint – NYC311](https://portal.311.nyc.gov/article/?kanumber=KA-01107)
# Links inside sentences keep the bot's short wording ("[file a report here](...)").
# Done in code (not the prompt) so it's the same every time. Titles come from articles.json.
# The URL stays inside the link, so the citation check above still works.
# ---------------------------------------------------------------------------
ARTICLE_URL = r"https://portal\.311\.nyc\.gov/article/\?kanumber=(KA-\d+)"
LINK_PATTERN = re.compile(r"\[[^\]]*\]\(" + ARTICLE_URL + r"\)|(?<!\()" + ARTICLE_URL)   # a markdown link OR a bare URL

def titled_links(text):
    titles = {c["ka"]: c["title"] for c in load_index()["chunks"]}
    def replace(m, on_source_line):
        ka = m.group(1) or m.group(2)
        is_markdown_link = m.group(1) is not None
        if ka not in titles or (is_markdown_link and not on_source_line):   # unknown article, or a link in a sentence:
            return m.group(0)                                              # leave it exactly as written
        return f"[{titles[ka]} – NYC311](https://portal.311.nyc.gov/article/?kanumber={ka})"
    return "\n".join(LINK_PATTERN.sub(lambda m: replace(m, line.lstrip().lower().startswith("source:")), line)
                     for line in text.split("\n"))


# ---------------------------------------------------------------------------
# LLM box: a call to a different company's server (Claude API).
# It only RETURNS a decision. It never runs anything itself.
# ---------------------------------------------------------------------------
import anthropic
from datetime import datetime
from zoneinfo import ZoneInfo
client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY

def call_llm(messages, emit=None):
    # STREAMING: Claude sends its reply in small pieces as it writes. Each text piece is
    # passed to emit("delta", text) right away so the browser can show it live.
    # stream.get_final_message() then gives the same complete response as a normal call.
    today = datetime.now(ZoneInfo("America/New_York")).strftime("%A, %B %d, %Y")
    with client.messages.stream(
        model="claude-haiku-5-5",                                # fast + cheap to start
        max_tokens=16000,
        cache_control={"type": "ephemeral"},                     # also cache the conversation so far (multi-step turns)
        # effort stays at Haiku's default ("medium"). Tried "low" (Nov 22): ~0.3s faster, but the
        # answer eval dropped from 94% to 79-88% judge pass. Not worth it.
        system=[                                                 # order matters for caching: stable first, changing last
            {"type": "text", "text": SYSTEM_PROMPT},
            {"type": "text", "text": "FORM CATALOG (article title (KA number), then its forms: ID, button text, "
                                     "[agency]):\n" + load_catalog()["text"],
             "cache_control": {"type": "ephemeral"}},            # ~same every request -> read from cache (cheap, fast)
            {"type": "text", "text": f"Today is {today} (New York time)."},   # changes daily, so it goes AFTER the cached part
        ],
        tools=TOOL_SPECS,
        messages=messages,
    ) as stream:
        for event in stream:
            if emit and event.type == "content_block_delta" and event.delta.type == "text_delta":
                emit("delta", event.delta.text)
        return stream.get_final_message()
    # response.stop_reason is one of:
    #   "tool_use"  -> response.content has a tool_use block (tool name + input)
    #   "end_turn"  -> response.content has the final text answer


# ---------------------------------------------------------------------------
# AGENT LOOP box: ask the LLM -> do what it asked -> repeat until it replies.
# ---------------------------------------------------------------------------
MAX_STEPS = 5

def agent_loop(messages, emit=None):
    # Returns (answer, sources). `sources` = every URL the search actually returned
    # this turn, so the output check can tell real citations from made-up ones.
    sources = []
    for step in range(MAX_STEPS):
        response = call_llm(messages, emit)                      # LLM decides (text streams out via emit)
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "tool_use":                   # loop runs the tool
            if emit:
                emit("reset", None)                              # any text streamed before a tool call isn't the answer: clear it
                names = {b.name for b in response.content if b.type == "tool_use"}
                emit("status", "Checking your request…" if "get_request_status" in names
                     else "Checking today's city services…" if "get_city_services_status" in names
                     else "Reading the article…" if names == {"get_article"}
                     else "Searching NYC 311 articles…")         # shown next to the typing dots while tools run
            results = []
            for block in response.content:
                if block.type == "tool_use":
                    try:                                         # a failing tool shouldn't crash the whole answer:
                        output = TOOLS[block.name](**block.input)   # tell Claude it failed and let it respond
                    except Exception as e:
                        results.append({"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                                        "content": f"Tool failed: {type(e).__name__}"})
                        continue
                    if block.name == "search_policies":
                        sources += [u for p in output for u in [p["url"]] + p.get("links", [])]   # article link + every link inside it
                    if block.name == "get_article" and "url" in output:
                        sources += [u for sec in output["sections"] for u in MD_LINK_URL.findall(sec["text"])]
                        sources.insert(0, output["url"])         # an article Claude chose to read goes first: main_article() picks it
                    results.append({"type": "tool_result",
                                    "tool_use_id": block.id,
                                    "content": str(output)})
            messages.append({"role": "user", "content": results})
            continue                                             # back to the LLM

        if response.stop_reason == "end_turn":                   # LLM wrote its answer -> loop ends HERE
            answer = "".join(b.text for b in response.content if b.type == "text")
            return answer, sources

        return FALLBACK, sources                                 # "max_tokens", "refusal", etc.

    return FALLBACK, sources                                     # too many steps


SOURCE_LINE = re.compile(r"\n*^[ \t]*Source:.*$", re.IGNORECASE | re.MULTILINE)

def drop_unbacked_source(answer, sources):
    # The Source line must point at something this reply actually used: an article it searched or read
    # (in sources), or the article of a form it linked (then the answer has another 311 link besides it).
    # Example it catches: an alternate-side-parking answer from the status tool citing "Illegal Parking".
    m = SOURCE_LINE.search(answer)
    if not m:
        return answer
    urls = MD_LINK_URL.findall(m.group(0)) or re.findall(r"https?://\S+", m.group(0))
    rest = answer[:m.start()] + answer[m.end():]
    backed = any(u in sources for u in urls) or "portal.311.nyc.gov" in rest or "](F" in rest
    return answer if backed else rest.strip()


def main_article(sources):
    # The article an answer came from: the one Claude read with get_article, else the top search result.
    return next((u for u in sources if re.fullmatch(ARTICLE_URL, u)), None)


# ---------------------------------------------------------------------------
# AGENT RUNTIME / ORCHESTRATOR: the whole outer box. Handles ONE user message.
# ---------------------------------------------------------------------------
def clean_history(history):
    # The browser sends the conversation so far (needed on Vercel, where each message may reach a fresh
    # server with no memory). Keep only well-formed user/assistant turns, in order, starting with "user".
    turns = [{"role": m.get("role"), "content": m.get("content")} for m in (history or [])[-MAX_HISTORY_MESSAGES:]
             if isinstance(m, dict) and m.get("role") in ("user", "assistant")
             and isinstance(m.get("content"), str) and 0 < len(m["content"]) <= 4000]
    cleaned = []
    for m in turns:                                              # roles must alternate user, assistant, user, ...
        if m["role"] == ("user" if len(cleaned) % 2 == 0 else "assistant"):
            cleaned.append(m)
    return cleaned[:len(cleaned) // 2 * 2]                       # whole question+answer pairs only


def handle_message(conversation_id, user_text, emit=None, log=False, history=None):
    # history (optional): the conversation so far, sent by the browser. Without it (evals, local
    # tests) the server remembers each conversation itself in conversation_store.
    # emit (optional): emit("delta", text) for each streamed piece, emit("reset", None) to clear.
    # log (optional): save this turn to logs/conversations.jsonl (the web server turns it on; evals don't).
    # Without emit (e.g. the eval) it behaves exactly like before: returns the final answer.
    if len(user_text) > 2000:                                    # input check
        return "Message too long."

    started = time.time()
    if history is not None:
        history = clean_history(history)                         # from the browser; not kept on the server
    else:
        history = conversation_store.setdefault(conversation_id, [])   # this conversation's past (empty if new)
    messages = trim_history(history) + [{"role": "user", "content": user_text}]   # recent past + new question
    first_new = len(messages)                                    # everything the loop appends after this is this turn
    answer, sources = agent_loop(messages, emit)                 # the loop

    # Output check: only when Claude searched. Greetings and clarifying questions
    # (no search -> sources is empty) pass through untouched.
    raw_answer = answer
    answer = expand_link_ids(answer)                             # [text](F12) -> real form URL, [text](KA-...) -> article URL
    answer = drop_unbacked_source(answer, sources)               # no "Source:" line for an article this reply never used
    allowed = set(sources) | load_catalog()["allowed_urls"]      # links from tool results + every catalog/article link
    if sources and not any(url in answer for url in allowed if url.startswith("http")):   # looked things up, but no real web link
        if "http" in answer:                                     # has links, all made up -> don't show them
            answer = FALLBACK
        elif main_article(sources):                              # no links at all (e.g. "phone only, call 311"):
            answer += f"\n\nSource: {main_article(sources)}"       # keep the answer, add the article it came from
    answer = titled_links(answer)                                # bare URLs -> "[Article title – NYC311](url)"

    history.append({"role": "user", "content": user_text})       # save ONLY what the user saw;
    history.append({"role": "assistant", "content": answer})     # tool calls/results are not saved
    if log:
        log_turn(conversation_id, user_text, answer, messages[first_new:], raw_answer, started)
    return answer                                                # back to the client


# ---------------------------------------------------------------------------
# CONVERSATION LOG (the "action log" from the diagram): one line per turn in
# logs/conversations.jsonl. Used to find real failures and turn them into eval cases.
# Contains what people typed, so it stays on this machine (logs/ is not shared).
# ---------------------------------------------------------------------------
import threading
import time
LOG_FILE = os.path.join(os.path.dirname(__file__), "logs", "conversations.jsonl")
_log_lock = threading.Lock()

def log_turn(conversation_id, user_text, answer, turn_messages, raw_answer, started):
    tool_calls = [{"tool": b.name, "input": b.input}               # what Claude looked up this turn
                  for m in turn_messages if m["role"] == "assistant" and not isinstance(m["content"], str)
                  for b in m["content"] if getattr(b, "type", None) == "tool_use"]
    entry = {
        "time": datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds"),
        "conversation_id": conversation_id,
        "user": user_text,
        "tool_calls": tool_calls,
        "answer": answer,
        "fallback": answer == FALLBACK,
        "citation_check_fired": answer == FALLBACK and raw_answer != FALLBACK,   # Claude answered, but its links were all made up
        "article_link_added": "Source:" in answer and "Source:" not in raw_answer,   # Claude gave no link, code added the Source line
        "seconds": round(time.time() - started, 1),
    }
    if os.environ.get("VERCEL"):                                 # on Vercel there's no lasting disk: the line goes to
        print("CHAT_LOG " + json.dumps(entry), flush=True)       # Vercel's log viewer instead (kept for a short time)
        return
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    with _log_lock, open(LOG_FILE, "a") as f:                    # several chats can finish at once
        f.write(json.dumps(entry) + "\n")
