"""
NYC 311 chatbot: the web server. Connects the browser page (index.html)
to the chatbot (handle_message in chatbot_311.py). No chatbot logic lives here.

    Browser --POST /v1/conversations/{id}/messages {text}--> [ server.py ] --> handle_message(id, text)
    Browser <---------------- {answer} --------------------- [ server.py ] <-- answer string

    STREAMING version (what the page uses): POST /v1/conversations/{id}/messages/stream
    Browser <-- one JSON object per line, sent as soon as it exists:
        {"type": "delta", "text": "The recom"}      a piece of the answer as Claude writes it
        {"type": "reset"}                           throw away text so far (Claude decided to search instead)
        {"type": "status", "text": "Searching…"}    what it's doing right now (shown next to the typing dots)
        {"type": "final", "answer": "..."}          the finished, checked answer: replaces the streamed text

How to run (from this folder):
    pip install fastapi uvicorn anthropic
    uvicorn server:app --reload                  # real mode: needs ANTHROPIC_API_KEY set
    FAKE_LLM=1 uvicorn server:app --reload       # fake mode: no API key / anthropic needed
Then open http://localhost:8000 in a browser.
FastAPI also gives you a built-in test page at http://localhost:8000/docs
"""

import json
import os
import queue
import threading
import time
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

app = FastAPI()                                                  # the web server object uvicorn runs

HERE = Path(__file__).parent                                     # this file's folder, so it works from any start dir
FAKE_LLM = os.environ.get("FAKE_LLM") == "1"                     # fake-reply switch for testing without Claude


# WARM-UP: load the chatbot and its 6,000-section search index as soon as the server starts,
# in the background, so the first question after a restart isn't slower than the rest.
def _warm_up():
    from chatbot_311 import load_index
    load_index()
    print("Search index loaded.")

if not FAKE_LLM:
    threading.Thread(target=_warm_up, daemon=True).start()


# ---------------------------------------------------------------------------
# PAGE: send the chat page to the browser.
# ---------------------------------------------------------------------------
@app.get("/health")                                              # quick check for the live site: yes/no only, never the keys
def health():
    files = {f: (HERE / f).exists() for f in ("articles_v2.json", "forms.json", "chatbot_311.py")}
    out = {"anthropic_key_set": bool(os.environ.get("ANTHROPIC_API_KEY")),
           "nyc_311_key_set": bool(os.environ.get("NYC_311_API_KEY")), "files": files}
    try:
        from chatbot_311 import load_index
        load_index()
        out["index_loaded"] = True
    except Exception as e:
        out["index_loaded"] = f"{type(e).__name__}"
    try:
        import anthropic
        anthropic.Anthropic().messages.create(model="claude-haiku-5-5", max_tokens=5,
                                              messages=[{"role": "user", "content": "hi"}])
        out["claude_ok"] = True
    except Exception as e:
        out["claude_ok"] = f"{type(e).__name__}"
    return out


@app.get("/")                                                    # runs when the browser opens http://localhost:8000
def page():
    return FileResponse(HERE / "index.html")


# ---------------------------------------------------------------------------
# CHATBOT: get one answer. The only thing this file knows about the chatbot
# is handle_message(conversation_id, text) -> str.
# ---------------------------------------------------------------------------
def get_answer(conversation_id, text):
    if FAKE_LLM:
        return f"(fake reply) You said: {text}"                  # canned answer, no Claude call
    from chatbot_311 import handle_message                       # imported here so fake mode never needs `anthropic`
    return handle_message(conversation_id, text)


# ---------------------------------------------------------------------------
# CONNECTION: browser <-> server. One message in, one answer out.
# ---------------------------------------------------------------------------
class Turn(BaseModel):                                           # one earlier message: {"role": "user", "content": "..."}
    role: str
    content: str

class Message(BaseModel):                                        # incoming JSON: {"text": "...", "history": [...]}
    text: str
    history: list[Turn] | None = None                            # the conversation so far, sent by the page


# ---------------------------------------------------------------------------
# RATE LIMIT: each visitor (by IP address) gets MAX_PER_HOUR messages per hour, so nobody can run up
# the Claude bill. Kept in memory, so on Vercel it's per server copy: a speed bump, not a wall.
# The real backstop is the monthly spend limit set in the Anthropic console.
# ---------------------------------------------------------------------------
MAX_PER_HOUR = 20
_recent = {}                                                     # ip -> times of their recent messages
_recent_lock = threading.Lock()
LIMIT_MESSAGE = ("You've sent a lot of messages in the last hour. Please try again a bit later, "
                 "or visit [portal.311.nyc.gov](https://portal.311.nyc.gov) or call 311.")

def over_limit(request: Request):
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0].strip()
    now = time.time()
    with _recent_lock:
        times = [t for t in _recent.get(ip, []) if now - t < 3600]
        if len(times) >= MAX_PER_HOUR:
            _recent[ip] = times
            return True
        _recent[ip] = times + [now]
        if len(_recent) > 10000:                                 # don't grow forever
            _recent.clear()
    return False

@app.post("/v1/conversations/{conversation_id}/messages")        # the page's fetch() lands here
def messages(conversation_id: str, msg: Message):                # id comes from the URL path, text from the JSON body
    print(f"USER:  [{conversation_id[:8]}] {msg.text}")          # show in the terminal what the user typed (+ short id)
    answer = get_answer(conversation_id, msg.text)
    print(f"AGENT: {answer}")
    return {"answer": answer}                                    # FastAPI turns this dict into JSON for the page


# ---------------------------------------------------------------------------
# STREAMING CONNECTION: same chatbot, but the answer is sent piece by piece.
# handle_message runs on a background thread and drops each piece into a queue;
# this generator takes pieces off the queue and sends each one to the browser
# as one line of JSON the moment it arrives.
# ---------------------------------------------------------------------------
def fake_handle_message(conversation_id, text, emit):           # fake mode: stream a canned reply word by word
    answer = f"(fake reply) You said: **{text}**"
    for word in answer.split(" "):
        emit("delta", word + " ")
        time.sleep(0.05)
    return answer

@app.post("/v1/conversations/{conversation_id}/messages/stream")
def messages_stream(conversation_id: str, msg: Message, request: Request):
    print(f"USER:  [{conversation_id[:8]}] {msg.text}")
    if over_limit(request):
        return StreamingResponse(iter([json.dumps({"type": "final", "answer": LIMIT_MESSAGE}) + "\n"]),
                                 media_type="application/x-ndjson")
    history = [t.model_dump() for t in msg.history] if msg.history is not None else None
    pieces = queue.Queue()

    def emit(kind, text):
        pieces.put({"type": kind, "text": text} if text is not None else {"type": kind})

    def run():                                                   # runs the whole chatbot turn on its own thread
        try:
            if FAKE_LLM:
                answer = fake_handle_message(conversation_id, msg.text, emit)
            else:
                from chatbot_311 import handle_message
                answer = handle_message(conversation_id, msg.text, emit, log=True, history=history)   # live chats get logged
        except Exception as e:                                   # Claude API down etc.: tell the page, don't hang
            print(f"ERROR: {type(e).__name__}: {e}")
            answer = "Something went wrong, please try again."
        print(f"AGENT: {answer}")
        pieces.put({"type": "final", "answer": answer})

    threading.Thread(target=run, daemon=True).start()

    def lines():
        while True:
            piece = pieces.get()                                 # waits until the chatbot produces the next piece
            yield json.dumps(piece) + "\n"
            if piece["type"] == "final":
                return

    return StreamingResponse(lines(), media_type="application/x-ndjson")   # ndjson = one JSON object per line


# ---------------------------------------------------------------------------
# FEEDBACK: the "Helpful? Yes / No" under each answer. One line per click in
# logs/feedback.jsonl, next to the conversation log, so bad answers can become eval cases.
# ---------------------------------------------------------------------------
from datetime import datetime
from zoneinfo import ZoneInfo

FEEDBACK_FILE = HERE / "logs" / "feedback.jsonl"
_feedback_lock = threading.Lock()

class Feedback(BaseModel):                                       # {"helpful": true, "answer": "..."}
    helpful: bool
    answer: str = ""

@app.post("/v1/conversations/{conversation_id}/feedback")
def feedback(conversation_id: str, fb: Feedback):
    entry = {"time": datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds"),
             "conversation_id": conversation_id, "helpful": fb.helpful, "answer": fb.answer[:4000]}
    if os.environ.get("VERCEL"):                                 # no lasting disk on Vercel: Vercel's log viewer instead
        print("FEEDBACK_LOG " + json.dumps(entry), flush=True)
        return {"ok": True}
    FEEDBACK_FILE.parent.mkdir(exist_ok=True)
    with _feedback_lock, open(FEEDBACK_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"FEEDBACK: [{conversation_id[:8]}] {'helpful' if fb.helpful else 'NOT helpful'}")
    return {"ok": True}
