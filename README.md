# Your NYC Chat Agent

A chat assistant that points New Yorkers to the right place: the right 311 form, City website,
article, or 911 in an emergency. Independent project, not affiliated with NYC 311.

## How it works

- **Search:** 2,090 NYC 311 articles and 1,251 service request forms (`articles_v2.json`, `forms.json`,
  built by `ingest_articles.py`), searched with BM25.
- **Live City data:** service request status (NYC Open Data) and today's parking, trash, and school
  schedule (NYC City Services calendar API).
- **Answers:** Claude Haiku 5.5 runs a small tool-use loop (`chatbot_311.py`), and code checks the answer
  before it's shown: links must come from the catalog or the articles it read, and the "Source:" line must
  point at an article it actually used.
- **Web app:** `server.py` (FastAPI, streams the answer) + `index.html` (the chat page). The browser sends
  the recent conversation with each message, so the server keeps no memory between requests.

## Run it locally

```bash
pip install -r requirements.txt
# .env next to the code:  ANTHROPIC_API_KEY=...  and  NYC_311_API_KEY=...
uvicorn server:app --reload          # then open http://localhost:8000
FAKE_LLM=1 uvicorn server:app        # no API key needed: canned replies
```

## Evals

- `python3 eval_routing.py`: 43 cases (top 311 complaint types, info lookups, follow-ups, emergencies,
  off-topic). Does the bot send people to the right place?
- `python3 eval_answers.py`: answer quality, graded against the articles by an LLM judge.
- `python3 view_results.py`: open the latest run as a readable page.

## Deploy

Runs on Vercel (FastAPI, zero config). Set `ANTHROPIC_API_KEY` and `NYC_311_API_KEY` in the Vercel
project's Environment Variables. Each visitor is limited to 20 messages an hour.
