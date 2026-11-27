"""
NYC 311 chatbot: OFFLINE INGEST (the "offline ingest" box in the diagram).
Runs separately from the chatbot, on a schedule (e.g. weekly), NOT per question.

    NYC 311 Public API ----\
      (text, sections,      \
       categories, links)    >-- this script --> articles_v2.json  (one chunk per article section, links kept)
    Public article pages ---/                     forms.json        (every "report it" form button)
      (form buttons only)                          raw_cache/        (raw downloads, so re-runs are fast)

Two sources, because neither has everything:
  - The API has the article text, sections, categories, and every link in the text
    (other articles, external sites like ACCESS HRA or CityPay, emails). Version 1 of this
    script stripped those links out; now they're kept as markdown: [ACCESS HRA](https://...).
  - Only the public page has the FORM BUTTONS ("Loud music or party" -> the actual form).
    For 11 agencies (NYPD, DOT, DSNY, DEP, DOB, Parks, ...) a button has a direct form link.
    For the rest (HPD, Health Dept, Consumer Protection, ...) the site submits the page
    instead, so there's no link: we keep the article link + the exact button text to click.

Steps:
  1. GetCategory                 -> every 311 category
  2. GetContentList per category -> which articles (KA numbers) are in it (an article can be in several)
  3. Per article, in parallel:   GetContent (API, ~1/sec)  +  public page (~1/sec, a different site)
  4. Build chunks (one per section, links kept) + a "Forms" chunk per article that has buttons
  5. Save articles_v2.json + forms.json

How to run (from this folder; needs NYC_311_API_KEY in .env):
    python3 ingest_articles.py --only KA-01085,KA-01107   # test on a couple of articles
    python3 ingest_articles.py                            # everything (~40 min the first time)
Downloads are cached in raw_cache/, so a stopped run picks up where it left off, and
re-running just to change how chunks are built takes seconds. Use --refresh to re-download.
"""

import argparse
import html
import json
import os
import re
import ssl
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import certifi


# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
API_BASE = "https://api.nyc.gov/public/api"                       # NYC 311 Public API
PORTAL = "https://portal.311.nyc.gov"
ARTICLE_LINK = PORTAL + "/article/?kanumber={ka}"                 # the real public page for an article
FORM_LINK = PORTAL + "/servicerequest-create/?caid={caid}&kasid={kasid}"   # direct form link (some agencies only)
HERE = os.path.dirname(os.path.abspath(__file__))
ARTICLES_OUT = os.path.join(HERE, "articles_v2.json")
FORMS_OUT = os.path.join(HERE, "forms.json")
CACHE = os.path.join(HERE, "raw_cache")                           # raw_cache/api/KA-xxxxx.json, raw_cache/pages/KA-xxxxx.json
SECONDS_BETWEEN_CALLS = 1.0      # be polite: ~1 request/second to EACH site (same pace BetaNYC uses)
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())   # Mac Python HTTPS fix (same as chatbot_311.py)
# Agencies whose buttons go to a direct form link (read from the page's own script; this is the fallback).
DEFAULT_LINKABLE = ["OTI", "DPR", "DEP", "EDC", "DOT", "OOS", "NYPD", "DHS", "DSNY", "HRA", "DOB"]


# ---------------------------------------------------------------------------
# KEY: read NYC_311_API_KEY from .env (the script reads it; it's never printed).
# ---------------------------------------------------------------------------
def load_env_file(path=os.path.join(HERE, ".env")):
    if not os.path.exists(path):
        return
    for line in open(path):
        if "=" in line and not line.strip().startswith("#"):
            name, value = line.strip().split("=", 1)
            os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))


# ---------------------------------------------------------------------------
# FETCHING: GET with pacing (per site), a timeout, and simple retries.
# ---------------------------------------------------------------------------
class Pacer:                                                     # at most one request per second to one site
    def __init__(self):
        self.last, self.lock = 0.0, threading.Lock()
    def wait(self):
        with self.lock:
            delay = self.last + SECONDS_BETWEEN_CALLS - time.time()
            if delay > 0:
                time.sleep(delay)
            self.last = time.time()

api_pacer, page_pacer = Pacer(), Pacer()

def fetch(url, headers, pacer, parse_json):
    for attempt in range(3):                                     # retry twice on hiccups (timeouts, 429, 5xx)
        pacer.wait()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30,
                                        context=SSL_CONTEXT) as resp:
                body = resp.read()
                return json.loads(body) if parse_json else body.decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403) and parse_json:              # bad/missing/unapproved key: retrying won't help
                raise SystemExit(f"The 311 API refused the key (HTTP {e.code}). Check NYC_311_API_KEY / subscription.")
            if attempt == 2:
                raise
        except Exception:
            if attempt == 2:
                raise
        time.sleep(3 * (attempt + 1))                            # back off a bit more each time

def api_get(path, params):
    return fetch(API_BASE + path + "?" + urllib.parse.urlencode(params),
                 {"Ocp-Apim-Subscription-Key": os.environ["NYC_311_API_KEY"],   # how this API checks the key
                  "Accept": "application/json"}, api_pacer, parse_json=True)

def page_get(ka):
    return fetch(ARTICLE_LINK.format(ka=ka), {"User-Agent": "Mozilla/5.0 (311 article indexer)"},
                 page_pacer, parse_json=False)

def cached(kind, ka, download, refresh):
    # Saves each download to raw_cache/<kind>/<KA>.json so it's fetched only once.
    path = os.path.join(CACHE, kind, f"{ka}.json")
    if os.path.exists(path) and not refresh:
        return json.load(open(path))
    data = download()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(data, open(path, "w"))
    return data


# ---------------------------------------------------------------------------
# STEP 1-2: categories -> which articles are in each
# ---------------------------------------------------------------------------
def get_categories():
    raw = api_get("/GetCategory", {"max-level": "3"})
    seen = {}
    def walk(items):                                             # categories appear flat AND nested; keep each id once
        for c in items or []:
            if c.get("CategoryId"):
                seen[c["CategoryId"]] = c.get("Name")
            walk(c.get("SubCategory"))
    walk(raw.get("Categories"))
    return seen                                                  # {"311-12": "Noise", ...}

def get_article_ids(category_id):
    raw = api_get("/GetContentList", {"categoryId": category_id})
    return [a["id"] for a in raw.get("ContentArticleList") or [] if a.get("id")]   # parent categories return []


# ---------------------------------------------------------------------------
# STEP 3: one article from each source
# ---------------------------------------------------------------------------
def get_article(ka):
    articles = api_get("/GetContent", {"SearchText": ka}).get("KnowledgeArticle") or []
    return articles[0] if articles else None

BUTTON = re.compile(r"createServiceRequest\('([^']*)',\s*'([^']*)',\s*'([^']*)',\s*'([^']*)',\s*'([^']*)',\s*'([^']*)'\);\"\s*>([^<]+)<")

def get_form_buttons(ka):
    # The page's buttons look like:  onclick="createServiceRequest('', CAID, KAID, '', 'NYPD', KASID);">Loud music or party.</a>
    page = page_get(ka)
    linkable = re.search(r"enabledAgencies\s*=\s*\[([^\]]*)\]", page)                 # which agencies get direct links
    linkable = re.findall(r"'([A-Z]+)'", linkable.group(1)) if linkable else DEFAULT_LINKABLE
    buttons = []
    for m in BUTTON.finditer(page):
        caid, agency, kasid, text = m.group(2), m.group(5), m.group(6), html.unescape(m.group(7)).strip()
        buttons.append({"text": text, "agency": agency,
                        "form_url": FORM_LINK.format(caid=caid, kasid=kasid) if agency in linkable else None})
    return buttons


# ---------------------------------------------------------------------------
# STEP 4: clean + chunk. One chunk per section, with links kept as markdown.
# ---------------------------------------------------------------------------
def full_url(href):
    href = html.unescape(href.strip())
    if re.fullmatch(r"KA-\d+", href):                            # some article links are just the KA number
        return ARTICLE_LINK.format(ka=href)
    if href.startswith("/"):
        return PORTAL + href
    return href

def link_type(url):
    if url.startswith("mailto:"):
        return "email"
    if url.startswith("tel:"):
        return "phone"
    return "article" if "kanumber=" in url else "external"

def html_to_markdown(raw_html):
    # Like v1's html_to_text, but links survive: <a href="X">Text</a> -> [Text](X)
    text = re.sub(r"<(style|script)[^>]*>.*?</\1>", " ", raw_html or "", flags=re.S | re.I)
    links = []
    def keep_link(m):
        url = full_url(m.group(1))
        label = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m.group(2)))).strip()
        if not label or url.startswith("#") or url.lower().startswith("javascript:"):
            return label
        links.append({"text": label, "url": url, "type": link_type(url)})
        return f"[{label}]({url})"
    text = re.sub(r"<a\b[^>]*?href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>", keep_link, text, flags=re.S | re.I)
    text = re.sub(r"<(br|/p|/li|/h\d)[^>]*>", "\n", text)        # keep line breaks where the HTML had them
    text = re.sub(r"<li[^>]*>", "- ", text)                      # list items become "- item"
    text = re.sub(r"<[^>]+>", " ", text)                         # drop all other tags
    text = html.unescape(text).replace(" ", " ")            # &amp; -> &, non-breaking spaces -> spaces
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text).strip()
    return text, links

def article_to_chunks(article, categories, buttons):
    ka = article.get("ArticlePublicNumber")
    title = article.get("Title") or ""
    url = ARTICLE_LINK.format(ka=ka)
    base = {"ka": ka, "title": title, "category": categories[0] if categories else "",
            "categories": categories, "url": url}
    chunks = []
    for section in article.get("Section") or []:
        text, links = html_to_markdown(section.get("Content"))
        actions = [{"agency": a.get("Agency"), "problem": a.get("Problem"),
                    "detail": a.get("ProblemDetail"), "name": a.get("Name")}
                   for a in section.get("ContentAction") or [] if a.get("Agency")]
        if actions:                                              # who handles it, which 311 problem type
            text += "\nHandled by: " + "; ".join(f"{a['agency']}: {a['problem'] or a['name']}" for a in actions)
        if text:
            chunks.append({**base, "section": section.get("Name") or "", "text": text,
                           "links": links, "actions": actions})
    if buttons:                                                  # one extra chunk listing every form on the page
        lines = []
        for b in buttons:
            if b["form_url"]:
                lines.append(f"- [{b['text']}]({b['form_url']}) ({b['agency']}, direct form link)")
            else:
                lines.append(f"- {b['text']} ({b['agency']}): no direct link; on [{title}]({url}) "
                             f"click \"{b['text']}\"")
        chunks.append({**base, "section": "Forms to file a request",
                       "text": f"Forms on the {title} page:\n" + "\n".join(lines),
                       "links": [{"text": b["text"], "url": b["form_url"], "type": "form"}
                                 for b in buttons if b["form_url"]],
                       "actions": []})
    return chunks


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="comma-separated KA numbers to process (for a test run)")
    parser.add_argument("--refresh", action="store_true", help="re-download instead of using raw_cache/")
    args = parser.parse_args()

    load_env_file()
    if not os.environ.get("NYC_311_API_KEY"):
        raise SystemExit("NYC_311_API_KEY is missing from .env")

    # Steps 1-2: which articles exist, and every category each one is in (cached as one file)
    membership_path = os.path.join(CACHE, "categories.json")
    if os.path.exists(membership_path) and not args.refresh:
        membership = json.load(open(membership_path))
    else:
        categories = get_categories()
        print(f"{len(categories)} categories")
        membership = {}
        for cat_id, cat_name in categories.items():
            for ka in get_article_ids(cat_id):
                membership.setdefault(ka, [])
                if cat_name not in membership[ka]:
                    membership[ka].append(cat_name)
        os.makedirs(CACHE, exist_ok=True)
        json.dump(membership, open(membership_path, "w"), indent=1)
    kas = args.only.split(",") if args.only else sorted(membership)
    print(f"{len(kas)} articles")

    # Step 3: API + page for each article. The page download runs on a second thread,
    # so both sites are fetched at the same time (each still at ~1 request/second).
    chunks, forms, failed = [], [], []
    with ThreadPoolExecutor(max_workers=1) as page_pool:
        for n, ka in enumerate(kas, 1):
            page_future = page_pool.submit(cached, "pages", ka, lambda ka=ka: get_form_buttons(ka), args.refresh)
            try:
                article = cached("api", ka, lambda: get_article(ka), args.refresh)
                buttons = page_future.result()
            except Exception as e:                               # one bad article shouldn't stop the run
                failed.append(ka)
                print(f"  FAILED {ka}: {type(e).__name__}: {e}")
                continue
            if not article:
                continue
            new = article_to_chunks(article, membership.get(ka, []), buttons)
            chunks += new
            forms += [{"ka": ka, "article_title": article.get("Title"), "categories": membership.get(ka, []),
                       "article_url": ARTICLE_LINK.format(ka=ka), **b} for b in buttons]
            if n % 50 == 0 or args.only:
                print(f"  {n}/{len(kas)}  {ka} {article.get('Title')}: {len(new)} chunks, {len(buttons)} forms")

    # Step 5: save
    json.dump(chunks, open(ARTICLES_OUT, "w"), indent=1)
    json.dump(forms, open(FORMS_OUT, "w"), indent=1)
    direct = sum(1 for f in forms if f["form_url"])
    print(f"Saved {len(chunks)} chunks to {os.path.basename(ARTICLES_OUT)}; "
          f"{len(forms)} forms ({direct} with direct links) to {os.path.basename(FORMS_OUT)}"
          + (f"; {len(failed)} failed: {', '.join(failed)}" if failed else ""))


if __name__ == "__main__":
    main()
