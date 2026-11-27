"""
Eval results viewer: turns an eval_results/*.jsonl file into a readable page and opens it.

    python3 view_results.py                  # newest routing run
    python3 view_results.py --answers        # newest answer-quality run
    python3 view_results.py eval_results/routing_20261122_153429.jsonl   # a specific run

Writes eval_results/view.html (local only). Failures are listed first. Each case is
compared with the run before it, so you can see what got fixed or broke.
"""

import argparse
import glob
import html
import json
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "eval_results")


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def normalize(row):
    # Routing and answer runs store things under different names: map both to one shape.
    if "turns" in row:                                           # routing eval
        return {"id": str(row["id"]), "type": row["type"], "turns": row["turns"], "answers": row["answers"],
                "pass": row["pass"], "expected": " OR ".join(row["expected_primary"]),
                "details": [("Hit", ", ".join(row["primary_hits"]) or "none"),
                            ("Also mentioned (secondary)", ", ".join(row["secondary_hits"]) or "none"),
                            ("Grader note", row.get("check_reason") or ""),
                            ("Tools", ", ".join(row["tools_used"]) or "none"),
                            ("Time / cost", f"{row['latency_s']}s / ${row['cost_usd']}"),
                            ("Error", row.get("error") or "")]}
    return {"id": str(row["id"]), "type": row["type"], "turns": [row["question"]],    # answer eval
            "answers": [row["answer"] or ""], "pass": bool(row["answer_pass"]) and not row.get("error"),
            "expected": json.dumps(row.get("expected"), ensure_ascii=False) if row.get("expected") else "",
            "details": [("Cited articles", ", ".join(row.get("cited_kas") or []) or "none"),
                        ("Fallback (\"I don't know\")", "yes" if row.get("fallback") else ""),
                        ("Error", row.get("error") or "")]}


def render_answer(text):
    # Escape, then make markdown links clickable and show [[choices: ...]] as chips.
    t = html.escape(text)
    t = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r'<a href="\2" target="_blank">\1</a>', t)
    t = re.sub(r"\[\[\s*choices\s*:([^\]]*)\]\]",
               lambda m: "".join(f'<span class="chip">{c.strip()}</span>' for c in m.group(1).split("|")), t)
    return t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", nargs="?")
    parser.add_argument("--answers", action="store_true", help="newest answer-quality run instead of routing")
    args = parser.parse_args()

    kind = "answers" if args.answers else "routing"
    runs = sorted(glob.glob(os.path.join(RESULTS, f"{kind}_*.jsonl")))
    path = args.file or runs[-1]
    if args.file:
        kind = "answers" if os.path.basename(path).startswith("answers") else "routing"
        runs = sorted(glob.glob(os.path.join(RESULTS, f"{kind}_*.jsonl")))
    rows = [normalize(r) for r in load(path)]
    earlier = [r for r in runs if os.path.basename(r) < os.path.basename(path)]
    prev = {r["id"]: r["pass"] for r in map(normalize, load(earlier[-1]))} if earlier else {}

    passed = sum(r["pass"] for r in rows)
    by_type = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r["pass"])
    rows.sort(key=lambda r: (r["pass"], int(r["id"]) if r["id"].isdigit() else 0))   # failures first

    cards = []
    for r in rows:
        change = ""
        if r["id"] in prev and prev[r["id"]] != r["pass"]:
            change = '<span class="tag fixed">newly passing</span>' if r["pass"] else '<span class="tag broke">newly failing</span>'
        convo = "".join(f'<div class="q">{html.escape(q)}</div><div class="a">{render_answer(a)}</div>'
                        for q, a in zip(r["turns"], r["answers"] + [""] * (len(r["turns"]) - len(r["answers"]))))
        details = "".join(f"<dt>{k}</dt><dd>{html.escape(v)}</dd>" for k, v in r["details"] if v)
        cards.append(f'''<section class="{'pass' if r['pass'] else 'fail'}">
  <div class="head"><span class="badge">{'PASS' if r['pass'] else 'FAIL'}</span> #{r['id']} · {r['type']} {change}</div>
  {convo}
  <dl>{'<dt>Expected</dt><dd>' + html.escape(r['expected']) + '</dd>' if r['expected'] else ''}{details}</dl>
</section>''')

    summary = " · ".join(f"{t} {sum(v)}/{len(v)}" for t, v in by_type.items())
    page = f'''<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>{kind} eval · {passed}/{len(rows)}</title><style>
:root{{--bg:#fafaf8;--fg:#1d1d1f;--mut:#666;--card:#fff;--line:#e3e3e0;--ans:#f1f5ff;--q:#eee;--ok:#1f8a4c;--bad:#c0392b}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151515;--fg:#eee;--mut:#9a9a9a;--card:#1f1f1f;--line:#333;--ans:#1c2333;--q:#2a2a2a}}}}
body{{background:var(--bg);color:var(--fg);font:16px/1.55 -apple-system,system-ui,sans-serif;max-width:800px;margin:0 auto;padding:24px 16px}}
h1{{font-size:24px;margin-bottom:4px}} .sub{{color:var(--mut);font-size:14px}}
section{{background:var(--card);border:1px solid var(--line);border-left:5px solid var(--ok);border-radius:10px;padding:16px 18px;margin:16px 0}}
section.fail{{border-left-color:var(--bad)}}
.head{{font-weight:600;margin-bottom:10px}} .badge{{font-size:12px;padding:2px 8px;border-radius:6px;color:#fff;background:var(--ok)}}
.fail .badge{{background:var(--bad)}}
.tag{{font-size:12px;padding:2px 8px;border-radius:6px;margin-left:6px;border:1px solid}} .fixed{{color:var(--ok)}} .broke{{color:var(--bad)}}
.q{{background:var(--q);border-radius:8px;padding:8px 12px;margin:8px 0 4px auto;width:fit-content;max-width:85%}}
.a{{background:var(--ans);border-radius:8px;padding:10px 14px;white-space:pre-wrap;margin-bottom:6px}}
.chip{{display:inline-block;border:1px solid var(--line);border-radius:14px;padding:1px 10px;margin:2px 4px 0 0;font-size:14px}}
dl{{display:grid;grid-template-columns:max-content 1fr;gap:2px 12px;font-size:13px;color:var(--mut);margin:10px 0 0}} dt{{font-weight:600}} dd{{margin:0}}
a{{color:#2a6df4}}
</style></head><body>
<h1>{kind.title()} eval: {passed}/{len(rows)} passed</h1>
<div class="sub">{html.escape(os.path.basename(path))}{' · compared with ' + html.escape(os.path.basename(earlier[-1])) if earlier else ''}<br>{html.escape(summary)}</div>
{''.join(cards)}
</body></html>'''

    out = os.path.join(RESULTS, "view.html")
    open(out, "w").write(page)
    print(f"{passed}/{len(rows)} passed. Wrote {out}")
    subprocess.run(["open", out])


if __name__ == "__main__":
    main()
