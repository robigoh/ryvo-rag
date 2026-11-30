from flask import Flask, jsonify, request, render_template_string
from rag import answer

app = Flask(__name__)

import time
from collections import defaultdict, deque

HITS = defaultdict(deque)      # per-IP request times
DAY = {"start": time.time(), "n": 0}
PER_IP, WINDOW, DAILY_CAP, MAX_Q = 10, 600, 300, 300


def too_many(ip):
    now = time.time()
    if now - DAY["start"] > 86400:
        DAY["start"], DAY["n"] = now, 0
    if DAY["n"] >= DAILY_CAP:
        return "Daily demo limit reached. Please try again tomorrow."
    q = HITS[ip]
    while q and now - q[0] > WINDOW:
        q.popleft()
    if len(q) >= PER_IP:
        return "Rate limit: 10 questions per 10 minutes."
    q.append(now)
    DAY["n"] += 1
    return None



PAGE = """<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Docs Q&A (RAG)</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 760px; margin: 2rem auto; padding: 0 1rem; }
  textarea { width: 100%; box-sizing: border-box; padding: .6rem; font: inherit; }
  button { padding: .5rem 1.2rem; margin-top: .5rem; font: inherit; cursor: pointer; }
  #answer { white-space: pre-wrap; background: #f4f4f5; padding: 1rem; border-radius: 8px; margin-top: 1rem; display: none; }
  #sources { font-size: .85rem; color: #555; margin-top: .75rem; }
</style>
<h1>Docs Q&amp;A</h1>
<p>Ask a question about the indexed documents. Answers cite their sources.</p>
<textarea id="q" rows="3" placeholder="How do I create a ZFS pool in Proxmox?"></textarea>
<button id="go">Ask</button>
<div id="answer"></div>
<div id="sources"></div>
<script>
const go = document.getElementById("go");
go.onclick = async () => {
  const q = document.getElementById("q").value.trim();
  if (!q) return;
  const box = document.getElementById("answer");
  const src = document.getElementById("sources");
  go.disabled = true; box.style.display = "block"; box.textContent = "Thinking..."; src.textContent = "";
  try {
    const r = await fetch("/ask", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({question: q}) });
    const d = await r.json();
    box.textContent = d.answer || d.error;
    src.textContent = (d.sources || []).map(s => `[${s.n}] ${s.source} chunk ${s.chunk}`).join("  |  ");
  } catch (e) { box.textContent = "Request failed: " + e; }
  go.disabled = false;
};
</script>"""


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/ask")
def ask():
    q = (request.get_json(silent=True) or {}).get("question", "").strip()
    if not q:
        return jsonify(error="Missing 'question'"), 400
    if len(q) > MAX_Q:
        return jsonify(error=f"Question too long (max {MAX_Q} characters)."), 400
    ip = request.headers.get("CF-Connecting-IP", request.remote_addr)
    msg = too_many(ip)
    if msg:
        return jsonify(error=msg), 429
    try:
        text, sources = answer(q)
    except Exception as e:
        return jsonify(error=f"Backend error: {type(e).__name__}"), 500
    return jsonify(answer=text, sources=sources)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050)
