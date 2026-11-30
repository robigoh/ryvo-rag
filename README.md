# Docs Q&A: RAG chatbot over documentation

A retrieval-augmented question-answering app. It indexes PDF/text documents,
retrieves the most relevant passages, and has an LLM answer using only those
passages, with source citations. If the answer isn't in the documents, it says so.

**Live demo:** https://rag.robi.ink (rate-limited: 10 questions per 10 minutes per visitor, 300 per day overall)

I tested it on the Proxmox VE Administration Guide (730 pages, 1,427 chunks).

## Stack
- **LLM:** `openai/gpt-oss-120b` via Groq's OpenAI-compatible API (free tier)
- **Embeddings:** `all-MiniLM-L6-v2` (sentence-transformers, runs on CPU, local)
- **Vector store:** PostgreSQL + pgvector (Docker)
- **Backend/UI:** Python, Flask behind gunicorn (`POST /ask`, `GET /health`), served through a Cloudflare Tunnel from a home server

## How it works
1. `ingest.py` extracts text, splits it into 200-word chunks (40 overlap),
   embeds them, and stores them in Postgres.
2. `rag.py` runs **hybrid retrieval**: pgvector cosine search plus Postgres
   full-text search, merged with Reciprocal Rank Fusion.
3. The top 8 chunks go to the LLM with a prompt that restricts it to the
   provided context and requires `[n]` citations.

## What I learned while testing
Pure vector search failed on "How do I create a ZFS pool?": it returned chunks
about the ZFS installer and disk replacement, not the "Create a new zpool"
section, even though that text was in the database. Adding keyword search
and merging the rankings fixed it. The model also emitted a non-standard
citation format, which I fixed in the prompt and by post-processing.

## Evaluation
`python eval.py` runs 6 questions: 4 answerable (checked for an expected
command or term) and 2 out-of-scope (must refuse instead of answering from
general knowledge). Current result: **6/6**.
Limitations: the set is small and checks are keyword-based, so it is a smoke
test, not a benchmark. Answers can show raw markdown in the UI.

## Run it
    docker compose up -d
    python3 -m venv .venv && source .venv/bin/activate
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install flask openai psycopg2-binary pgvector sentence-transformers pypdf python-dotenv
    # .env needs: DATABASE_URL, GROQ_API_KEY, LLM_BASE_URL, LLM_MODEL
    python ingest.py docs      # put PDFs/.txt files in docs/ first
    python rag.py "your question"
    python app.py              # web UI on port 5050

## Possible next steps
LLM query rewriting, a reranker, streaming responses, markdown rendering,
and a larger evaluation set.
