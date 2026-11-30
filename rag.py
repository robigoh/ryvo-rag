import os, re, sys
import psycopg2
from dotenv import load_dotenv
from openai import OpenAI
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

load_dotenv()

embedder = SentenceTransformer("all-MiniLM-L6-v2")
llm = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["GROQ_API_KEY"])
MODEL = os.environ["LLM_MODEL"]

SYSTEM_PROMPT = (
    "You are a documentation assistant. Answer the question using ONLY the "
    "context excerpts provided. Cite the excerpts you used like [1], [2]. "
    "If the context does not contain the answer, say you could not find it "
    "in the documents. Do not make things up. Cite ONLY with plain numbers in "
    "square brackets like [1]; never use any other citation format."
)


def get_conn():
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    register_vector(conn)
    return conn


def retrieve(question, k=8, pool=30):
    """Hybrid search: vector ranking + keyword ranking, merged with RRF."""
    q_emb = embedder.encode(question)
    tsq = " | ".join(re.findall(r"[A-Za-z0-9]+", question))
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT id FROM chunks ORDER BY embedding <=> %s LIMIT %s", (q_emb, pool)
        )
        vec_ids = [r[0] for r in cur.fetchall()]

        kw_ids = []
        if tsq:
            cur.execute(
                """SELECT id FROM chunks
                   WHERE tsv @@ to_tsquery('english', %s)
                   ORDER BY ts_rank_cd(tsv, to_tsquery('english', %s)) DESC
                   LIMIT %s""",
                (tsq, tsq, pool),
            )
            kw_ids = [r[0] for r in cur.fetchall()]

        scores = {}
        for ranking in (vec_ids, kw_ids):
            for rank, cid in enumerate(ranking):
                scores[cid] = scores.get(cid, 0) + 1 / (60 + rank + 1)
        top = sorted(scores, key=scores.get, reverse=True)[:k]

        cur.execute(
            """SELECT id, source, chunk_index, content, embedding <=> %s
               FROM chunks WHERE id = ANY(%s)""",
            (q_emb, top),
        )
        rows = {r[0]: r[1:] for r in cur.fetchall()}
    return [rows[i] for i in top]


def answer(question, k=8):
    rows = retrieve(question, k)
    context = "\n\n".join(
        f"[{i}] ({src}, chunk {idx})\n{text}"
        for i, (src, idx, text, _) in enumerate(rows, 1)
    )
    resp = llm.chat.completions.create(
        model=MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    text = re.sub(r"【[^】]*】", "", resp.choices[0].message.content)
    sources = [
        {"n": i, "source": src, "chunk": idx, "distance": round(float(d), 3)}
        for i, (src, idx, _, d) in enumerate(rows, 1)
    ]
    return text, sources


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "How do I create a ZFS pool?"
    text, sources = answer(q)
    print("\n" + text + "\n")
    for s in sources:
        print(f"[{s['n']}] {s['source']} chunk {s['chunk']} (distance {s['distance']})")
