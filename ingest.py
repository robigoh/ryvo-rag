import os, sys, pathlib
import psycopg2
from dotenv import load_dotenv
from pgvector.psycopg2 import register_vector
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()
model = SentenceTransformer("all-MiniLM-L6-v2")  # 384 dimensions, runs fine on CPU


def connect():
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id SERIAL PRIMARY KEY,
                source TEXT,
                chunk_index INT,
                content TEXT,
                embedding vector(384)
            )""")
    conn.commit()
    register_vector(conn)
    return conn


def read_file(path):
    if path.suffix.lower() == ".pdf":
        return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
    return path.read_text(errors="ignore")


def chunk(text, size=200, overlap=40):
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step) if words[i:i + size]]


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1])
    conn = connect()
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() not in {".pdf", ".txt", ".md"}:
            continue
        chunks = chunk(read_file(f))
        if not chunks:
            print(f"Skipped {f.name}: no text found")
            continue
        embeddings = model.encode(chunks)
        with conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE source = %s", (f.name,))
            for i, (c, e) in enumerate(zip(chunks, embeddings)):
                cur.execute(
                    "INSERT INTO chunks (source, chunk_index, content, embedding) VALUES (%s,%s,%s,%s)",
                    (f.name, i, c, e),
                )
        conn.commit()
        print(f"Ingested {f.name}: {len(chunks)} chunks")
