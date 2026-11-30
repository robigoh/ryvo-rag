import sys
from rag import retrieve

for src, idx, text, dist in retrieve(" ".join(sys.argv[1:]), k=5)[:3]:
    print(f"--- chunk {idx} (distance {dist:.3f}) ---")
    print(text[:500], "\n")
