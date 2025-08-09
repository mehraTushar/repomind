# retriever.py
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import textwrap

EMBED_MODEL = "all-MiniLM-L6-v2"
CHROMA_DIR = "./chroma_db"

embed_model = SentenceTransformer(EMBED_MODEL)
client = chromadb.PersistentClient("./chroma_db")

def get_collection(name):
    return client.get_collection(name)

def retrieve_top_k(repo_collection_name: str, query: str, k: int = 5):
    col = get_collection(repo_collection_name)
    q_emb = embed_model.encode([query])[0]
    
    res = col.query(
        query_embeddings=[q_emb],
        n_results=k,
        include=['documents', 'metadatas', 'distances']  # ✅ valid
    )

    docs = res.get('documents', [[]])[0]
    metas = res.get('metadatas', [[]])[0]
    dists = res.get('distances', [[]])[0]
    ids = res.get('ids', [[]])[0]  # always there, but safe fallback

    out = []
    for i in range(len(docs)):
        d = docs[i]
        m = metas[i] if i < len(metas) else {}
        dist = dists[i] if i < len(dists) else None
        id_ = ids[i] if i < len(ids) else None

        m["retrieval_score"] = 1 - dist if dist is not None else None
        m["raw_distance"] = dist
        m["id"] = id_
        m["chunk_length_chars"] = len(d)

        header = f"File: {m.get('path', 'Unknown')} (chunk {m.get('chunk_index', '?')})"
        out.append({"header": header, "code": d, "meta": m})
    
    return out



def format_chunks_for_prompt(chunks):
    parts = []
    for c in chunks:
        meta = c["meta"]
        score = meta.get("retrieval_score", "N/A")
        path = meta.get("path", "Unknown")
        chunk_index = meta.get("chunk_index", "N/A")
        chunk_size = meta.get("chunk_length_chars", len(c["code"]))

        # Include richer metadata for better context in LLM prompt
        parts.append(
            f"File: {path} (chunk {chunk_index}) | Score: {score} | Size: {chunk_size} chars\n"
            f"{c['code']}"
        )

    return "\n\n---\n\n".join(parts)


if __name__ == "__main__":
    # quick manual test
    col_name = input("Collection name: ")
    q = input("Query: ")
    chunks = retrieve_top_k(col_name, q, k=5)

    for c in chunks:
        print("-----")
        print(f"Rank: {c.get('rank', 'N/A')} | ID: {c.get('id', 'N/A')}")
        print(f"Path: {c['meta'].get('path', 'Unknown')}")
        print(f"Chunk index: {c['meta'].get('chunk_index', 'N/A')}")
        print(f"Score: {c['meta'].get('retrieval_score', 'N/A')} (distance: {c['meta'].get('raw_distance', 'N/A')})")
        print(f"Chunk size: {c['meta'].get('chunk_length_chars', len(c['code']))} chars")
        print(f"Code Preview:\n{c['code'][:400]}...")
        print("-----")

