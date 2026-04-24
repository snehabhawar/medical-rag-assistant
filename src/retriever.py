import chromadb
from sentence_transformers import SentenceTransformer

# --- Setup ---
model      = SentenceTransformer("all-MiniLM-L6-v2")
client     = chromadb.PersistentClient(path="../data/chroma_db")
collection = client.get_or_create_collection("medical_papers")


def retrieve(query, top_k=3):
    """Given a question, find the most relevant chunks and their metadata."""
    
    # Step 1: Convert the question into an embedding
    query_embedding = model.encode(query).tolist()
    
    # Step 2: Search ChromaDB for the closest matching chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas"]
    )
    
    # Step 3: Return chunks and their metadata together
    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]
    
    # Step 4: Build source list — deduplicated by PubMed ID
    seen = set()
    sources = []
    for meta in metadatas:
        pid = meta.get("pubmed_id", "")
        if pid and pid not in seen:
            seen.add(pid)
            sources.append({
                "pubmed_id": pid,
                "title": meta.get("title", "Unknown Title"),
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pid}/"
            })
    
    return chunks, sources


if __name__ == "__main__":
    question = "What are treatments for Type 2 diabetes in patients with kidney disease?"
    chunks, sources = retrieve(question)
    
    print("Top chunks:\n")
    for i, chunk in enumerate(chunks):
        print(f"--- Chunk {i+1} ---")
        print(chunk)
        print()
    
    print("Sources:")
    for s in sources:
        print(f"- {s['title']}")
        print(f"  {s['url']}")