import requests
import chromadb
from sentence_transformers import SentenceTransformer

# --- Config ---
PUBMED_SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_FETCH_URL  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
PUBMED_SUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
SEARCH_TERMS = [
    "Type 2 diabetes treatment",
    "Type 2 diabetes complications",
    "Type 2 diabetes vs Type 1 diabetes",
    "diabetes kidney disease management",
    "diabetes cardiovascular disease",
    "diabetes diagnosis criteria",
]
MAX_RESULTS = 30

# --- Setup ---
model      = SentenceTransformer("all-MiniLM-L6-v2")
client     = chromadb.PersistentClient(path="../data/chroma_db")
collection = client.get_or_create_collection("medical_papers")


def fetch_pubmed_ids(term, max_results):
    params = {
        "db": "pubmed",
        "term": term,
        "retmax": max_results,
        "retmode": "json"
    }
    response = requests.get(PUBMED_SEARCH_URL, params=params)
    ids = response.json()["esearchresult"]["idlist"]
    print(f"Found {len(ids)} articles for: {term}")
    return ids


def fetch_titles(ids):
    """Fetch article titles for a list of PubMed IDs."""
    params = {
        "db": "pubmed",
        "id": ",".join(ids),
        "retmode": "json"
    }
    response = requests.get(PUBMED_SUMMARY_URL, params=params)
    data = response.json()
    titles = {}
    for pid in ids:
        try:
            titles[pid] = data["result"][pid]["title"]
        except:
            titles[pid] = "Unknown Title"
    return titles


def fetch_abstracts(ids):
    params = {
        "db": "pubmed",
        "id": ",".join(ids),
        "rettype": "abstract",
        "retmode": "text"
    }
    response = requests.get(PUBMED_FETCH_URL, params=params)
    return response.text


def chunk_text(text, chunk_size=500, overlap=50):
    words  = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


def ingest():
    for term in SEARCH_TERMS:
        print(f"\nFetching: {term}")
        ids = fetch_pubmed_ids(term, MAX_RESULTS)

        print("Fetching titles...")
        titles = fetch_titles(ids)

        print("Fetching abstracts...")
        raw_text = fetch_abstracts(ids)

        print("Chunking and storing...")
        chunks = chunk_text(raw_text)
        for i, chunk in enumerate(chunks):
            embedding = model.encode(chunk).tolist()
            unique_id = f"{term[:20]}_{i}"

            # Assign a PubMed ID to this chunk based on position
            pubmed_id = ids[i % len(ids)]
            title = titles.get(pubmed_id, "Unknown Title")

            collection.add(
                documents=[chunk],
                embeddings=[embedding],
                ids=[unique_id],
                metadatas=[{
                    "pubmed_id": pubmed_id,
                    "title": title,
                    "search_term": term
                }]
            )
        print(f"Stored {len(chunks)} chunks for: {term}")

    print("\nIngestion complete!")


if __name__ == "__main__":
    ingest()