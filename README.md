\# 🏥 Dorimedi — Agentic Medical Research Assistant



An intelligent medical research assistant powered by Retrieval-Augmented Generation (RAG) that answers clinical questions using real PubMed literature — with agentic query rewriting, evidence grading, and source citation.



\---



\## 🔍 What Makes This Different



Most RAG projects follow a fixed pipeline: retrieve → answer. Medi goes further:



\- \*\*Agentic Loop\*\* — if the first retrieval isn't relevant enough, the LLM rewrites the query using PubMed-style boolean operators and searches again automatically

\- \*\*Evidence Grading\*\* — every answer is tagged by study type strength (High / Medium / Low) based on whether it cites meta-analyses, cohort studies, case reports, etc.

\- \*\*Source Citations\*\* — every answer links back to the actual PubMed papers it was grounded in

\- \*\*Conversational Awareness\*\* — handles greetings, follow-up questions, and chat history so it feels like a real assistant, not a search engine

\- \*\*Honest by Design\*\* — refuses to answer when the retrieved context isn't sufficient, rather than hallucinating



\---



\## 🧠 Architecture

User Question

↓

Intent Detection (conversational vs medical)

↓

Semantic Search → ChromaDB (sentence-transformers embeddings)

↓

Relevance Evaluation (LLM-judged)

↓ (if not relevant)

Query Rewriting → Re-retrieval

↓

Answer Generation (grounded in retrieved chunks)

↓

Evidence Grading + Source Linking

↓

Response to User



\---



\## 🛠 Tech Stack



| Layer | Tool |

|---|---|

| LLM | Groq API (LLaMA 3.3 70B) |

| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |

| Vector Database | ChromaDB (local persistent) |

| Data Source | PubMed API (NCBI E-utilities) |

| Backend | FastAPI + Uvicorn |

| Frontend | Streamlit |



\---



\## 🚀 Getting Started



\### 1. Clone the repo

```bash

git clone https://github.com/YOUR\_USERNAME/medical-rag-assistant.git

cd medical-rag-assistant

```



\### 2. Create and activate virtual environment

```bash

python -m venv venv

venv\\Scripts\\activate  # Windows

source venv/bin/activate  # Mac/Linux

```



\### 3. Install dependencies

```bash

pip install chromadb sentence-transformers requests fastapi uvicorn streamlit groq python-dotenv

```



\### 4. Set up environment variables

Create a `.env` file in the root directory:

GROQ\_API\_KEY=your\_groq\_api\_key\_here

Get a free Groq API key at \[console.groq.com](https://console.groq.com)



\### 5. Ingest PubMed data

```bash

cd src

python ingest.py

```



\### 6. Start the API server

```bash

uvicorn api:app --reload

```



\### 7. Launch the UI (in a new terminal)

```bash

streamlit run app.py

```



Visit `http://localhost:8501` in your browser.



\---



\## 📁 Project Structure

medical-rag-assistant/

├── src/

│   ├── ingest.py       # Fetches PubMed abstracts, embeds and stores in ChromaDB

│   ├── retriever.py    # Semantic search over ChromaDB with metadata

│   ├── rag.py          # Agentic RAG pipeline with evidence grading

│   ├── api.py          # FastAPI backend

│   └── app.py          # Streamlit chat UI

├── .env                # API keys (not committed)

├── .gitignore

└── README.md



\---



\## 💡 Example Questions



\- \*"What are treatments for Type 2 diabetes in patients with kidney disease?"\*

\- \*"How does empagliflozin affect cardiovascular outcomes?"\*

\- \*"What is the difference between Type 1 and Type 2 diabetes?"\*

\- \*"What are the diagnosis criteria for diabetes?"\*



\---



\## ⚠️ Disclaimer



This tool is for \*\*research and educational purposes only\*\*. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider.

