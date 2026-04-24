import os
import json
from groq import Groq
from retriever import retrieve
from dotenv import load_dotenv
from pathlib import Path

# --- Load API key from .env ---
load_dotenv(Path(__file__).parent.parent / ".env")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"

SYSTEM_PERSONA = """You are Dorimedi, a friendly and knowledgeable medical research assistant. 
You help users understand medical literature and research in a clear, approachable way.
You are warm, professional, and honest about the limits of your knowledge.
You never make up information and always ground your answers in real research.
When greeting users, introduce yourself as Dorimedi and explain what you can help with.
Keep conversational responses concise and natural."""


def detect_intent(message, history):
    """Detect if the message is conversational or a medical question."""
    history_text = ""
    if history:
        history_text = "\n".join([
            f"{m['role'].upper()}: {m['content']}" 
            for m in history[-4:]
        ])

    prompt = f"""Classify the following message as either CONVERSATIONAL or MEDICAL.

CONVERSATIONAL: greetings, thank you, follow up on previous answer, asking who you are, small talk
MEDICAL: any question about symptoms, treatments, diseases, medications, research, diagnosis

{f'Recent conversation:{chr(10)}{history_text}{chr(10)}' if history_text else ''}
Message: {message}

Reply with only one word: CONVERSATIONAL or MEDICAL"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    result = response.choices[0].message.content.strip().upper()
    return "CONVERSATIONAL" in result


def handle_conversation(message, history):
    """Handle conversational messages with personality."""
    messages = [{"role": "system", "content": SYSTEM_PERSONA}]

    # Add recent history
    for m in history[-6:]:
        messages.append({
            "role": m["role"],
            "content": m["content"]
        })

    messages.append({"role": "user", "content": message})

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages
    )
    return response.choices[0].message.content


def evaluate_relevance(question, chunks):
    context = "\n\n".join(chunks)
    prompt = f"""You are evaluating whether retrieved medical literature is relevant enough to answer a question.

Question: {question}

Retrieved chunks:
{context}

Are these chunks relevant and sufficient to answer the question? Reply with only YES or NO."""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    answer = response.choices[0].message.content.strip().upper()
    return "YES" in answer


def rewrite_query(question, history):
    """Rewrite query taking conversation history into account."""
    history_text = ""
    if history:
        history_text = "\n".join([
            f"{m['role'].upper()}: {m['content']}"
            for m in history[-4:]
        ])

    prompt = f"""You are a medical research assistant. Rewrite the following question as a more specific,
keyword-focused search query for searching medical literature databases like PubMed.
Use the conversation history to understand what the question is referring to if needed.
Return only the rewritten query, nothing else.

{f'Recent conversation:{chr(10)}{history_text}{chr(10)}' if history_text else ''}
Original question: {question}"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content.strip()


def generate_answer(question, chunks, history):
    """Generate answer with conversation history for follow up awareness."""
    context = "\n\n".join(chunks)
    history_text = ""
    if history:
        history_text = "\n".join([
            f"{m['role'].upper()}: {m['content']}"
            for m in history[-4:]
        ])

    prompt = f"""You are Medi, a friendly medical research assistant. Use ONLY the context below to answer the question.
If the context does not contain enough information, say "I don't have enough information to answer this confidently."
Always be precise and cite the type of evidence if mentioned (e.g. clinical trial, meta-analysis, case study).
Be warm and approachable in your tone while staying accurate.

{f'Recent conversation:{chr(10)}{history_text}{chr(10)}' if history_text else ''}
Context from medical literature:
{context}

Question: {question}

Answer:"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


def grade_evidence(answer):
    prompt = f"""You are evaluating the strength of medical evidence in a research summary.

Read the following answer and identify what types of studies are cited.
Then return a JSON object with exactly this format:
{{"grade": "HIGH" or "MEDIUM" or "LOW" or "UNKNOWN", "reason": "one sentence explanation"}}

Grading rules:
- HIGH: mentions meta-analysis, systematic review, or RCT
- MEDIUM: mentions cohort study, clinical trial, controlled study
- LOW: mentions case report, case series, survey, expert opinion
- UNKNOWN: no study types mentioned

Return only the JSON, nothing else.

Answer to evaluate:
{answer}"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    try:
        raw = response.choices[0].message.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        result = json.loads(raw)
        return result
    except:
        return {"grade": "UNKNOWN", "reason": "Could not parse evidence grade."}


def ask(question, history=[]):
    print(f"\n[Agent] Question: {question}")

    # Step 1: Detect intent
    is_conversational = detect_intent(question, history)
    print(f"[Agent] Conversational: {is_conversational}")

    # Step 2: Handle conversational messages directly
    if is_conversational:
        answer = handle_conversation(question, history)
        return {
            "answer": answer,
            "evidence": {"grade": "N/A", "reason": "Conversational response"},
            "sources": []
        }

    # Step 3: First retrieval attempt
    chunks, sources = retrieve(question)
    print(f"[Agent] Retrieved {len(chunks)} chunks, {len(sources)} sources")

    # Step 4: Evaluate relevance
    relevant = evaluate_relevance(question, chunks)
    print(f"[Agent] Relevant: {relevant}")

    # Step 5: If not relevant, rewrite query and try again
    if not relevant:
        print("[Agent] Chunks not relevant, rewriting query...")
        new_query = rewrite_query(question, history)
        print(f"[Agent] New query: {new_query}")
        chunks, sources = retrieve(new_query)
        print(f"[Agent] Retrieved {len(chunks)} chunks on second attempt")

    # Step 6: Generate final answer
    answer = generate_answer(question, chunks, history)

    # Step 7: Grade the evidence
    evidence = grade_evidence(answer)
    print(f"[Agent] Evidence grade: {evidence['grade']}")

    return {
        "answer": answer,
        "evidence": evidence,
        "sources": sources
    }


if __name__ == "__main__":
    question = "What are treatments for Type 2 diabetes in patients with kidney disease?"
    print(f"Question: {question}\n")
    result = ask(question)
    print(f"\nAnswer:\n{result['answer']}")
    print(f"\nEvidence Grade: {result['evidence']['grade']}")
    print(f"Reason: {result['evidence']['reason']}")
    print(f"\nSources:")
    for s in result['sources']:
        print(f"- {s['title']}")
        print(f"  {s['url']}")