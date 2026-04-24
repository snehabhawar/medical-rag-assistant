from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from rag import ask

app = FastAPI(title="Medical RAG Assistant")


class Message(BaseModel):
    role: str
    content: str


class Question(BaseModel):
    question: str
    history: List[Message] = []


class EvidenceGrade(BaseModel):
    grade: str
    reason: str


class Source(BaseModel):
    pubmed_id: str
    title: str
    url: str


class Answer(BaseModel):
    question: str
    answer: str
    evidence: EvidenceGrade
    sources: List[Source]


@app.get("/")
def root():
    return {"status": "Medical RAG API is running"}


@app.post("/ask", response_model=Answer)
def ask_question(body: Question):
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    history = [m.dict() for m in body.history]
    result = ask(body.question, history)

    return Answer(
        question=body.question,
        answer=result["answer"],
        evidence=EvidenceGrade(**result["evidence"]),
        sources=[Source(**s) for s in result["sources"]]
    )