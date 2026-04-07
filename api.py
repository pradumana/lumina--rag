"""
FastAPI server for the RAG pipeline.

Endpoints:
  POST /index          — upload and index a document
  POST /chat           — ask a question (with optional session memory)
  DELETE /session/{id} — clear a session's chat history
  GET  /health         — health check
"""
import os
import shutil
import uuid
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

from retriever import build_vectorstore, load_vectorstore, get_retriever
from graph import build_graph

load_dotenv()

app = FastAPI(
    title="Lumina",
    description="Shed light on your documents — RAG-powered Q&A with LangChain & LangGraph.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store: session_id -> list of messages
_sessions: dict[str, list] = {}

# Shared graph instance (lazy-loaded)
_rag_graph = None


def get_graph():
    global _rag_graph
    if _rag_graph is None:
        vectorstore = load_vectorstore()
        retriever = get_retriever(vectorstore)
        _rag_graph = build_graph(retriever)
    return _rag_graph


# ── Schemas ────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str
    session_id: Optional[str] = None   # pass to maintain conversation memory


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    sources: list[str]


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/index")
async def index_document(file: UploadFile = File(...)):
    """Upload a PDF or .txt file and index it into the vectorstore."""
    allowed = {".pdf", ".txt"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Use {allowed}.")

    tmp_path = f"/tmp/{uuid.uuid4()}{ext}"
    try:
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        build_vectorstore(tmp_path)
        # Reload graph with updated vectorstore
        global _rag_graph
        _rag_graph = None
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return {"message": f"'{file.filename}' indexed successfully."}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Ask a question. Pass session_id to maintain conversation context."""
    session_id = req.session_id or str(uuid.uuid4())
    history = _sessions.get(session_id, [])

    try:
        graph = get_graph()
    except Exception as e:
        raise HTTPException(500, f"Could not load vectorstore: {e}. Index a document first via POST /index.")

    result = graph.invoke({
        "question": req.question,
        "rewritten": "",
        "documents": [],
        "answer": "",
        "attempts": 0,
        "chat_history": history,
    })

    # Update session memory
    history.append(HumanMessage(content=req.question))
    history.append(AIMessage(content=result["answer"]))
    _sessions[session_id] = history

    sources = list({
        doc.metadata.get("source", "unknown")
        for doc in result.get("documents", [])
    })

    return ChatResponse(answer=result["answer"], session_id=session_id, sources=sources)


@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    """Clear conversation history for a session."""
    _sessions.pop(session_id, None)
    return {"message": f"Session '{session_id}' cleared."}
