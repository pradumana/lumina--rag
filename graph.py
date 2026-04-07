"""
LangGraph workflow:
  rewrite -> retrieve -> grade -> [web_search if empty] -> generate -> (retry if needed)
Supports conversation memory via chat_history in state.
"""
from typing import TypedDict, List, Optional
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
import os


# ── State ──────────────────────────────────────────────────────────────────────

class RAGState(TypedDict):
    question: str           # original user question
    rewritten: str          # query-rewritten version
    documents: List[Document]
    answer: str
    attempts: int
    chat_history: List      # list of HumanMessage / AIMessage


# ── Nodes ──────────────────────────────────────────────────────────────────────

def rewrite_query(state: RAGState) -> RAGState:
    """Rewrite the question for better vector search, considering chat history."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Given the conversation history and the latest user question, "
         "rewrite the question to be a standalone, search-optimized query. "
         "Return only the rewritten query, nothing else."),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ])
    chain = prompt | llm
    result = chain.invoke({
        "history": state.get("chat_history", []),
        "question": state["question"],
    })
    return {**state, "rewritten": result.content}


def retrieve(state: RAGState, retriever) -> RAGState:
    """Retrieve relevant documents using the rewritten query."""
    docs = retriever.invoke(state["rewritten"])
    return {**state, "documents": docs}


def grade_documents(state: RAGState) -> RAGState:
    """Filter out clearly irrelevant documents."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = ChatPromptTemplate.from_template(
        "Is this document relevant to the question?\n"
        "Question: {question}\nDocument: {doc}\n"
        "Answer with only 'yes' or 'no'."
    )
    chain = prompt | llm

    filtered = []
    for doc in state["documents"]:
        result = chain.invoke({"question": state["rewritten"], "doc": doc.page_content})
        if "yes" in result.content.lower():
            filtered.append(doc)

    return {**state, "documents": filtered}


def web_search(state: RAGState) -> RAGState:
    """Fallback: search the web when no relevant docs were found."""
    try:
        from langchain_community.tools.tavily_search import TavilySearchResults
        tool = TavilySearchResults(max_results=3)
        results = tool.invoke(state["rewritten"])
        web_docs = [
            Document(page_content=r["content"], metadata={"source": r["url"]})
            for r in results
        ]
        print(f"[web_search] fetched {len(web_docs)} results from the web")
        return {**state, "documents": web_docs}
    except Exception as e:
        print(f"[web_search] skipped ({e})")
        return state


def generate(state: RAGState) -> RAGState:
    """Generate an answer from context + conversation history."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant. Answer the question using the context below. "
         "If the context doesn't contain enough information, say so.\n\n"
         "Context:\n{context}"),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ])
    chain = prompt | llm

    context = "\n\n".join(doc.page_content for doc in state["documents"])
    result = chain.invoke({
        "context": context,
        "history": state.get("chat_history", []),
        "question": state["question"],
    })
    return {**state, "answer": result.content, "attempts": state.get("attempts", 0) + 1}


# ── Edges ──────────────────────────────────────────────────────────────────────

def needs_web_search(state: RAGState) -> str:
    """After grading: go to web_search if no docs passed, else generate."""
    return "web_search" if not state["documents"] else "generate"


def should_retry(state: RAGState) -> str:
    """After generate: retry once if answer signals missing info."""
    no_info = ["don't have enough", "not enough information", "cannot answer", "no information"]
    if any(p in state["answer"].lower() for p in no_info) and state["attempts"] < 2:
        return "retry"
    return "end"


# ── Graph builder ──────────────────────────────────────────────────────────────

def build_graph(retriever):
    """Build and compile the enhanced LangGraph RAG workflow."""

    def retrieve_node(state): return retrieve(state, retriever)

    graph = StateGraph(RAGState)

    graph.add_node("rewrite", rewrite_query)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_documents)
    graph.add_node("web_search", web_search)
    graph.add_node("generate", generate)

    graph.set_entry_point("rewrite")
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "grade")

    graph.add_conditional_edges("grade", needs_web_search, {
        "web_search": "web_search",
        "generate": "generate",
    })
    graph.add_edge("web_search", "generate")

    graph.add_conditional_edges("generate", should_retry, {
        "retry": "rewrite",
        "end": END,
    })

    return graph.compile()
