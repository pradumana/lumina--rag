"""
Entry point — index a document then run an interactive Q&A loop.

Usage:
    python main.py --index path/to/file.pdf   # index a document
    python main.py                             # chat with indexed docs
"""
import argparse
import os
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage, AIMessage
from retriever import build_vectorstore, load_vectorstore, get_retriever
from graph import build_graph

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Lumina — RAG Q&A with LangChain + LangGraph")
    parser.add_argument("--index", type=str, help="Path to a PDF or .txt file to index")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY not set. Copy .env.example to .env and fill it in.")

    # Index a new document if requested
    if args.index:
        build_vectorstore(args.index)
        print("Indexing complete. Run without --index to start chatting.")
        return

    # Load existing vectorstore
    print("Loading vectorstore...")
    vectorstore = load_vectorstore()
    retriever = get_retriever(vectorstore)
    rag_graph = build_graph(retriever)

    print("\nLumina is ready. Type 'quit' to exit.\n")
    chat_history = []
    while True:
        question = input("You: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        result = rag_graph.invoke({
            "question": question,
            "rewritten": "",
            "documents": [],
            "answer": "",
            "attempts": 0,
            "chat_history": chat_history,
        })
        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=result["answer"]))
        print(f"\nAssistant: {result['answer']}\n")


if __name__ == "__main__":
    main()
