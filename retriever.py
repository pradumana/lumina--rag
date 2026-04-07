"""
Handles document loading, chunking, and vector store operations.
"""
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings


CHROMA_DIR = "./chroma_db"


def load_documents(file_path: str):
    """Load a PDF or text file into documents."""
    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path)
    return loader.load()


def build_vectorstore(file_path: str) -> Chroma:
    """Load, chunk, embed, and store documents in Chroma."""
    docs = load_documents(file_path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory=CHROMA_DIR)
    print(f"Indexed {len(chunks)} chunks from '{file_path}'")
    return vectorstore


def load_vectorstore() -> Chroma:
    """Load an existing Chroma vectorstore from disk."""
    embeddings = OpenAIEmbeddings()
    return Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)


def get_retriever(vectorstore: Chroma):
    """Return a retriever from the vectorstore."""
    return vectorstore.as_retriever(search_kwargs={"k": 4})
