"""
Simple RAG (Retrieval-Augmented Generation) Pipeline
=====================================================
Tools used:
  - sentence-transformers  → local embeddings
  - ChromaDB               → local vector database
  - Google Gemini API      → LLM for answer generation

Install:
  pip install sentence-transformers chromadb google-genai
"""

import os
import glob
from typing import List, Dict, Tuple

import chromadb
import google.genai as genai
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DOCS_FOLDER = "./docs"
CHUNK_SIZE = 1
TOP_K = 3
MODEL_NAME = "gemini-3.1-flash-lite"


# ─────────────────────────────────────────────
# STEP 1: LOAD & CHUNK DOCUMENTS
# ─────────────────────────────────────────────
def load_documents(folder: str) -> List[Dict]:
    """
    Reads all .txt files from the folder.
    Each line becomes one chunk.
    Returns a list of {'id': str, 'text': str, 'source': str}
    """
    chunks = []
    files = glob.glob(os.path.join(folder, "*.txt"))

    if not files:
        print(f"⚠️  No .txt files found in '{folder}'. Add documents first.")
        return chunks

    for filepath in files:
        filename = os.path.basename(filepath)
        with open(filepath, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]

        for i, line in enumerate(lines):
            chunks.append({
                "id": f"{filename}_{i}",
                "text": line,
                "source": filename
            })

    print(f"✅ Loaded {len(chunks)} chunks from {len(files)} file(s).")
    return chunks


# ─────────────────────────────────────────────
# STEP 2: CREATE EMBEDDINGS & STORE IN CHROMADB
# ─────────────────────────────────────────────
def build_vector_store(chunks: List[Dict]):
    """
    Embeds all chunks using sentence-transformers
    and stores them in a local ChromaDB collection.
    """
    print("\n📐 Loading embedding model (sentence-transformers)...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    print("🗄️  Setting up ChromaDB vector store...")
    client = chromadb.Client()
    collection = client.get_or_create_collection(name="knowledge_base")

    if not chunks:
        print("⚠️  No chunks to store in vector DB.")
        return collection, embedder

    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metadatas = [{"source": c["source"]} for c in chunks]
    embeddings = embedder.encode(texts, show_progress_bar=True).tolist()

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"✅ Stored {len(chunks)} chunks in vector store.")
    return collection, embedder


# ─────────────────────────────────────────────
# STEP 3: RETRIEVE RELEVANT CHUNKS
# ─────────────────────────────────────────────
def retrieve(query: str, collection, embedder, top_k: int = TOP_K) -> List[str]:
    """
    Embeds the user query and finds the most similar chunks.
    """
    query_embedding = embedder.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )

    retrieved_texts = results["documents"][0] if results.get("documents") else []
    metadatas = results["metadatas"][0] if results.get("metadatas") else []

    print(f"\n🔍 Retrieved {len(retrieved_texts)} relevant chunks:")
    for i, (text, meta) in enumerate(zip(retrieved_texts, metadatas), 1):
        source = meta.get("source", "unknown")
        print(f"  [{i}] ({source}) {text[:80]}...")

    return retrieved_texts


# ─────────────────────────────────────────────
# STEP 4: GENERATE ANSWER WITH GEMINI
# ─────────────────────────────────────────────
def generate_answer(query: str, context_chunks: List[str]) -> str:
    """
    Builds a prompt with the retrieved context and sends it to Gemini.
    """
    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing. Set it in your environment first."
        )

    client = genai.Client(api_key=GEMINI_API_KEY)

    context = "\n".join([f"- {chunk}" for chunk in context_chunks]) if context_chunks else "No relevant context found."

    prompt = f"""You are a helpful AI assistant. Answer the question below
using ONLY the provided context. If the answer is not in the context, say
"I don't have enough information to answer that."

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )
    return response.text

# ─────────────────────────────────────────────
# STEP 5: FULL RAG PIPELINE
# ─────────────────────────────────────────────
def rag_query(query: str, collection, embedder) -> str:
    """
    Full pipeline: retrieve relevant chunks → generate answer.
    """
    context_chunks = retrieve(query, collection, embedder)

    if not context_chunks:
        return "I don't have enough information to answer that."

    try:
        answer = generate_answer(query, context_chunks)
        return answer
    except Exception as e:
        return f"Error generating answer: {e}"
        


# ─────────────────────────────────────────────
# MAIN — Interactive Q&A loop
# ─────────────────────────────────────────────
def main():
    print("=" * 50)
    print("  🤖 Simple RAG Agent")
    print("=" * 50)

    if not GEMINI_API_KEY:
        print("❌ GEMINI_API_KEY environment variable is not set.")
        print("   Set it before running the script.")
        return

    chunks = load_documents(DOCS_FOLDER)
    collection, embedder = build_vector_store(chunks)

    print("\n✅ RAG system ready! Type your questions below.")
    print("   (type 'exit' to quit)\n")

    while True:
        query = input("❓ Your question: ").strip()

        if query.lower() in ("exit", "quit", "q"):
            print("👋 Goodbye!")
            break

        if not query:
            continue

        print("\n💭 Thinking...")
        answer = rag_query(query, collection, embedder)
        print(f"\n🤖 Answer:\n{answer}\n")
        print("-" * 50)


if __name__ == "__main__":
    main()