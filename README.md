# 🤖 Simple RAG Agent

A minimal Retrieval-Augmented Generation (RAG) pipeline using **100% free tools**.

## Architecture

```
Your Question
     │
     ▼
[Embed Query]  ←── sentence-transformers (local, free)
     │
     ▼
[Vector Search] ←── ChromaDB (local, free)
     │
     ▼
[Top-K Chunks]
     │
     ▼
[LLM Generation] ←── Gemini 1.5 Flash (free API)
     │
     ▼
  Answer ✅
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get your free Gemini API key
- Go to https://aistudio.google.com
- Click "Get API Key"
- Copy your key

### 3. Add your API key
Open `rag.py` and replace:
```python
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

### 4. Add your documents
Put your `.txt` files inside the `docs/` folder.
Each line in a .txt file becomes one retrievable chunk.

### 5. Run it!
```bash
python rag.py
```

## Example Session

```
❓ Your question: What is RAG?

🔍 Retrieved 3 relevant chunks:
  [1] (ai_basics.txt) RAG stands for Retrieval-Augmented Generation...
  [2] (ai_basics.txt) In RAG, relevant documents are first retrieved...
  [3] (ai_basics.txt) Vector databases store embeddings...

🤖 Answer:
RAG (Retrieval-Augmented Generation) is a technique that combines
a retrieval system with a language model. It first retrieves relevant
documents from a database, then passes them as context to an LLM
to generate a grounded, accurate answer.
```

## Customization

| What to change | Where |
|---|---|
| Add more documents | Drop `.txt` files in `docs/` |
| Change embedding model | `SentenceTransformer("...")` in `rag.py` |
| Change LLM | Replace Gemini with any other API |
| Tune retrieval | Change `TOP_K` value |
| Bigger chunks | Increase `CHUNK_SIZE` and update chunking logic |
