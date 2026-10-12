# RAG over a PDF with LangChain + Pinecone + Groq

A small Q&A app over the **Union Budget 2023 speech** (`documents/budget_speech.pdf`).
You ask a question, the app finds the most relevant chunks of the PDF in Pinecone,
and an LLM on Groq answers using only those chunks.

Everything is in [test.ipynb](test.ipynb). Run the cells top to bottom.

## The stack

| Step | Tool | Notes |
|---|---|---|
| Load PDF | `PyPDFDirectoryLoader` | One `Document` per page (58 pages) |
| Chunk | `RecursiveCharacterTextSplitter` | `chunk_size=800`, `chunk_overlap=50` → ~140 chunks |
| Embed | `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`) | Runs locally, free, 384-dim vectors |
| Store / search | Pinecone serverless index `langchainvector` | Cosine similarity, `dimension=384` |
| Generate | `ChatGroq` with `openai/gpt-oss-120b` | Free-tier friendly, fast |

## Flow

```
PDF ──► pages ──► chunks ──► embeddings ──► Pinecone
                                              │
question ──► embedding ──► top-k similar chunks ┘
                                │
                     prompt(context + question) ──► LLM ──► answer
```

## Setup

Full step-by-step setup is in the [top-level README](../README.md). In short:

1. Create a virtual env and run `pip install -r LLMAPP/requirements.txt`.
2. Copy `.env.example` to `.env` in this folder and add your Groq and Pinecone keys.
3. Open `test.ipynb`, select the `.venv` kernel, and run all cells.

## Q&A

### Why are we using LangChain here?

Strictly, you could build this RAG app without it: call `pypdf`, `sentence-transformers`,
the `pinecone` client and the `groq` client yourself. LangChain gives every piece of the
pipeline a **common interface**, so the pieces plug into each other and can be swapped
with a one-line change.

### Does it have built-in components for RAG? How do they help?

Yes. Each RAG step has a ready-made component, and this notebook uses one for each:

| RAG step | LangChain component used | What it saves you from writing |
|---|---|---|
| Load | `PyPDFDirectoryLoader` (`langchain_community`) | Looping over files, reading every page, attaching `source`/`page` metadata. Returns a list of `Document(page_content, metadata)` |
| Split | `RecursiveCharacterTextSplitter` (`langchain_text_splitters`) | Chunking logic. It tries to split on paragraphs, then lines, then words, so chunks don't cut sentences in half. It also keeps metadata on each chunk |
| Embed | `HuggingFaceEmbeddings` (`langchain_huggingface`) | Loading the model and batching. Gives `embed_query()` / `embed_documents()` |
| Store / retrieve | `PineconeVectorStore` (`langchain_pinecone`) | Embedding the text, formatting upserts, storing the text as metadata, and turning query results back into `Document`s. You just call `add_documents()` and `similarity_search()` |
| Prompt | `ChatPromptTemplate` (`langchain_core`) | String formatting into chat messages with `{context}` / `{question}` placeholders |
| LLM | `ChatGroq` (`langchain_groq`) | The HTTP calls to Groq and the message format |
| Parse | `StrOutputParser` (`langchain_core`) | Pulling the plain text out of the model's response object |
| Chain | The `\|` operator (LCEL) | Wiring the steps together: `prompt \| llm \| parser` runs one after another with `.invoke()` |

**Why this matters, with examples:**

- To switch from Groq to OpenAI, replace `ChatGroq(...)` with `ChatOpenAI(...)`. The chain stays the same.
- To switch from Pinecone to FAISS or Chroma, replace `PineconeVectorStore` with `FAISS` or `Chroma`. `similarity_search()` stays the same.
- Text files instead of PDFs: use `DirectoryLoader` / `TextLoader`. Everything downstream still receives `Document`s.

**What LangChain does *not* do for you:** choose chunk size, choose `k`, write a good prompt,
or keep ingestion free of duplicates. Those are still your design decisions. The duplicate
vectors bug in this project happened inside LangChain's `from_documents()`.

## What each cell does

| Cell | What it does |
|---|---|
| 0 | Imports the LangChain components: PDF loader, text splitter, embeddings, Groq LLM and Pinecone vector store |
| 1 | `load_dotenv()` reads `.env`, so `GROQ_API_KEY` and `PINECONE_API_KEY` become environment variables |
| 2 | `import os`, used to read those keys with `os.environ[...]` |
| 3 | Defines `read_doc(directory)`, which loads every PDF in a folder as one `Document` per page |
| 4 | Loads `documents/` and prints the page count (58) |
| 5 | Defines `chunk_data()`, which splits pages into ~800-character chunks with 50 characters of overlap so context isn't lost at the boundaries |
| 6 | Chunks the pages and prints the chunk count (~140) |
| 7 | Loads the local `all-MiniLM-L6-v2` embedding model. It downloads once, then runs offline with no API key |
| 8 | Embeds a test sentence to confirm the vector size is **384**, which the Pinecone index dimension must match |
| 9 | Connects to Pinecone, creates the `langchainvector` index (384 dims, cosine) if missing, optionally wipes it (`RESET_INDEX`), and prints the stats |
| 10 | Builds a stable ID per chunk (`file-page-chunk#`) and uploads the chunks. Re-running overwrites them instead of duplicating them |
| 11 | Defines `retrieve_query()`: embeds the question and returns the top `k=2` most similar chunks |
| 12 | Imports the prompt template and the output parser |
| 13 | Creates the Groq LLM (`openai/gpt-oss-120b`), a grounding prompt ("answer only from the context"), and the chain `prompt \| llm \| StrOutputParser()` |
| 14 | Defines `retrieve_answers()`: retrieves chunks, joins them into one context string, and runs the chain with the context and the question |
| 15 | Asks a sample question and prints the answer |

## Things worth pointing out to trainees

- **The embedding dimension must match the index.** MiniLM gives 384 dims, so the index is
  created with `dimension=384`. If you switch to a different embedding model, you must create a new index.
- **Same model for indexing and querying.** The question is embedded with the same model as the chunks.
- **Idempotent ingestion.** `PineconeVectorStore.from_documents()` assigns random IDs, so every
  re-run uploads the same chunks again (we ended up with 840 vectors for 140 chunks, and search
  returned the same chunk twice). Passing deterministic `ids=` fixes this.
- **"Stuff" strategy.** All retrieved chunks are stuffed into a single prompt. This is simple and works
  while `k × chunk_size` fits in the model's context window.
- **Grounding prompt.** The prompt tells the model to answer only from the context and to say
  "I don't know" otherwise. This reduces hallucination.
- **LLM models get retired.** The notebook originally used `llama-3.3-70b-versatile`, which Groq
  removed (error `404 model_not_found`). To see which models your key can use:
  ```python
  from groq import Groq
  print([m.id for m in Groq().models.list().data])
  ```

## Try this

- Change `k` in `retrieve_query()` (for example 2 → 5) and compare the answers.
- Change `chunk_size` / `chunk_overlap`, re-index (set `RESET_INDEX = True` once), and compare.
- Add a second PDF to `documents/` and ask questions that span both files.
- Return sources: print `d.metadata["page_label"]` for each retrieved chunk to show citations.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `KeyError: 'GROQ_API_KEY'` | `.env` is missing or not in the notebook's folder |
| `404 model_not_found` | Model retired. Pick one from the list above |
| Same chunk returned twice | Old duplicates in Pinecone. Set `RESET_INDEX = True`, run cell 9 once, then set it back to `False` |
| Pinecone dimension mismatch error | The index was created with a different embedding model. Delete it or use a new `index_name` |
| `langchain-community` deprecation warning | Harmless for now. The PDF loader still works |
