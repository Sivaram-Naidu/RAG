# RAG with LangChain, Pinecone and Groq

A hands-on Retrieval-Augmented Generation (RAG) project. It answers questions about a PDF
(the Union Budget 2023 speech) using:

- **LangChain** to wire the pipeline together
- **HuggingFace `all-MiniLM-L6-v2`** for embeddings (runs locally, free)
- **Pinecone** as the vector database (free tier works)
- **Groq** (`openai/gpt-oss-120b`) as the LLM (free tier works)

```
PDF ──► pages ──► chunks ──► embeddings ──► Pinecone
                                              │
question ──► embedding ──► top-k similar chunks ┘
                                │
                     prompt(context + question) ──► LLM ──► answer
```

## Project structure

```
.
├── README.md                  ← you are here (setup)
├── .gitignore
└── LLMAPP/
    ├── README.md              ← detailed guide: each cell, LangChain Q&A, exercises
    ├── test.ipynb             ← the RAG notebook
    ├── requirements.txt
    ├── .env.example           ← copy to .env and add your keys
    └── documents/
        └── budget_speech.pdf  ← the source document
```

## Prerequisites

- Python **3.10+** (tested on 3.12)
- VS Code with the Jupyter extension, or Jupyter Notebook / JupyterLab
- Free accounts:
  - Groq: <https://console.groq.com> → **API Keys** → Create
  - Pinecone: <https://app.pinecone.io> → **API Keys** → Create

## Setup

**1. Clone the repo**

```bash
git clone https://github.com/Sivaram-Naidu/RAG.git
cd RAG
```

**2. Create a virtual environment and install the packages**

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r LLMAPP/requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r LLMAPP/requirements.txt
```

The first install takes a few minutes, because `sentence-transformers` pulls in PyTorch.

**3. Add your API keys**

Copy the example file and paste in your own keys:

```bash
cp LLMAPP/.env.example LLMAPP/.env      # Windows: copy LLMAPP\.env.example LLMAPP\.env
```

```
GROQ_API_KEY=gsk_...
PINECONE_API_KEY=pcsk_...
```

> Never commit `.env`. It's already listed in `.gitignore`.

**4. Run the notebook**

1. Open `LLMAPP/test.ipynb`.
2. Select the `.venv` interpreter as the kernel.
3. Run all cells top to bottom.

On the first run:

- The embedding model (~90 MB) downloads automatically.
- A Pinecone index named `langchainvector` is created in **your** account.
- The PDF chunks are uploaded to it.

The last cell asks a sample question. Change `our_query` to ask your own.

## Next steps

Read **[LLMAPP/README.md](LLMAPP/README.md)**. It covers:

- What each notebook cell does
- Why we use LangChain, and which of its built-in components handle each RAG step
- Teaching points: embedding dimensions, duplicate-free ingestion, and grounding prompts
- Exercises and troubleshooting

## Common setup problems

| Problem | Fix |
|---|---|
| `KeyError: 'GROQ_API_KEY'` | `.env` must be inside `LLMAPP/`, next to the notebook |
| Kernel can't find `langchain_*` | The notebook kernel isn't your `.venv`. Change it at the top right of the notebook |
| `Activate.ps1 cannot be loaded` (Windows) | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once |
| `404 model_not_found` from Groq | The model was retired. Pick another from <https://console.groq.com/docs/models> |
