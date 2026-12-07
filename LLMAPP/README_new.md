# How this RAG notebook works (`test.ipynb`)

## Ingestion pipeline (PDF → Pinecone)
1. **Parse** (cell 3): pypdf reads every PDF in `new_docs/` and turns each page into text with its file name and page number.
2. **Chunk** (cell 5): each page is split into ~800-character pieces with 50 characters of overlap, so sentences at the edges aren't lost.
3. **Tag** (cell 10): each chunk gets a `week` number taken from its page's "Week N —" heading.
4. **Embed + store** (cell 10): `all-MiniLM-L6-v2` turns each chunk into a list of 384 numbers (its vector, i.e. its position in "meaning space"). Pinecone stores the vector with a stable ID (`file-page-chunk#`) and the chunk text, so re-running replaces old vectors instead of duplicating them.

## Retrieval pipeline (question → answer)
5. **Embed the question** (cell 11): the question is turned into a vector with the same model.
6. **Search** (cell 11): Pinecone returns the 4 stored chunks whose vectors are most similar to the question. If the question says "week N", only that week's chunks are searched, because the model can't match week numbers by meaning.
7. **Answer** (cell 14): the chunks are put into a prompt, and the Groq LLM writes an answer using only that text, or says "I don't know".

## Why cosine similarity instead of Euclidean distance?
- Cosine similarity checks whether two vectors **point in the same direction** (similar meaning) and ignores how long they are.
- Euclidean distance measures the straight-line gap between the points, so a difference in vector length can push similar texts apart.
- `all-MiniLM-L6-v2` was trained to be compared with cosine similarity, so cosine is the recommended metric for it.
- This model outputs vectors of length 1, and for such vectors both metrics rank results in the same order. Cosine is still the safe default if you switch to a model that doesn't do this.
