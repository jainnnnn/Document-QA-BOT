# Document Q&A Bot

Ask questions about your PDFs and get answers with file and page citations.

## Key Features

1. **Two jobs, no confusion**
   - First we *index* documents: read PDFs, cut them into small chunks, and save them in a local database.
   - Then we *ask questions*: search the saved chunks and let Gemini write an answer.

2. **No repeated work**
   - Previously `main.py` re-read and re-embedded the PDF on every run.
   - Now it checks the saved database (`chroma_db/`) and skips indexing if data is already there.

3. **All PDFs in `documents/`**
   - Multi-PDF support. Type `/reindex` inside the chat to rebuild the index after adding/changing files.

4. **Better answers**
   - Chunks now avoid cutting words in half.
   - Retrieval returns a "distance" score. If no chunk is close enough, the bot says it cannot find the answer instead of making one up.
   - The Gemini model name can be set in `.env` (`GEMINI_MODEL=...`).

5. **Web app**
   - `app.py` gives the same bot a Streamlit interface: upload PDFs, rebuild the index, chat, and inspect the retrieved chunks.
   - The terminal app (`main.py`) still works exactly as before; both share `src/indexer.py`.

6. **Multi-document questions**
   - Repeated page headers/footers (page titles, page numbers) are stripped before chunking, so they no longer dominate the search.
   - If a question names a document (e.g. "types of deep learning" with `deep_learning.pdf`), the search is limited to that file and the UI shows a "Search scope" line.
   - Otherwise retrieved chunks are spread across documents (at most 3 per file) instead of one book filling every slot.

## Setup

1. Activate the virtual environment (Windows PowerShell):

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies (if not installed yet):

   ```powershell
   pip install -r requirements.txt
   ```

3. Create `.env` in the project root:

   ```env
   GEMINI_API_KEY=your_real_key_here
   # optional: choose a different Gemini model
   # GEMINI_MODEL=gemini-3.5-flash-lite
   ```

4. Put your PDF files inside `documents/`.

The first run downloads the embedding model (about 90 MB) and caches it locally.

## Configuration (defaults)

| Setting | Value | Where |
|---|---|---|
| Embedding model | `multi-qa-MiniLM-L6-cos-v1` (384 dims, CPU) | `src/vector_store.py` |
| Chunk size / overlap | 1000 / 200 characters | `src/chunker.py` |
| Candidates fetched | 20 | `src/qa.py` |
| Chunks used per answer | 6 | `src/qa.py` |
| Near-duplicate threshold | 0.92 cosine similarity | `src/qa.py` |
| Max chunks per document | 3 | `src/qa.py` |
| Refusal distance | best distance > 0.8 | `src/qa.py` |
| Answer model | `GEMINI_MODEL` in `.env` (default `gemini-3.5-flash-lite`) | `src/qa.py` |

ChromaDB returns cosine **distance**: `0` is an identical match, larger is less similar.

## Run (web app)

```powershell
.\.venv\Scripts\streamlit run app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

In the web app you can:

- upload one or more PDFs and press **Upload & index**
- press **Reindex documents/ folder** after adding files manually
- ask questions in the chat box
- see the sources under each answer and expand **Retrieved chunks** to inspect the evidence

## Run (terminal app)

```powershell
.\.venv\Scripts\python.exe main.py
```

On first run it will index the PDFs. Next runs go straight to the question loop.

Inside the chat:

- type a question and press Enter
- type `/reindex` to rebuild the index after adding/changing PDFs (it clears old chunks first)
- type `exit` to quit

## Test scripts

```powershell
.\.venv\Scripts\python.exe test_pdf.py          # see raw text extracted from the sample PDF
.\.venv\Scripts\python.exe test_retrieval.py    # see which chunks are retrieved for a sample question
```

`test_retrieval.py` uses a temporary database, so it does not change your real index in `chroma_db/`.

## How it works (plain words)

1. **Read**: `src/pdf_reader.py` pulls text from each PDF page and removes lines that repeat on most pages (running headers/footers).
2. **Cut**: `src/chunker.py` cuts text into small overlapping pieces (chunks).
3. **Store**: `src/vector_store.py` converts chunks to numbers (embeddings) and saves them in `chroma_db/`.
4. **Search**: your question is converted to numbers too, and the closest chunks are found.
5. **Answer**: `src/qa.py` gives those chunks to Gemini with strict rules: use only this text and answer only when the documents support it. The AI cites `[CHUNK n]`, then our code replaces each citation with the real file and page from the database, so page numbers are never invented.

`src/indexer.py` holds the shared indexing loop, so `main.py` and `app.py`
use exactly the same pipeline.

## Project files

```
main.py            terminal chat app
app.py             Streamlit web app
src/pdf_reader.py  PDF -> pages of text (strips repeated headers/footers)
src/chunker.py     pages -> overlapping chunks
src/indexer.py     read all PDFs -> chunks -> database (shared)
src/vector_store.py embeddings + ChromaDB search
src/qa.py          retrieval, grounding rules, Gemini call, citations
documents/         input PDFs
chroma_db/         saved vector database (rebuilt by /reindex)
test_pdf.py        inspect PDF extraction
test_retrieval.py  inspect retrieval on a temporary database
```

## Screenshots

<img width="1917" height="1078" alt="Screenshot 2026-12-23 231753" src="https://github.com/user-attachments/assets/c31c8aa8-45eb-4c14-83cf-6f2051bdb56d" />

<img width="1917" height="1078" alt="Screenshot 2026-12-23 230902" src="https://github.com/user-attachments/assets/4d0cecfa-ff4d-47cf-9f27-e2209f0434eb" />

<img width="1917" height="1078" alt="Screenshot 2026-12-23 231151" src="https://github.com/user-attachments/assets/608be3b5-797d-4277-8760-ecb96dc4dec5" />

<img width="1917" height="1078" alt="Screenshot 2026-12-23 232251" src="https://github.com/user-attachments/assets/cda1a0c2-e968-4c8b-9a80-cef75cd04525" />



## Limitations

- Scanned PDFs (images of text) need OCR; this project only extracts embedded text.
- Tables, formulas, and images are not understood.
- Fixed 1000-character chunks can split an explanation across two chunks.
- The small local embedding model can miss synonyms and cross-document ambiguity.
- No conversation memory: every question is answered independently.


## Future Enhancements

- **Automated RAG evaluation (evals):** Build a labeled QA test set (e.g., 20–30 questions across the PDFs, including out-of-scope questions) to measure retrieval metrics like **Hit Rate@K** / **Recall@K**, citation accuracy, and refusal accuracy—and use it to compare chunking strategies and embedding models (e.g., via Ragas or a lightweight Python script).
