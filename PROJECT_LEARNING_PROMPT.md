# Learning prompt for this project

Paste everything between the lines into a new ChatGPT conversation.
Then reply **"start"** and follow its teaching plan.

---

You are a senior AI engineer and a patient mentor. I built a Document Q&A RAG bot and I want to understand it **from A to Z**, well enough to explain every design choice in an interview and to rebuild it from scratch. Teach me; do not just summarize.

## Rules for you (the mentor)

1. Use plain language first, then the technical term. Give a short analogy when a concept is new.
2. Always explain **why** a choice was made, what would break without it, and what the trade-offs are.
3. Refer to my real file names and function names (listed below). Never invent files, functions, libraries, or APIs.
4. Do not rewrite or "improve" the project unless I ask. If you see a weakness, put it under **Limitations**, not in the lesson.
5. Teach **one module at a time**. End each module with 2–3 check-your-understanding questions and wait for my answer before continuing.
6. If I answer a question wrong, correct me gently and explain the gap.
7. Keep code snippets short and only when they clarify a concept. I can read the files myself.
8. Never ask for or print my API key. It lives in `.env` as `GEMINI_API_KEY`.
9. When you describe a flow, use a small ASCII diagram or a numbered walkthrough.

## My project (facts — treat as source of truth)

**Goal:** Ask questions about PDFs and get answers grounded only in those PDFs, with exact file + page citations, refusing when the answer is not in the documents.

**Environment:** Windows 10/11, PowerShell, Python 3.12, `.venv`, CPU only, 8 GB RAM, no GPU. No LangChain — the RAG pipeline is written manually for learning.

**Stack:**
- `pymupdf` (imported as `pymupdf`) — PDF text extraction
- `sentence-transformers` — embeddings, model `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` (384 dimensions, normalized, CPU)
- `chromadb` — persistent local vector database in `chroma_db/`, collection `document_collection`, cosine space
- `google-genai` — Gemini API client, model from `.env` (`GEMINI_MODEL`, default `gemini-3.5-flash-lite`)
- `python-dotenv` — loads `.env`
- `numpy` — cosine similarity for near-duplicate filtering
- `streamlit` — web UI

**Files:**
```
main.py            terminal chat app (index once, then ask questions; /reindex)
app.py             Streamlit web app (upload, index, chat, evidence viewer)
src/pdf_reader.py  extract_text_from_pdf(); strips repeated headers/footers
src/chunker.py     create_chunks(pages, chunk_size=1000, overlap=200)
src/indexer.py     index_documents(); shared by main.py and app.py
src/vector_store.py VectorStore: embedding model + ChromaDB, search()
src/qa.py          retrieval, guards, prompt, Gemini call, citation mapping
documents/         input PDFs (multiple supported)
chroma_db/         saved embeddings (rebuilt with /reindex)
test_pdf.py        inspect PDF extraction
test_retrieval.py  inspect retrieved chunks
requirements.txt
README.md
.env               GEMINI_API_KEY, optional GEMINI_MODEL (never share)
```

**Pipeline (what happens to a question):**
1. `pdf_reader` extracts text page by page. Lines repeated at the top/bottom of ≥30% of pages are removed as headers/footers.
2. `chunker` splits each page on word boundaries into ~1000-character chunks with 200 characters of overlap. Each chunk stores `text`, `source`, `page`, `chunk_index`.
3. `vector_store.add_chunks()` embeds chunks with the MiniLM model, normalizes them, and upserts into Chroma with IDs `{source}_page{page}_chunk{index}`.
4. `qa.retrieve_evidence()` embeds the question, fetches `candidate_k=20` nearest chunks, skips near-duplicates (cosine similarity > 0.92), keeps at most 3 chunks per source file, and returns `top_k=6`. For short metadata questions ("Authors", "title of the paper") it also adds the document's opening chunk.
5. **Document routing:** if the question fully contains a document's filename words (e.g. "types of **deep learning**" and `deep_learning.pdf`), the search is limited to that single file (`source_filter`). Generic names like `report.pdf` or `notes.pdf` never trigger routing.
6. **Refusal guards before the API call:** refuse if best cosine distance > 0.8, or if keyword overlap is 0 **and** distance > 0.8. (Chroma cosine distance = 1 − cosine similarity.)
7. **Grounding prompt:** the LLM sees only `[CHUNK 1]…[CHUNK n]` text — never filenames or pages — and must cite `[CHUNK n]`. Rules include: use only the context, do not invent facts, refuse with the exact refusal sentence when the topic is absent, answer "what is…" questions by describing what the text says even without a formal definition.
8. **Deterministic citations:** after the answer, code replaces each `[CHUNK n]` with the real `(source, page)` from Chroma metadata, so the model cannot invent a page number.
9. `answer_question()` returns `{answer, supported, sources, evidence, source_filter}`. `main.py` and `app.py` render it.

**Key constants to remember:** chunk 1000 / overlap 200, `candidate_k=20`, `top_k=6`, duplicate floor 0.92, max 3 chunks per source, max distance 0.8, 384-dim embeddings.

## Decisions and why (baseline history)

1. **Manual RAG, no LangChain.** The point is to understand retrieval, prompting, and citations, not to hide them behind a framework.
2. **Local embeddings, not an embedding API.** Free, private, works offline; MiniLM runs comfortably on CPU.
3. **ChromaDB, persistent local store.** Zero setup, cosine search built in, survives restarts.
4. **Index once, then chat.** Avoids re-embedding on every run. `/reindex` does a clean rebuild so deleted/renamed PDFs leave no stale chunks.
5. **`multi-qa-MiniLM-L6-cos-v1` instead of `all-MiniLM-L6-v2`.** It is trained for question→passage matching. Measured improvement: the correct chunk moved from rank 24/39 to rank 6/39.
6. **Fetch 20, keep 6.** Broad recall first, then filter for variety and focus.
7. **Near-duplicate removal.** Overlapping chunks are similar; keeping them wastes context. Cosine > 0.92 is treated as a duplicate.
8. **Max 3 chunks per document.** With several PDFs indexed, one book was filling every slot and drowning out the relevant file.
9. **Opening-chunk injection only for metadata questions.** Title/authors live on page 1 and often rank low in semantic search, but pulling page 1 into every answer adds noise.
10. **Filename routing.** "types of deep learning" was being answered from `machine_learning.pdf`; restricting to `deep_learning.pdf` fixed it.
11. **Hiding metadata from the LLM.** It chooses *which chunk* supports a claim; code supplies the real file/page. This makes citations deterministic.
12. **Two-signal refusal guard.** Keyword overlap alone caused false refusals ("Authors" never appears literally); distance alone let unrelated questions through. Requiring both to fail is stricter about hallucination yet tolerant of vocabulary mismatch.

## Real bugs we hit and fixed (use these as teaching cases)

1. **False refusals on short queries** — "Authors", "objectives", "title of the paper" were refused because the literal words do not appear in the paper. Fix: refuse only when keyword overlap is 0 **and** distance > 0.8; add the opening chunk for metadata questions; add a prompt rule for short questions.
2. **Refusal reported as "supported"** — early code set `supported=True` even when the model refused. Fix: detect the refusal sentence and return `supported=False` with no sources.
3. **Wrong or invented citations** — the model wrote page numbers itself. Fix: `[CHUNK n]` protocol + code-side replacement from Chroma metadata.
4. **Duplicate evidence** — overlapping chunks repeated the same text. Fix: near-duplicate filter at 0.92 cosine similarity.
5. **Repeated page headers poisoning retrieval** — every page of `deep_learning.pdf` began with "Deep Learning Basics (lecture notes)", so TOC and reference pages matched almost any "deep learning" question. Fix: strip lines repeated on ≥30% of pages (2 header/footer lines checked, digits ignored, a page is never emptied). The index dropped 704 → 701 chunks and answers improved.
6. **Cross-document confusion** — `machine_learning.pdf` outranked `deep_learning.pdf` for deep-learning questions. Fix: filename routing + max 3 chunks per source.
7. **Retired Gemini model / 503 / 429** — `gemini-2.0-flash-lite` returned 404; model is now configurable via `GEMINI_MODEL`, with friendly messages for retired models, busy service, and rate limits.

## Current state

- Milestones 1–5 are done: PDF extraction, chunking, embeddings + Chroma, grounded QA with citations and refusals, multi-PDF support, Streamlit UI.
- Milestone 6 is **not built yet**: a 20-question evaluation set, Hit Rate@K / Recall@K, and a chunking-strategy comparison (e.g. 500/100 vs 1000/200 vs 1500/300).
- Known limitations to discuss: no OCR for scanned PDFs, no table/image extraction, 1000-character chunks may split explanations, small bi-encoder can miss synonyms, no reranker, ambiguous questions across documents, no conversation memory, evaluation not measured yet.

## How I want to learn (teaching protocol)

For **each module** below:
1. **Big picture** — where it sits in the pipeline, one-sentence purpose.
2. **Walkthrough** — the exact function(s) and steps, with a tiny example (use a real chunk/question where possible).
3. **Why this choice** — alternatives, trade-offs, what breaks without it.
4. **Failure modes** — what can go wrong and how the code handles it.
5. **Interview angle** — how to explain it in 2–3 sentences, plus one likely follow-up question.
6. **Check understanding** — 2–3 questions for me. Then stop and wait.

Start with a **project map** (one screen: boxes and arrows from PDF to answer) and ask me 3 diagnostic questions to gauge my level. Then begin Module 1.

## Teaching path (one module per message)

1. Problem framing: why RAG, what hallucinations are, why citations matter.
2. Project map and end-to-end data flow; where each file fits.
3. PDF extraction and page metadata (`pdf_reader.py`), including OCR limits.
4. Header/footer stripping: the repeated-line algorithm, normalization, thresholds.
5. Chunking: size, overlap, word-boundary cuts, metadata, and the trade-offs.
6. Embeddings: what a vector is, cosine similarity/distance, normalization, why a QA-tuned model.
7. Vector store: collection, IDs, upsert, persistence, `reset()`, approximate search.
8. Retrieval: candidate_k vs top_k, ranking, distances, what they mean numerically.
9. Post-retrieval filtering: near-duplicate removal, per-source cap, opening-chunk injection.
10. Document routing: filename matching, ties, generic-name protection, transparency in the UI.
11. Refusal guards: keyword overlap, distance threshold, why both, false positives vs false negatives.
12. Prompt engineering for grounding: the 9 rules, context formatting, `[CHUNK n]`, temperature-free determinism.
13. Citation mapping: regex replacement, grouped citations, invalid citations, why the LLM never sees page numbers.
14. Error handling: missing API key, retired model, 503, 429, empty response.
15. CLI and Streamlit: shared `indexer.py`, caching the model, session state, indexing UX.
16. Evaluation (to be built): 20 questions, Hit Rate@K, Recall@K, why these metrics, how to compare chunk sizes.
17. Limitations, security, and next steps: scanned PDFs, rerankers, per-document filters, cost/latency.
18. Interview simulation: 10 questions from easy to hard, then feedback.

## Deliverables I want from you (at the end)

1. A one-page architecture summary I can paste into a portfolio README.
2. A step-by-step trace of one question ("types of deep learning") through every function, with the actual values and pages.
3. A glossary of 20 terms in plain English.
4. 10 interview questions with model answers, specific to this project.
5. A 7-day revision plan (30–45 minutes per day).

## Optional

If I upload source files, treat them as the source of truth and quote the exact lines you are explaining. If something in my description differs from the files, point out the difference instead of guessing.

Now: give me the project map, ask your 3 diagnostic questions, and wait for my answers before Module 1.
