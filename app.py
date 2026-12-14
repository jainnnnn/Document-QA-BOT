"""
Streamlit web interface for the Document Q&A Bot.

Run it with:
    python -m streamlit run app.py

The heavy lifting (reading, chunking, embeddings, retrieval, Gemini) is done
by the same modules in src/ that the terminal app uses.
"""

from pathlib import Path

import streamlit as st

from src.indexer import index_documents, list_pdfs
from src.qa import answer_question
from src.vector_store import VectorStore


BASE_DIR = Path(__file__).parent
DOCUMENTS_DIR = BASE_DIR / "documents"
DB_PATH = BASE_DIR / "chroma_db"

st.set_page_config(
    page_title="Document Q&A Bot",
    page_icon="📄",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the embedding model (first run can take a minute)...")
def load_vector_store():
    """Load the embedding model and open the database only once per session."""
    return VectorStore(db_path=str(DB_PATH))


def indexed_sources(vector_db):
    """Return the sorted list of filenames currently stored in the database."""
    try:
        data = vector_db.collection.get(include=["metadatas"])
    except Exception:
        return []

    return sorted({meta.get("source", "") for meta in data.get("metadatas", []) if meta})


# ---------------------------------------------------------------------------
# Indexing helpers
# ---------------------------------------------------------------------------
def save_uploads(uploaded_files):
    """Save Streamlit uploads into documents/ so they survive app restarts."""
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    saved = []

    for uploaded in uploaded_files:
        # Use only the file name, never a full path chosen by the upload.
        target = DOCUMENTS_DIR / Path(uploaded.name).name
        target.write_bytes(uploaded.getbuffer())
        saved.append(target.name)

    return saved


def build_index(vector_db, uploaded_files=None):
    """Save uploads (if any) and rebuild the index from documents/."""
    if uploaded_files:
        save_uploads(uploaded_files)

    progress = st.status("Building the index...", expanded=True)

    def report(message):
        progress.write(message)

    try:
        result = index_documents(
            vector_db,
            DOCUMENTS_DIR,
            reset_first=True,
            report=report,
        )
    except Exception as error:
        progress.update(label=f"Indexing failed: {error}", state="error", expanded=True)
        return {"pdfs_found": 0, "pdfs_indexed": 0, "chunks": 0, "files": []}

    if result["chunks"]:
        progress.update(
            label=(
                f"Index ready: {result['chunks']} chunks from "
                f"{result['pdfs_indexed']} PDF(s)."
            ),
            state="complete",
            expanded=False,
        )
        # Old answers may cite pages that no longer exist after a rebuild.
        st.session_state.messages = []
    else:
        progress.update(label="No readable text found.", state="error", expanded=True)

    return result


def show_evidence(evidence):
    """Show the retrieved chunks in a collapsible panel."""
    if not evidence:
        return

    with st.expander(f"Retrieved chunks ({len(evidence)})"):
        for index, item in enumerate(evidence, start=1):
            distance = item.get("distance")
            score = "—" if distance is None else f"{distance:.3f}"
            st.markdown(
                f"**[CHUNK {index}]** `{item['source']}` · page {item['page']} "
                f"· distance {score}"
            )
            st.text(item["text"])
            if index < len(evidence):
                st.divider()


def render_sources(sources):
    """Show a compact, de-duplicated source/page line under an answer."""
    if not sources:
        return

    labels = [f"{item['source']}, page {item['page']}" for item in sources]
    st.caption("Sources: " + " · ".join(labels))


def render_scope(source_filter):
    """Explain when the search was limited to one named document."""
    if source_filter:
        st.caption(
            f"Search scope: `{source_filter}` "
            "(that document was named in your question)"
        )


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


vector_db = load_vector_store()


# ---------------------------------------------------------------------------
# Sidebar: documents and settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📄 Document Q&A")
    st.caption("Answers are grounded in your PDFs, with file and page citations.")

    st.subheader("Add PDFs")
    uploaded_files = st.file_uploader(
        "Upload one or more PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Files are saved to the documents/ folder and then indexed.",
    )

    if st.button("Upload & index", type="primary", disabled=not uploaded_files):
        build_index(vector_db, uploaded_files)

    if st.button("Reindex documents/ folder"):
        build_index(vector_db)

    st.divider()
    st.subheader("Index")

    # Read the counts AFTER any button above may have rebuilt the index.
    chunk_count = vector_db.chunk_count()
    sources = indexed_sources(vector_db)

    st.metric("Chunks indexed", chunk_count)
    if sources:
        st.write("**Documents**")
        for name in sources:
            st.write(f"- {name}")
    else:
        st.info("No documents indexed yet.")

    if DOCUMENTS_DIR.exists():
        st.caption(f"PDFs in documents/: {len(list_pdfs(DOCUMENTS_DIR))}")

    st.divider()
    st.subheader("Settings")
    top_k = st.slider(
        "Chunks to use per answer",
        min_value=3,
        max_value=10,
        value=6,
        help="More chunks = more context, but slower and noisier.",
    )

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------
st.title("Ask your documents")
st.caption(
    "The bot only answers from the indexed PDFs. If the answer is not there, "
    "it says so instead of guessing."
)

if chunk_count == 0:
    st.info(
        "Upload one or more PDFs in the sidebar and press **Upload & index** "
        "(or put PDFs in the `documents/` folder and press **Reindex**)."
    )
    st.stop()

# Show the conversation so far.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_scope(message.get("source_filter"))
        render_sources(message.get("sources"))
        show_evidence(message.get("evidence"))

question = st.chat_input("Ask a question about your PDFs...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the documents and writing an answer..."):
            try:
                result = answer_question(question, vector_db, top_k=top_k)
                answer = result["answer"]
                answer_sources = result.get("sources", [])
                evidence = result.get("evidence", [])
                source_filter = result.get("source_filter")
            except Exception as error:
                answer = f"Something went wrong: {error}"
                answer_sources = []
                evidence = []
                source_filter = None

        st.markdown(answer)
        render_scope(source_filter)
        render_sources(answer_sources)
        show_evidence(evidence)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": answer_sources,
            "evidence": evidence,
            "source_filter": source_filter,
        }
    )
