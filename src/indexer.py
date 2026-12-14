"""
Shared document indexing.

Both the terminal app (main.py) and the web app (app.py) use this module, so
the "read PDFs -> cut into chunks -> save to database" logic lives in one place.
"""

from pathlib import Path

from src.pdf_reader import extract_text_from_pdf
from src.chunker import create_chunks


def list_pdfs(documents_dir):
    """Find PDF files inside a folder (sorted so the order is stable)."""
    documents_dir = Path(documents_dir)
    if not documents_dir.exists():
        return []
    return sorted(documents_dir.glob("*.pdf"))


def index_documents(
    vector_db,
    documents_dir,
    reset_first=False,
    chunk_size=1000,
    overlap=200,
    report=print,
):
    """Read every PDF in the folder, split it into chunks, and store them.

    `report` is a function that receives progress messages, so the terminal
    can print them while Streamlit can show them in the UI.

    Returns a summary dict:
        pdfs_found, pdfs_indexed, chunks, files
    """
    pdf_files = list_pdfs(documents_dir)

    if not pdf_files:
        report(f"No PDF files found in: {documents_dir}")
        report("Put a PDF inside the documents/ folder and try again.")
        return {"pdfs_found": 0, "pdfs_indexed": 0, "chunks": 0, "files": []}

    # Clear old chunks first when rebuilding, so deleted or renamed PDFs do
    # not leave stale chunks behind.
    if reset_first:
        vector_db.reset()

    report(f"Found {len(pdf_files)} PDF(s) in documents/.")

    all_chunks = []
    indexed_files = []

    for pdf_path in pdf_files:
        report(f"Reading PDF: {pdf_path.name}")
        pages = extract_text_from_pdf(pdf_path)

        if not pages:
            report(f"Skipping {pdf_path.name}: no readable text found.")
            continue

        chunks = create_chunks(pages, chunk_size=chunk_size, overlap=overlap)
        report(f"  {pdf_path.name}: {len(chunks)} chunks.")
        all_chunks.extend(chunks)
        indexed_files.append(pdf_path.name)

    if not all_chunks:
        report("No text could be read from the PDFs.")
        report("If your PDF is a scan (pictures of text), it may need OCR.")
        return {"pdfs_found": len(pdf_files), "pdfs_indexed": 0, "chunks": 0, "files": []}

    vector_db.add_chunks(all_chunks)
    report(f"Indexed {len(all_chunks)} chunks from {len(indexed_files)} PDF(s).")

    return {
        "pdfs_found": len(pdf_files),
        "pdfs_indexed": len(indexed_files),
        "chunks": len(all_chunks),
        "files": indexed_files,
    }
