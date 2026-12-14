
import re
from collections import Counter
from pathlib import Path

import pymupdf


def _lines(text):
    """Split page text into non-empty, trimmed lines."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def _normalize(line):
    """Lowercase a line and hide digits so page numbers do not break matches."""
    return " ".join(re.sub(r"\d+", "#", line.lower()).split())


def _remove_repeated_headers(pages, header_lines=2, footer_lines=2, min_page_ratio=0.3):
    """Remove running headers/footers that repeat on many pages.

    Textbooks and lecture notes often repeat the same title or page number at
    the top or bottom of every page. If we keep those lines, they dominate the
    embeddings: a chunk that merely contains the title can look like a great
    match for a question about the title's topic, even when the rest of the
    chunk is a table of contents or a reference list.

    We only look at the first/last few lines of each page, and only remove a
    line if it appears on at least 30% of the pages.
    """
    total = len(pages)
    if total < 3:
        return 0

    counts = Counter()
    for page in pages:
        lines = _lines(page["text"])
        candidates = lines[:header_lines] + lines[-footer_lines:]
        for line in candidates:
            counts[_normalize(line)] += 1

    minimum = max(2, int(total * min_page_ratio))
    repeated = {line for line, count in counts.items() if count >= minimum}

    if not repeated:
        return 0

    for page in pages:
        lines = _lines(page["text"])
        kept = [line for line in lines if _normalize(line) not in repeated]
        if kept:  # never wipe a page completely
            page["text"] = "\n".join(kept)

    return len(repeated)


def extract_text_from_pdf(pdf_path):
    """
    Extract text from a PDF while preserving page numbers.

    Args:
        pdf_path: Path to the PDF document.

    Returns:
        A list of dictionaries containing page number and text.
    """

    pdf_path = Path(pdf_path)

    # Check whether the PDF exists
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Check whether the file is actually a PDF
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Please provide a PDF file.")

    extracted_pages = []

    # Open the PDF document
    with pymupdf.open(pdf_path) as pdf:

        print(f"Total pages: {len(pdf)}")

        # Read each page individually
        for page_number, page in enumerate(pdf, start=1):

            # Extract text from the current page
            text = page.get_text("text").strip()

            # Store page information
            page_data = {
                "page": page_number,
                "source": pdf_path.name,
                "text": text
            }

            extracted_pages.append(page_data)

    removed = _remove_repeated_headers(extracted_pages)
    if removed:
        print(f"Removed {removed} repeated header/footer line(s).")

    return extracted_pages
