
def create_chunks(pages, chunk_size=1000, overlap=200):
    """
    Split extracted PDF pages into small overlapping text chunks.

    Why chunks? The AI works better when we give it small relevant pieces
    instead of a whole document. Overlap keeps context from being cut badly.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    all_chunks = []

    for page_data in pages:

        text = " ".join(page_data["text"].split())  # clean extra spaces/newlines
        page_number = page_data["page"]
        source = page_data["source"]

        # Skip pages without extractable text
        if not text.strip():
            continue

        start = 0
        chunk_index = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            # Try to cut at a natural boundary (space) so we don't split mid-word.
            if end < len(text):
                split_at = text.rfind(" ", start + int(chunk_size * 0.6), end)
                if split_at != -1:
                    end = split_at

            chunk_text = text[start:end].strip()

            if chunk_text:
                all_chunks.append({
                    "text": chunk_text,
                    "page": page_number,
                    "source": source,
                    "chunk_index": chunk_index
                })

            # Move forward, but keep a little overlap for context.
            next_start = end - overlap
            if next_start <= start:
                next_start = end  # safety guard to avoid getting stuck
            start = next_start
            chunk_index += 1

    return all_chunks
