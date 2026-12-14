
import tempfile
from pathlib import Path

from src.pdf_reader import extract_text_from_pdf
from src.chunker import create_chunks
from src.vector_store import VectorStore


# STEP 1: Locate the PDF
pdf_path = Path(__file__).parent / "documents" / "sample.pdf"

# Use a temporary database so this experiment never touches the real index
# in chroma_db/.
TEST_DB = Path(tempfile.gettempdir()) / "document_qa_test_db"


# STEP 2: Extract PDF text
print("\nReading PDF...")

pages = extract_text_from_pdf(pdf_path)


# STEP 3: Create overlapping chunks
print("\nCreating text chunks...")

chunks = create_chunks(
    pages,
    chunk_size=1000,
    overlap=200
)

print(f"Total chunks created: {len(chunks)}")


# STEP 4: Initialize the temporary vector database
vector_db = VectorStore(db_path=str(TEST_DB))
vector_db.reset()  # clean test index on every run


# STEP 5: Generate embeddings and store chunks
vector_db.add_chunks(chunks)


# STEP 6: Ask a question
question = "What is the main purpose of the virtual workspace?"

print("\nUSER QUESTION:")
print(question)


# STEP 7: Retrieve relevant chunks
results = vector_db.search(
    question,
    top_k=3
)


# STEP 8: Display retrieved results
print("\n" + "=" * 60)
print("RETRIEVED DOCUMENT CHUNKS")
print("=" * 60)

for i in range(len(results["documents"][0])):

    print(f"\nRESULT {i + 1}")

    metadata = results["metadatas"][0][i]

    print(f"Source: {metadata['source']}")
    print(f"Page: {metadata['page']}")
    print(f"Chunk: {metadata['chunk_index']}")

    print(f"Distance: {results['distances'][0][i]:.4f}")

    print("\nRetrieved Text:")
    print(results["documents"][0][i])

    print("-" * 60)


print("\nRetrieval completed successfully!")
