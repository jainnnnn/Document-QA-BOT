
from pathlib import Path

from src.indexer import index_documents
from src.vector_store import VectorStore
from src.qa import answer_question


# Where the project files live
BASE_DIR = Path(__file__).parent
DOCUMENTS_DIR = BASE_DIR / "documents"
DB_PATH = BASE_DIR / "chroma_db"


def ask_questions(vector_db):
    """Simple chat loop: ask a question, get an answer based on the documents."""
    print("\n" + "=" * 55)
    print("DOCUMENT Q&A BOT")
    print("=" * 55)
    print("Ask questions about your PDFs.")
    print("Commands: /reindex (reload all PDFs) | exit (quit)")

    while True:
        question = input("\nYour question: ").strip()

        if not question:
            print("Please enter a question.")
            continue

        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        # Support "/reindex" alone, or "/reindex your question" on one line.
        if question.lower().startswith("/reindex"):
            print("\nRebuilding the index from all PDFs in documents/...")
            index_documents(vector_db, DOCUMENTS_DIR, reset_first=True)
            question = question[len("/reindex"):].strip()
            if not question:
                continue

        print("\nGenerating answer...")

        try:
            result = answer_question(question, vector_db, top_k=6)
            print("\nANSWER:")
            print(result["answer"])

            if result.get("source_filter"):
                print(
                    f"\nSearched only in: {result['source_filter']} "
                    "(that document was named in your question)"
                )

            # Show the REAL pages retrieved from the database (not written by the AI).
            if result["sources"]:
                print("\nEVIDENCE RETRIEVED (pages from the database):")
                for item in result["sources"]:
                    print(
                        f"  - {item['source']}, page {item['page']} "
                        f"(distance {item['distance']})"
                    )
            else:
                print("\nEVIDENCE: none (answer was refused)")

        except Exception as error:
            print(f"\nError: {error}")


def main():
    print("Starting Document Q&A Bot...")

    # 1. Open/create the local database
    vector_db = VectorStore(db_path=str(DB_PATH))

    # 2. Only read and embed documents if the database is empty
    #    (this saves time and avoids redoing work every run)
    if vector_db.chunk_count() == 0:
        print("\nNo saved document data found. Indexing documents now (first run)...")
        index_documents(vector_db, DOCUMENTS_DIR)
    else:
        print(f"\nFound {vector_db.chunk_count()} saved chunks in the database. Skipping indexing.")
        print("Tip: type /reindex to reload ALL PDFs after you add or change them.")

    # 3. Start the question loop
    if vector_db.chunk_count() == 0:
        print("\nCannot start Q&A because there is no document data yet.")
        return

    ask_questions(vector_db)


if __name__ == "__main__":
    main()
