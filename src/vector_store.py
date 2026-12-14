
from sentence_transformers import SentenceTransformer
import chromadb


# QA-tuned model: better than general models at matching a question to the
# passage that answers it. Same 384 dimensions and CPU speed as before.
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"


class VectorStore:
    """Stores document chunks in a local database and finds the most relevant ones."""

    def __init__(self, db_path="chroma_db", collection_name="document_collection",
                 model_name=DEFAULT_EMBEDDING_MODEL):

        # Load the model that turns text into numbers (embeddings) so we can compare meaning.
        print("Loading embedding model...")

        self.model = SentenceTransformer(model_name, device="cpu")

        # Create/open a local database folder on disk so data is kept between runs.
        self.client = chromadb.PersistentClient(path=db_path)

        # A collection is like a table that holds our document chunks.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        print("Vector database ready!")

    def chunk_count(self):
        """Return how many chunks are saved in the database."""
        return self.collection.count()

    def reset(self):
        """Delete all saved chunks.

        Needed when the embedding model changes, because old and new vectors
        live in different "number spaces" and cannot be mixed.
        """
        name = self.collection.name
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"}
        )
        print("Database cleared.")

    def add_chunks(self, chunks):

        if not chunks:
            raise ValueError("No text chunks available to store.")

        print("\nGenerating embeddings...")

        # Extract text from chunks
        texts = [chunk["text"] for chunk in chunks]

        # Convert text into numerical vectors
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True
        ).tolist()

        # Create unique IDs for each chunk (so re-running does not create duplicates)
        ids = [
            f"{chunk['source']}_page{chunk['page']}_chunk{chunk['chunk_index']}"
            for chunk in chunks
        ]

        # Store page and source information
        metadatas = [
            {
                "page": chunk["page"],
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"]
            }
            for chunk in chunks
        ]

        # Insert or update chunks in ChromaDB
        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(f"Successfully stored {len(chunks)} chunks!")

    def search(self, question, top_k=3, source=None):
        """Find the chunks closest in meaning to the question.

        `source` optionally restricts the search to one file, which is used
        when the question clearly names one of the indexed documents.
        """

        if self.collection.count() == 0:
            raise ValueError("The vector database is empty. Add documents first.")

        print("\nSearching for relevant chunks...")

        # Convert question into an embedding
        question_embedding = self.model.encode(
            [question],
            normalize_embeddings=True
        ).tolist()

        # Retrieve the most similar document chunks.
        # We also return embeddings so the QA layer can remove near-duplicate chunks.
        query = dict(
            query_embeddings=question_embedding,
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances", "embeddings"],
        )

        if source:
            query["where"] = {"source": source}
            print(f"Restricted to: {source}")

        results = self.collection.query(**query)

        return results
