
import sqlite3
import chromadb

DATABASE = "forgetmerag.db"

# Store ChromaDB data on our computer
client = chromadb.PersistentClient(path="./chroma_data")

# Create or open our collection
collection = client.get_or_create_collection(
    name="forgetmerag_chunks"
)


def store_chunks():
    connection = sqlite3.connect(DATABASE)
    cursor = connection.cursor()

    # Retrieve chunks and their owners from SQLite
    cursor.execute("""
        SELECT
            chunks.chunk_id,
            chunks.document_id,
            documents.user_id,
            chunks.content
        FROM chunks
        JOIN documents
            ON chunks.document_id = documents.document_id
    """)

    rows = cursor.fetchall()
    connection.close()

    if not rows:
        print("No chunks found in SQLite.")
        return

    ids = []
    documents = []
    metadatas = []

    for chunk_id, document_id, user_id, content in rows:
        ids.append(f"chunk_{chunk_id}")
        documents.append(content)

        metadatas.append({
            "chunk_id": chunk_id,
            "document_id": document_id,
            "user_id": user_id
        })

    # ChromaDB generates embeddings and stores the chunks
    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )

    print("Chunks stored in ChromaDB:", len(ids))


def search_chunks(question):
    results = collection.query(
        query_texts=[question],
        n_results=3
    )

    print("\nSearch question:", question)

    for chunk_id, content in zip(
        results["ids"][0],
        results["documents"][0]
    ):
        print("\nChunk ID:", chunk_id)
        print("Content:", content)


if __name__ == "__main__":
    store_chunks()

    search_chunks(
        "What is the privacy project about?"
    )
