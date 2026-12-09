
import sqlite3
import chromadb

connection = sqlite3.connect("forgetmerag.db")
cursor = connection.cursor()

client = chromadb.PersistentClient(path="./chroma_data")
collection = client.get_or_create_collection(
    name="forgetmerag_chunks"
)

# Check the deleted document
cursor.execute(
    "SELECT COUNT(*) FROM documents WHERE document_id = ?",
    (13,)
)
deleted_document_count = cursor.fetchone()[0]

# Check that Student2's document still exists
cursor.execute(
    "SELECT COUNT(*) FROM documents WHERE document_id = ? AND user_id = ?",
    (14, 14)
)
other_document_count = cursor.fetchone()[0]

# Check Student2's chunks
cursor.execute(
    "SELECT chunk_id FROM chunks WHERE document_id = ?",
    (14,)
)
other_chunk_ids = [row[0] for row in cursor.fetchall()]

# Check associated vectors in ChromaDB
other_vector_ids = [f"chunk_{cid}" for cid in other_chunk_ids]
existing_vectors = collection.get(ids=other_vector_ids)["ids"]

# Check deleted vectors
deleted_vectors = collection.get(
    ids=["chunk_12", "chunk_13", "chunk_14"]
)["ids"]

connection.close()

print("Deleted document records:", deleted_document_count)
print("Other user's document records:", other_document_count)
print("Other user's chunk IDs:", other_chunk_ids)
print("Other user's stored vectors:", existing_vectors)
print("Deleted vectors still present:", deleted_vectors)

passed = (
    deleted_document_count == 0
    and other_document_count == 1
    and len(existing_vectors) == len(other_chunk_ids)
    and len(deleted_vectors) == 0
)

print("Isolation test:", "PASSED" if passed else "FAILED")
