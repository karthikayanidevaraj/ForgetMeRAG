
import sqlite3
import chromadb

DATABASE = "forgetmerag.db"

client = chromadb.PersistentClient(
    path="./chroma_data"
)

collection = client.get_or_create_collection(
    name="forgetmerag_chunks"
)


def delete_document(user_id, document_id):
    connection = sqlite3.connect(DATABASE)
    connection.execute("PRAGMA foreign_keys = ON")
    cursor = connection.cursor()

    try:
        # STEP 1: Confirm the document belongs to the user
        cursor.execute("""
            SELECT document_id
            FROM documents
            WHERE document_id = ? AND user_id = ?
        """, (document_id, user_id))

        if cursor.fetchone() is None:
            print("Document not found for this user.")
            return False

        # STEP 2: Find all associated chunks
        cursor.execute("""
            SELECT chunk_id
            FROM chunks
            WHERE document_id = ?
        """, (document_id,))

        chunk_ids = [
            row[0] for row in cursor.fetchall()
        ]

        vector_ids = [
            f"chunk_{chunk_id}"
            for chunk_id in chunk_ids
        ]

        print("Deleting document:", document_id)
        print("Associated chunk IDs:", chunk_ids)
        print("Associated vector IDs:", vector_ids)

        # STEP 3: Remove vectors from ChromaDB
        if vector_ids:
            collection.delete(ids=vector_ids)

        print("Vector deletion requested.")

        # STEP 4: Remove chunks from SQLite
        cursor.execute("""
            DELETE FROM chunks
            WHERE document_id = ?
        """, (document_id,))

        # STEP 5: Remove original document
        cursor.execute("""
            DELETE FROM documents
            WHERE document_id = ? AND user_id = ?
        """, (document_id, user_id))

        connection.commit()

        # STEP 6: Verify deletion
        cursor.execute("""
            SELECT COUNT(*)
            FROM documents
            WHERE document_id = ?
        """, (document_id,))

        remaining_documents = cursor.fetchone()[0]

        cursor.execute("""
            SELECT COUNT(*)
            FROM chunks
            WHERE document_id = ?
        """, (document_id,))

        remaining_chunks = cursor.fetchone()[0]

        remaining_vectors = (
            collection.get(ids=vector_ids)["ids"]
            if vector_ids else []
        )

        print("Remaining documents:", remaining_documents)
        print("Remaining chunks:", remaining_chunks)
        print("Remaining vectors:", len(remaining_vectors))

        verified = (
            remaining_documents == 0
            and remaining_chunks == 0
            and len(remaining_vectors) == 0
        )

        if verified:
            print("Deletion verification PASSED!")
        else:
            print("Deletion verification FAILED!")

        return verified

    except Exception as error:
        connection.rollback()
        print("Deletion error:", error)
        print("Check both databases for partial deletion.")
        return False

    finally:
        connection.close()


if __name__ == "__main__":
    delete_document(
        user_id=13,
        document_id=13
    )
