
import sqlite3

connection = sqlite3.connect("forgetmerag.db")
cursor = connection.cursor()

cursor.execute("""
    SELECT
        users.user_id,
        documents.document_id,
        chunks.chunk_id,
        chunks.content
    FROM users
    JOIN documents
        ON users.user_id = documents.user_id
    JOIN chunks
        ON documents.document_id = chunks.document_id
    WHERE documents.document_id = ?
    ORDER BY chunks.chunk_id
""", (13,))

results = cursor.fetchall()

for row in results:
    print(row)

connection.close()
