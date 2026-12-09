# Physical deletion in ChromaDB

chromadb 1.5.9 | SQLite 3.37.2 | Python 3.10.7 | win32

## 1. Delete through Chroma's API

- Chroma API no longer returns the record: **True**
- Files containing the secret before delete: {'chroma.sqlite3': 7}
- Files containing the secret **after** delete: **{'chroma.sqlite3': 6}**

## 2. Where it is inside chroma.sqlite3

- journal mode: delete; free pages: 5; rows in embeddings_queue (operation log): 202
- Tables with rows that still contain the secret: **{'embeddings_queue': 1}**
- If the file contains the secret but no table row does, the bytes are in free pages or index segments that were marked deleted but not overwritten.

- embeddings_queue columns: ['seq_id', 'created_at', 'operation', 'topic', 'id', 'vector', 'encoding', 'metadata']

## 3. Which cleanup removes the bytes?

Applied cumulatively to a copy of chroma.sqlite3.

| step | occurrences of the secret in the file |
|---|---|
| start (copy of the file after delete) | 6 |
| a. checkpoint write-ahead log | 6 |
| b. FTS5 optimize (embedding_fulltext_search) | 6 |
| c. purge 1 operation-log rows containing the secret | 6 |
| d. VACUUM | 0 |

Note: step c edits Chroma's internal operation log. It is shown here to locate the data; doing it on a live database needs care (only for operations Chroma has already applied).
