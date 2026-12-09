# Original prototype

The first version of ForgetMeRAG, kept for comparison: one owner per
document, SQLite + ChromaDB, deletion by chunk ids without lineage,
hard-coded test document ids, and unfiltered search (`search_chunks()`).
Its behaviour is what the evaluation calls the **naive** strategy.

Run from inside this folder, e.g. `python database.py`, then
`python vector_store.py`, `python deletion.py`.

The current system is in `../forgetmerag/`.
