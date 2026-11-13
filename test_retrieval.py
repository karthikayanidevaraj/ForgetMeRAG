
import chromadb

# Connect to our existing vector database
client = chromadb.PersistentClient(
    path="./chroma_data"
)

collection = client.get_or_create_collection(
    name="forgetmerag_chunks"
)

deleted_document_id = 13
preserved_document_id = 14

question = "What is the privacy project about?"

# STEP 1: Search the vector database
results = collection.query(
    query_texts=[question],
    n_results=5
)

returned_ids = results["ids"][0]
returned_texts = results["documents"][0]

print("Search question:", question)
print("\nRetrieved chunks:")

for chunk_id, text in zip(returned_ids, returned_texts):
    print(chunk_id, ":", text)

# STEP 2: Check that deleted vectors are absent
deleted_vector_ids = {
    "chunk_12",
    "chunk_13",
    "chunk_14"
}

leaked_ids = deleted_vector_ids.intersection(returned_ids)

print("\nDeleted vector IDs returned:", sorted(leaked_ids))

# STEP 3: Check all vectors belonging to deleted document
deleted_records = collection.get(
    where={"document_id": deleted_document_id}
)

print(
    "Vectors remaining for deleted document:",
    len(deleted_records["ids"])
)

# STEP 4: Verify preserved document remains searchable
preserved_results = collection.query(
    query_texts=["What is Student2 studying?"],
    where={"document_id": preserved_document_id},
    n_results=3
)

preserved_ids = preserved_results["ids"][0]

print(
    "Retrieved chunks for preserved document:",
    preserved_ids
)

# STEP 5: Report verification results
passed = (
    not leaked_ids
    and len(deleted_records["ids"]) == 0
    and len(preserved_ids) > 0
)

print(
    "\nRetrieval verification:",
    "PASSED" if passed else "FAILED"
)
