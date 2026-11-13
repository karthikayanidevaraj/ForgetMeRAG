
import csv
import hashlib
import sqlite3
import statistics
import tempfile
import time

import chromadb


USERS = 100
DOCS_PER_USER = 3
CHUNKS_PER_DOC = 2


def make_embedding(text):
    # Deterministic synthetic 32-dimensional vector
    digest = hashlib.sha256(text.encode()).digest()
    return [(value / 127.5) - 1 for value in digest]


def percentile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return (
        ordered[lower] * (1 - fraction)
        + ordered[upper] * fraction
    )


def create_store(db_path, chroma_client, name, use_lineage):
    connection = sqlite3.connect(db_path)

    connection.executescript("""
        CREATE TABLE documents (
            document_id INTEGER PRIMARY KEY,
            content TEXT NOT NULL
        );

        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY,
            document_id INTEGER NOT NULL,
            content TEXT NOT NULL
        );
    """)

    if use_lineage:
        connection.execute("""
            CREATE TABLE lineage (
                user_id INTEGER NOT NULL,
                document_id INTEGER NOT NULL,
                chunk_id TEXT NOT NULL,
                vector_id TEXT NOT NULL
            )
        """)

    connection.commit()

    collection = chroma_client.get_or_create_collection(
        name=name
    )

    return connection, collection


def insert_document(
    connection,
    collection,
    doc_id,
    user_id,
    chunks,
    embeddings,
    use_lineage
):
    start = time.perf_counter()

    content = " ".join(chunks)
    connection.execute(
        "INSERT INTO documents VALUES (?, ?)",
        (doc_id, content)
    )

    vector_ids = [
        f"doc_{doc_id}_chunk_{i}"
        for i in range(len(chunks))
    ]

    for vector_id, chunk in zip(vector_ids, chunks):
        connection.execute(
            "INSERT INTO chunks VALUES (?, ?, ?)",
            (vector_id, doc_id, chunk)
        )

    if use_lineage:
        for vector_id in vector_ids:
            connection.execute(
                "INSERT INTO lineage VALUES (?, ?, ?, ?)",
                (user_id, doc_id, vector_id, vector_id)
            )

    connection.commit()

    collection.add(
        ids=vector_ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=[
            {"document_id": doc_id, "user_id": user_id}
            for _ in chunks
        ]
    )

    return (time.perf_counter() - start) * 1000


def delete_document(connection, collection, doc_id):
    start = time.perf_counter()

    rows = connection.execute(
        "SELECT vector_id FROM lineage WHERE document_id = ?",
        (doc_id,)
    ).fetchall()

    vector_ids = [row[0] for row in rows]

    # Remove vector records
    if vector_ids:
        collection.delete(ids=vector_ids)

    # Remove lineage and document records
    connection.execute(
        "DELETE FROM lineage WHERE document_id = ?",
        (doc_id,)
    )
    connection.execute(
        "DELETE FROM chunks WHERE document_id = ?",
        (doc_id,)
    )
    connection.execute(
        "DELETE FROM documents WHERE document_id = ?",
        (doc_id,)
    )
    connection.commit()

    elapsed_ms = (time.perf_counter() - start) * 1000

    # Verify after stopping the timer
    remaining_sql = connection.execute(
        "SELECT COUNT(*) FROM documents WHERE document_id = ?",
        (doc_id,)
    ).fetchone()[0]

    remaining_chunks = connection.execute(
        "SELECT COUNT(*) FROM chunks WHERE document_id = ?",
        (doc_id,)
    ).fetchone()[0]

    remaining_lineage = connection.execute(
        "SELECT COUNT(*) FROM lineage WHERE document_id = ?",
        (doc_id,)
    ).fetchone()[0]

    remaining_vectors = collection.get(ids=vector_ids)["ids"]

    verified = (
        remaining_sql == 0
        and remaining_chunks == 0
        and remaining_lineage == 0
        and len(remaining_vectors) == 0
    )

    return elapsed_ms, verified


def show_stats(label, values):
    print(f"\n{label}")
    print(f"  Mean: {statistics.mean(values):.3f} ms")
    print(f"  P50:  {statistics.median(values):.3f} ms")
    print(f"  P95:  {percentile(values, 95):.3f} ms")
    print(f"  P99:  {percentile(values, 99):.3f} ms")


def main():
    baseline_times = []
    lineage_times = []
    deletion_times = []
    verification_results = []

    # Temporary files prevent modifying our existing project data
    with tempfile.TemporaryDirectory() as temp_dir:
        client = chromadb.PersistentClient(path=temp_dir + "/chroma")

        baseline_db, baseline_collection = create_store(
            temp_dir + "/baseline.db",
            client,
            "baseline_collection",
            False
        )

        lineage_db, lineage_collection = create_store(
            temp_dir + "/lineage.db",
            client,
            "lineage_collection",
            True
        )

        print("Preparing 100 users x 3 documents...")

        for user_id in range(1, USERS + 1):
            for doc_number in range(DOCS_PER_USER):
                doc_id = (
                    (user_id - 1) * DOCS_PER_USER
                    + doc_number + 1
                )

                chunks = [
                    f"Synthetic user {user_id} document {doc_id} "
                    f"contains example passage {i} about privacy."
                    for i in range(CHUNKS_PER_DOC)
                ]

                embeddings = [
                    make_embedding(chunk)
                    for chunk in chunks
                ]

                # Alternate insertion order to reduce order bias
                if doc_id % 2 == 0:
                    order = [True, False]
                else:
                    order = [False, True]

                for use_lineage in order:
                    if use_lineage:
                        db = lineage_db
                        collection = lineage_collection
                    else:
                        db = baseline_db
                        collection = baseline_collection

                    elapsed = insert_document(
                        db,
                        collection,
                        doc_id,
                        user_id,
                        chunks,
                        embeddings,
                        use_lineage
                    )

                    if use_lineage:
                        lineage_times.append(elapsed)
                    else:
                        baseline_times.append(elapsed)

        print("Inserted 300 documents in each configuration.")

        # Delete one document per synthetic user
        for user_id in range(1, USERS + 1):
            doc_id = (user_id - 1) * DOCS_PER_USER + 1

            elapsed, verified = delete_document(
                lineage_db,
                lineage_collection,
                doc_id
            )

            deletion_times.append(elapsed)
            verification_results.append(verified)

        print("Completed 100 deletion requests.")

        expected_remaining = USERS * (DOCS_PER_USER - 1)

        remaining_documents = lineage_db.execute(
            "SELECT COUNT(*) FROM documents"
        ).fetchone()[0]

        remaining_vectors = lineage_collection.count()

        expected_vectors = expected_remaining * CHUNKS_PER_DOC

        print("Remaining documents:", remaining_documents)
        print("Remaining vectors:", remaining_vectors)
        print(
            "Deletion checks passed:",
            sum(verification_results),
            "of",
            len(verification_results)
        )

        assert remaining_documents == expected_remaining
        assert remaining_vectors == expected_vectors
        assert all(verification_results)

        baseline_db.close()
        lineage_db.close()

    # Save detailed measurements for our report
    with open("benchmark_results.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["operation", "sample", "latency_ms"])

        for operation, values in [
            ("baseline_insert", baseline_times),
            ("lineage_insert", lineage_times),
            ("lineage_delete", deletion_times)
        ]:
            for sample, latency in enumerate(values, start=1):
                writer.writerow([operation, sample, latency])

    show_stats("Baseline insertion", baseline_times)
    show_stats("Lineage insertion", lineage_times)
    show_stats("Coordinated deletion", deletion_times)

    print("\nResults saved to benchmark_results.csv")
    print("Benchmark PASSED!")


if __name__ == "__main__":
    main()
