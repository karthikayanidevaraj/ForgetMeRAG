"""Proof that deleted content is gone from the chunks themselves, not just
from the metadata, and that it cannot be retrieved back."""

import os

import pytest

from forgetmerag import ForgetMeRAG, audit, make_collection
from conftest import doc_ids

SECRET = "QUASAR7731"
FILLER = ("The committee reviewed the quarterly budget last week. "
          "Operations scheduled the server migration for next term. ")
SECRET_DOC = FILLER + (f"The confidential access code for project orion0001 "
                       f"is {SECRET}. Only the owner should know it.")
OTHER_DOC = "Finance drafted the travel policy with minor changes."


def plant_metadata_lies(rag, deleted_doc, other_doc):
    """Simulate bugs/copies the lineage never saw: the secret chunk is copied
    under ANOTHER document's id, once with text, once as an embedding only,
    and once as a stray SQL chunk row."""
    text = rag.conn.execute(
        "SELECT content FROM chunks WHERE document_id = ? AND content LIKE ?",
        (deleted_doc, f"%{SECRET}%")).fetchone()[0]
    emb = rag.embedder([text])
    meta = {"document_id": other_doc, "chunk_id": -1, "version": 1}
    rag.collection.upsert(ids=["stray_mislabelled"], embeddings=emb,
                          documents=[text], metadatas=[meta])
    rag.collection.add(ids=["stray_embedding_only"], embeddings=emb,
                       metadatas=[dict(meta, chunk_id=-2)])
    rag.conn.execute(
        "INSERT INTO chunks (document_id, version, chunk_index, content) "
        "VALUES (?, 1, 99, ?)", (other_doc, text))
    rag.conn.commit()


def raw_leak(rag):
    hits = rag.search(None, f"confidential access code orion0001 {SECRET}",
                      k=10, enforce_permissions=False)
    return [h for h in hits if h["text"] is None or SECRET in h["text"]]


def test_clean_deletion_has_clean_certificate(make_system):
    rag = make_system()
    a = rag.add_user("A")
    doc = rag.ingest(a, SECRET_DOC)
    rag.ingest(a, OTHER_DOC)
    rag.answer(a, "What is the access code for orion0001?")
    report = rag.delete_document(a, doc, certify=True)
    cert = report["certificate"]
    assert report["verified"] and cert["verified"], cert
    assert cert["verified_application"] and cert["verified_physical"]
    assert cert["unique_shingles"] > 0
    assert cert["residue_sql_rows"] == 0
    assert cert["residue_vectors_by_text"] == 0
    assert cert["residue_vectors_by_embedding"] == 0
    assert cert["residue_retrieval_hits"] == 0
    assert "repaired" not in report
    assert raw_leak(rag) == []


def test_metadata_check_is_fooled_but_content_certificate_is_not(
        make_system):
    rag = make_system()
    a = rag.add_user("A")
    doc = rag.ingest(a, SECRET_DOC)
    other = rag.ingest(a, OTHER_DOC)
    plant_metadata_lies(rag, doc, other)

    fingerprint = audit.capture(rag, doc)
    report = rag.delete_document(a, doc)          # metadata-based only
    # Every metadata-based check says "deleted" ...
    assert report["verified"]
    assert report["remaining_vectors_by_metadata"] == 0
    assert report["remaining_chunks"] == 0
    # ... but the secret is still there and still retrievable.
    assert len(raw_leak(rag)) >= 2
    cert = rag.certify_deletion(fingerprint)
    assert not cert["verified"] and not cert["verified_application"]
    assert cert["residue_vectors_by_text"] >= 1          # mislabelled copy
    assert cert["residue_vectors_by_embedding"] >= 2     # incl. no-text one
    assert cert["residue_sql"].get("chunks") == 1        # stray SQL row
    assert cert["residue_retrieval_hits"] > 0


def test_certified_deletion_finds_and_removes_hidden_copies(make_system):
    rag = make_system()
    a = rag.add_user("A")
    doc = rag.ingest(a, SECRET_DOC)
    other = rag.ingest(a, OTHER_DOC)
    plant_metadata_lies(rag, doc, other)

    report = rag.delete_document(a, doc, certify=True)
    assert not report["certificate_before_repair"]["verified"]
    assert report["repaired"]["vectors_removed"] == 2
    assert report["repaired"]["sql_rows_removed"] == 1
    assert report["certificate"]["verified"], report["certificate"]
    assert report["verified"]
    assert raw_leak(rag) == []
    # The innocent document whose id was abused is untouched
    assert other in doc_ids(rag.search(a, "travel policy"))
    log = rag.deletion_log()[-1]
    assert log["status"] == "completed" and SECRET not in log["report"]


def test_shared_content_is_kept_unique_content_is_removed(make_system):
    rag = make_system()
    a, b = rag.add_user("A"), rag.add_user("B")
    shared_sentence = ("The lab audited the data retention rules "
                       "ahead of schedule.")
    doc = rag.ingest(a, shared_sentence + f" Private note {SECRET} here.")
    keep = rag.ingest(b, shared_sentence + " B's own follow-up notes.")
    report = rag.delete_document(a, doc, certify=True)
    cert = report["certificate"]
    assert cert["verified"], cert
    assert cert["shared_shingles_kept_in_live_docs"] > 0
    hits = rag.search(b, "audited the data retention rules")
    assert keep in doc_ids(hits)
    assert not any(SECRET in (h["text"] or "") for h in
                   rag.search(None, SECRET, k=10, enforce_permissions=False))


@pytest.mark.parametrize("mode", ["naive", "forgetmerag"])
def test_deleted_bytes_on_disk(tmp_path, backend, mode):
    """Application-level deletion can leave the text in the SQLite file's
    free pages. ForgetMeRAG enables secure_delete and checks the raw bytes."""
    db = str(tmp_path / f"{mode}.db")
    rag = ForgetMeRAG(db_path=db, mode=mode, chunk_size=20,
                      collection=make_collection(
                          backend, name=f"disk_{mode}", reset=True))
    a = rag.add_user("A")
    for i in range(20):
        rag.ingest(a, f"Unrelated filler document number {i} about lunch.")
    doc = rag.ingest(a, SECRET_DOC)
    fingerprint = audit.capture(rag, doc)
    rag.delete_document(a, doc)
    rag.conn.commit()
    with open(db, "rb") as f:
        on_disk = SECRET.encode() in f.read()
    cert = audit.certify(rag, fingerprint, disk_paths=[db])
    if mode == "naive":
        assert on_disk and cert["residue_disk_tokens"] > 0
        assert not cert["verified_physical"]
    else:
        assert not on_disk and cert["residue_disk_tokens"] == 0
    rag.close()
    os.remove(db)


@pytest.mark.skipif(not __import__("forgetmerag").chroma_available(),
                    reason="needs chromadb")
def test_physical_scrub_removes_chroma_leftovers(tmp_path):
    chroma_dir = str(tmp_path / "chroma")
    rag = ForgetMeRAG(db_path=str(tmp_path / "f.db"), chunk_size=20,
                      collection=make_collection("chroma", path=chroma_dir,
                                                 name="scrub", reset=True))
    rag.chroma_dir = chroma_dir
    a = rag.add_user("A")
    keep = rag.ingest(a, OTHER_DOC)
    doc = rag.ingest(a, SECRET_DOC)
    rag.delete_document(a, doc)
    sqlite_file = os.path.join(chroma_dir, "chroma.sqlite3")
    with open(sqlite_file, "rb") as f:
        before = f.read().count(SECRET.encode())
    result = rag.physical_scrub()
    assert "skipped" not in result, result
    assert result["chroma_healthy_after"]
    with open(sqlite_file, "rb") as f:
        after = f.read().count(SECRET.encode())
    assert before > 0 and after == 0, (before, after, result)
    assert keep in doc_ids(rag.search(a, "travel policy"))
    rag.close()
