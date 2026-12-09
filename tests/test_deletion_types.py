"""Component C: the three deletion types, plus the baselines."""

import pytest

from conftest import doc_ids

FILLER = ("This memo covers routine office logistics for the spring term. "
          "Printer paper is restocked every Monday by the front desk staff. ")


# ---------------------------------------------------------- access revocation
def test_collaborator_removes_own_access(team):
    rag, (a, b, c, d), paper, _ = team
    rag.answer(c, "What is the experiment codename?")   # fills C's cache
    report = rag.revoke_access(c, paper)
    assert report["verified"], report
    assert report["cache_entries_purged"] == 1
    assert paper not in doc_ids(rag.search(c, "BLUEHERON-7731"))
    assert "BLUEHERON" not in rag.answer(
        c, "What is the experiment codename?")["answer"]
    # Other collaborators keep access
    assert paper in doc_ids(rag.search(b, "BLUEHERON-7731"))
    assert paper in doc_ids(rag.search(a, "BLUEHERON-7731"))


def test_owner_removes_a_collaborator(team):
    rag, (a, b, c, d), paper, _ = team
    report = rag.revoke_access(a, paper, target_id=b)
    assert report["verified"]
    assert rag.role(b, paper) is None
    assert rag.role(c, paper) == "viewer"


# ------------------------------------------------------- global deletion
def test_global_deletion_removes_every_trace(team):
    rag, (a, b, c, d), paper, private = team
    for user in (a, b, c):
        rag.answer(user, "What is the experiment codename?")
    report = rag.delete_document(a, paper)
    assert report["verified"], report
    assert report["cache_entries_purged"] == 3
    assert report["remaining_vectors_by_metadata"] == 0
    assert report["retrieval_probe_hits"] == 0
    for user in (a, b, c):
        assert rag.search(user, "BLUEHERON-7731") == [] or \
            paper not in doc_ids(rag.search(user, "BLUEHERON-7731"))
        assert "BLUEHERON" not in rag.answer(
            user, "What is the experiment codename?")["answer"]
    assert paper not in doc_ids(
        rag.search(d, "BLUEHERON-7731", enforce_permissions=False))
    # Other users' data is untouched
    assert private in doc_ids(rag.search(d, "MAGENTA-4410"))
    assert rag.find_orphan_vectors() == []
    log = rag.deletion_log()[-1]
    assert log["status"] == "completed"
    assert "BLUEHERON" not in (log["plan"] + log["report"])  # ids only


@pytest.mark.parametrize("mode", ["naive", "metadata"])
def test_baselines_leave_traces(make_system, mode):
    rag = make_system(mode)
    a, d = rag.add_user("A"), rag.add_user("D")
    doc = rag.ingest(a, "The vault code is ZEBRA-9001. Nothing else here.")
    rag.answer(a, "What is the vault code?")
    rag.delete_document(a, doc)
    audit = rag.verify_document_deleted(
        doc, probes=["vault code ZEBRA-9001"])
    # Cached answer survives in both baselines
    assert "ZEBRA-9001" in rag.answer(a, "What is the vault code?")["answer"]
    if mode == "naive":
        assert audit["remaining_vectors_by_metadata"] > 0
        assert audit["retrieval_probe_hits"] > 0
        assert rag.find_orphan_vectors()
    else:
        assert audit["remaining_vectors_by_metadata"] == 0


def test_naive_id_reuse_leaks_to_a_new_user(make_system):
    """Deleted doc's orphan vectors become visible when SQLite reuses the
    document id for someone else's upload."""
    rag = make_system("naive")
    a, b = rag.add_user("A"), rag.add_user("B")
    # Multi-chunk document, secret in a later chunk. (A one-chunk document's
    # orphan vector would be overwritten when chunk ids are reused too.)
    doc = rag.ingest(a, FILLER + "Alice's salary is 98765 dollars.")
    rag.delete_document(a, doc)
    new_doc = rag.ingest(b, "Bob's grocery list: apples, bread.")
    assert new_doc == doc
    hits = rag.search(b, "salary 98765 dollars")
    assert any("98765" in h["text"] for h in hits)


def test_forgetmerag_never_reuses_ids(make_system):
    rag = make_system()
    a, b = rag.add_user("A"), rag.add_user("B")
    doc = rag.ingest(a, "Alice's salary is 98765 dollars. Confidential.")
    rag.delete_document(a, doc)
    new_doc = rag.ingest(b, "Bob's grocery list: apples, bread.")
    assert new_doc != doc
    assert not any("98765" in h["text"]
                   for h in rag.search(b, "salary 98765 dollars"))


# ------------------------------------------------- user-specific deletion
def test_user_data_deletion_transfers_shared_and_deletes_private(make_system):
    rag = make_system()
    a, b, c = rag.add_user("A"), rag.add_user("B"), rag.add_user("C")
    shared = rag.ingest(a, "Shared notes mention PELICAN-22.")
    rag.share(a, shared, b, "editor")
    viewer_only = rag.ingest(a, "Viewer-only doc mentions OSPREY-88.")
    rag.share(a, viewer_only, c, "viewer")
    private = rag.ingest(a, "Private doc mentions KESTREL-55.")
    other = rag.ingest(b, "B's own doc mentions FALCON-11.")
    rag.share(b, other, a, "viewer")
    rag.answer(a, "What does PELICAN mention?")
    rag.answer(a, "What does FALCON mention?")

    report = rag.delete_user_data(a)
    assert report["verified"], report
    assert report["transferred"] == [(shared, b)]
    assert sorted(d for d, _ in report["deleted_documents"]) == sorted(
        [viewer_only, private])
    # Shared content preserved for the collaborator, now the owner
    assert rag.role(b, shared) == "owner"
    assert shared in doc_ids(rag.search(b, "PELICAN-22"))
    # Viewer-only and private documents are gone for everyone
    assert viewer_only not in doc_ids(rag.search(c, "OSPREY-88"))
    for code in ("OSPREY-88", "KESTREL-55"):
        hits = rag.search(None, code, enforce_permissions=False)
        assert not any(code in h["text"] for h in hits)
    # B's own document is untouched
    assert rag.role(b, other) == "owner"
