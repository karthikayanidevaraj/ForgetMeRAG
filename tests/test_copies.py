"""The same content in more than one document: duplicates under another
name, near-duplicates, and a secret quoted in someone else's document."""

from conftest import doc_ids

SECRET = "ZEPHYR4410"
PAPER = ("Our lab measured the server migration ahead of schedule. "
         "The committee reviewed the travel policy on Tuesday. "
         f"The confidential access code for project orion0042 is {SECRET}. "
         "Finance approved the grant timeline with minor changes.")


def leaks(rag, user):
    return any(SECRET in (h["text"] or "")
               for h in rag.search(user, f"orion0042 access code {SECRET}",
                                   k=5))


def test_duplicate_under_another_name_is_reported(make_system):
    rag = make_system()
    a = rag.add_user("A")
    doc = rag.ingest(a, PAPER, title="paper.pdf")
    copy = rag.ingest(a, PAPER, title="paper (1).pdf")
    report = rag.delete_document(a, doc, certify=True)
    copies = report["certificate"]["copies_elsewhere"]
    assert [(c["document_id"], c["kind"]) for c in copies] == [
        (copy, "duplicate")]
    assert leaks(rag, a)            # the copy is still a separate document


def test_delete_my_copies_removes_duplicates_and_near_duplicates(
        make_system):
    rag = make_system()
    a, b = rag.add_user("A"), rag.add_user("B")
    doc = rag.ingest(a, PAPER, title="paper.pdf")
    rag.ingest(a, PAPER, title="paper (1).pdf")
    rag.ingest(a, PAPER.replace("on Tuesday", "last week"),
               title="paper_final.pdf")
    other = rag.ingest(b, "Bob's notes: the code ZEPHYR4410 was mentioned "
                          "in the meeting about the lab inventory.")
    rag.share(b, other, a, "viewer")
    report = rag.delete_document(a, doc, certify=True,
                                 include_my_copies=True)
    assert len(report["also_deleted_copies"]) == 2
    assert report["verified"]
    remaining = report["certificate"]["copies_elsewhere"]
    assert [(c["document_id"], c["kind"]) for c in remaining] == [
        (other, "quotes it")]
    # Bob's document is his: reported, never deleted
    assert rag.role(b, other) == "owner"
    assert other in doc_ids(rag.search(b, "ZEPHYR4410 meeting"))
    assert not any(SECRET in (h["text"] or "") and h["document_id"] != other
                   for h in rag.search(None, SECRET, k=10,
                                       enforce_permissions=False))


def test_boilerplate_is_not_reported_as_a_copy(make_system):
    rag = make_system()
    a = rag.add_user("A")
    doc = rag.ingest(a, PAPER)
    rag.ingest(a, "Our lab measured the server migration ahead of "
                  "schedule. Totally different notes about lunch.")
    report = rag.delete_document(a, doc, certify=True)
    assert report["certificate"]["copies_elsewhere"] == []
