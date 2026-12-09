"""Component D (versioning) and cross-store failure recovery."""

import pytest

from forgetmerag import SimulatedCrash
from conftest import doc_ids


def test_update_replaces_old_chunks_everywhere(team):
    rag, (a, b, c, d), paper, _ = team
    rag.answer(c, "What is the experiment codename?")
    report = rag.update_document(
        b, paper, "Revised paper. The new codename is REDKITE-1200.")
    assert report["verified"], report
    assert report["version"] == 2
    assert report["cache_entries_purged"] == 1
    hits = rag.search(c, "experiment codename BLUEHERON-7731", k=5)
    assert not any("BLUEHERON" in h["text"] for h in hits)
    assert any("REDKITE" in h["text"]
               for h in rag.search(c, "codename REDKITE-1200"))
    assert "BLUEHERON" not in rag.answer(
        c, "What is the experiment codename?")["answer"]


def test_naive_update_keeps_serving_stale_text(make_system):
    rag = make_system("naive")
    a = rag.add_user("A")
    # Old version has more chunks than the new one, so its extra vectors are
    # not overwritten by reused chunk ids.
    doc = rag.ingest(a, (
        "This memo covers routine office logistics for the spring term. "
        "Printer paper is restocked every Monday by the front desk staff. "
        "Meeting room is ROOM-101."))
    rag.update_document(a, doc, "Meeting moved to ROOM-202.")
    hits = rag.search(a, "meeting room ROOM-101", k=5)
    assert any("ROOM-101" in h["text"] for h in hits)


@pytest.mark.parametrize(
    "stage", ["after_mark", "after_vectors", "before_sql_commit"])
def test_crash_during_global_deletion_is_recovered(team, stage):
    rag, (a, b, c, d), paper, private = team
    rag.fault = stage
    with pytest.raises(SimulatedCrash):
        rag.delete_document(a, paper)

    # Even mid-crash, nobody can retrieve the document: access was blocked
    # before any physical deletion started.
    for user in (a, b, c):
        assert paper not in doc_ids(rag.search(user, "BLUEHERON-7731"))
    assert rag.deletion_log()[-1]["status"] == "pending"

    reports = rag.recover()
    assert len(reports) == 1 and reports[0]["verified"], reports
    assert rag.deletion_log()[-1]["status"] == "completed"
    assert rag.find_orphan_vectors() == []
    assert private in doc_ids(rag.search(d, "MAGENTA-4410"))
    assert rag.recover() == []  # idempotent


def test_crash_during_update_is_recovered(team):
    rag, (a, b, c, d), paper, _ = team
    rag.fault = "update_after_switch"
    with pytest.raises(SimulatedCrash):
        rag.update_document(a, paper, "New text with GREBE-3030.")
    # Stale vectors still exist, but verification drops them from results
    hits = rag.search(c, "BLUEHERON-7731 codename", k=5)
    assert not any("BLUEHERON" in h["text"] for h in hits)
    assert rag.stats["hits_dropped_by_verification"] > 0
    reports = rag.recover()
    assert reports[0]["verified"]
    assert reports[0]["remaining_old_vectors"] == 0
