"""Shared ownership: what happens when one owner, or all owners, of a
document ask for it to be deleted."""

import pytest

from conftest import doc_ids
from forgetmerag import AccessDenied

Q = "What is the experiment codename?"
SECRET = "BLUEHERON-7731"


def co_owned(make_system, **options):
    """Paper uploaded by A and co-owned by B; C can view; D has no access."""
    rag = make_system(**options)
    a, b, c, d = (rag.add_user(n) for n in "ABCD")
    paper = rag.ingest(a, (
        "Our joint paper studies verifiable deletion. "
        f"The secret experiment codename is {SECRET}. "
        "Results show lineage tracking costs under one percent."),
        title="joint_paper.pdf")
    rag.share(a, paper, b, "owner")
    rag.share(a, paper, c, "viewer")
    for user in (a, b, c):
        rag.answer(user, Q)                     # everyone has a cached answer
    return rag, (a, b, c, d), paper


def sees(rag, user):
    return SECRET in rag.answer(user, Q)["answer"]


# ------------------------------------------------------- who may do what
def test_only_an_owner_can_add_a_co_owner(make_system):
    rag, (a, b, c, d), paper = co_owned(make_system)
    assert rag.owners(paper) == [a, b]
    with pytest.raises(AccessDenied):
        rag.share(c, paper, d, "owner")          # a viewer cannot
    rag.share(b, paper, d, "owner")              # a co-owner can
    assert set(rag.owners(paper)) == {a, b, d}


def test_an_owner_cannot_remove_another_owner(make_system):
    rag, (a, b, c, d), paper = co_owned(make_system)
    with pytest.raises(AccessDenied):
        rag.revoke_access(a, paper, target_id=b)
    assert rag.owners(paper) == [a, b]


def test_unknown_policy_is_rejected(make_system):
    with pytest.raises(ValueError):
        make_system(co_owner_policy="first_come")


# ---------------------------------------------- policy: last owner out
def test_last_owner_out_first_request_erases_only_that_owner(make_system):
    rag, (a, b, c, d), paper = co_owned(make_system)
    report = rag.delete_document(a, paper)
    assert report["kind"] == "release_ownership"
    assert report["verified"], report
    assert report["deleted_for_everyone"] is False
    # A's claim is gone: access, cached answer and retrieval.
    assert rag.role(a, paper) is None
    assert report["cache_entries_purged"] == 1
    assert not sees(rag, a)
    assert paper not in doc_ids(rag.search(a, SECRET))
    # B (co-owner) and C (viewer) keep the document.
    assert sees(rag, b) and sees(rag, c)
    assert rag.owners(paper) == [b]
    assert rag._one("SELECT owner_id FROM documents WHERE document_id = ?",
                    (paper,))[0] == b


def test_last_owner_out_last_request_deletes_for_everyone(make_system):
    rag, (a, b, c, d), paper = co_owned(make_system)
    rag.delete_document(a, paper)
    report = rag.delete_document(b, paper, certify=True)
    assert report["kind"] == "global"
    assert report["verified"], report
    assert report["deleted_for_everyone"] is True
    assert report["certificate"]["verified_application"]
    for user in (a, b, c):
        assert not sees(rag, user)


# --------------------------------------------------- policy: unanimous
def test_unanimous_waits_for_every_owner(make_system):
    rag, (a, b, c, d), paper = co_owned(make_system,
                                        co_owner_policy="unanimous")
    report = rag.delete_document(a, paper)
    assert report["kind"] == "deletion_requested"
    assert report["waiting_for_owners"] == [b]
    assert sees(rag, a) and sees(rag, b) and sees(rag, c)   # nothing changed
    report = rag.delete_document(b, paper)
    assert report["kind"] == "global" and report["verified"], report
    for user in (a, b, c):
        assert not sees(rag, user)


def test_unanimous_completes_when_the_holdout_erases_their_account(
        make_system):
    rag, (a, b, c, d), paper = co_owned(make_system,
                                        co_owner_policy="unanimous")
    rag.delete_document(a, paper)                # A asks, B has not
    report = rag.delete_user_data(b)             # B leaves the system
    assert report["verified"], report
    assert paper in report["released_co_owned"]
    assert not sees(rag, a) and not sees(rag, c)
    assert rag._count("SELECT COUNT(*) FROM documents WHERE document_id = ?",
                      (paper,)) == 0


# --------------------------------------------------- policy: any owner
def test_any_owner_deletes_for_everyone_at_once(make_system):
    rag, (a, b, c, d), paper = co_owned(make_system,
                                        co_owner_policy="any_owner")
    report = rag.delete_document(a, paper)
    assert report["kind"] == "global" and report["verified"], report
    assert not sees(rag, b)                      # B lost it without asking


# ------------------------------------------------ account erasure + baseline
def test_erasing_one_co_owner_keeps_the_document_for_the_other(make_system):
    rag, (a, b, c, d), paper = co_owned(make_system)
    report = rag.delete_user_data(a)
    assert report["verified"], report
    assert report["released_co_owned"] == [paper]
    assert sees(rag, b) and sees(rag, c)
    assert rag.owners(paper) == [b]


def test_baseline_has_no_co_ownership_and_leaks_through_the_cache(
        make_system):
    rag, (a, b, c, d), paper = co_owned(make_system, mode="metadata")
    rag.delete_document(a, paper)                # any owner deletes...
    assert rag._count("SELECT COUNT(*) FROM documents WHERE document_id = ?",
                      (paper,)) == 0
    assert sees(rag, b)                          # ...but the cache remembers
