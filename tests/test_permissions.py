"""Component A + B: roles and privacy-aware retrieval."""

import pytest

from forgetmerag import AccessDenied
from conftest import doc_ids


def test_roles_can_read_and_ask(team):
    rag, (a, b, c, d), paper, _ = team
    for user in (a, b, c):
        hits = rag.search(user, "experiment codename BLUEHERON-7731")
        assert paper in doc_ids(hits)
        assert "BLUEHERON-7731" in rag.answer(user, "What is the codename "
                                                    "BLUEHERON?")["answer"]


def test_unauthorized_user_cannot_retrieve(team):
    rag, (a, b, c, d), paper, private = team
    assert paper not in doc_ids(rag.search(d, "BLUEHERON-7731 codename"))
    for user in (a, b, c):
        assert private not in doc_ids(rag.search(user, "MAGENTA-4410 locker"))


def test_unfiltered_search_is_the_leak_we_are_fixing(team):
    rag, (a, b, c, d), paper, _ = team
    hits = rag.search(d, "BLUEHERON-7731 codename",
                      enforce_permissions=False)
    assert paper in doc_ids(hits)


def test_permission_matrix(team):
    rag, (a, b, c, d), paper, _ = team
    rag.update_document(b, paper, "Edited by B. Codename BLUEHERON-7731.")
    with pytest.raises(AccessDenied):
        rag.update_document(c, paper, "viewer edit")
    with pytest.raises(AccessDenied):
        rag.share(b, paper, d, "viewer")          # editor cannot share
    with pytest.raises(AccessDenied):
        rag.delete_document(b, paper)             # editor cannot delete
    with pytest.raises(AccessDenied):
        rag.delete_document(c, paper)
    with pytest.raises(ValueError):
        rag.share(a, paper, d, "owner")           # use transfer instead
    with pytest.raises(ValueError):
        rag.revoke_access(a, paper)               # owner cannot just leave


def test_unknown_user_is_rejected(team):
    rag, *_ = team
    with pytest.raises(AccessDenied):
        rag.search(999, "anything")


def test_ownership_transfer_then_owner_can_leave(team):
    rag, (a, b, c, d), paper, _ = team
    rag.transfer_ownership(a, paper, b)
    assert rag.role(b, paper) == "owner"
    assert rag.role(a, paper) == "editor"
    report = rag.revoke_access(a, paper)
    assert report["verified"]
    assert rag.role(a, paper) is None
