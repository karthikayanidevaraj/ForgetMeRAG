"""The live demo app's story works end to end (no browser, no HTTP)."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "app"))

import server  # noqa: E402

QUESTION = "What is the experiment codename?"


def test_demo_story_forgetmerag_and_naive():
    demo = server.Demo()
    server.DEMO = demo
    try:
        assert "BLUEHERON" in demo.ask("Carol", QUESTION)["answer"]
        assert "BLUEHERON" not in demo.ask("Dave", QUESTION)["answer"]
        demo.plant(1)
        demo.delete("Alice", 1)
        state = demo.state()
        assert state["deleted"][0]["application_clean"]
        assert state["certificate"]["before"]["residue_vectors_by_text"] >= 1
        assert "BLUEHERON" not in demo.ask("Alice", QUESTION)["answer"]

        demo.reset("naive")
        demo.ask("Alice", QUESTION)
        demo.delete("Alice", 1)
        assert not demo.state()["deleted"][0]["application_clean"]
        assert demo.ask("Alice", QUESTION)["cached"]
        assert server.friendly(
            "User 2 has role 'editor' on document 2; needs one of "
            "('owner',)") == ("Bob is an editor of “Grocery list”. Only "
                              "the owner can do that.")
    finally:
        demo.rag.close()


def test_demo_with_a_codename_typed_live():
    import shutil
    import pytest
    from app import server
    demo = server.Demo(None)
    try:
        with pytest.raises(ValueError):
            server.check_secret("experiment")   # already in the paper
        secret = server.check_secret("Prof Smith loves tacos 99")
        demo.reset("forgetmerag", secret)
        assert secret in demo.ask("Alice", server.QUESTION)["answer"]
        demo.reset("naive")                      # the codename is kept
        assert demo.secret == secret
        paper = demo.paper_id()
        demo.ask("Alice", server.QUESTION)
        demo.delete("Alice", paper)
        assert secret in demo.ask("Alice", server.QUESTION)["answer"]
    finally:
        demo.rag.close()
        shutil.rmtree(demo.workdir, ignore_errors=True)


def test_rehearsal_says_ready():
    from app import server
    assert server.rehearse() == 0


def test_single_demo_reports_and_deletes_a_renamed_copy():
    import shutil
    from app import server
    demo = server.Demo(None)
    try:
        paper = demo.paper_id()
        dup = demo.duplicate("Alice")
        demo.delete("Alice", paper)
        copies = demo.certificate["copies"]
        assert [c["title"] for c in copies] == ["Research paper (1)"]
        assert copies[0]["kind"] == "duplicate"
        assert demo.delete_copies("Alice", [dup]) == ["Research paper (1)"]
        assert "BLUEHERON" not in demo.ask("Alice", server.QUESTION)["answer"]

        demo.reset("naive")                 # regular deletion: silent
        paper = demo.paper_id()
        demo.duplicate("Alice")
        demo.delete("Alice", paper)
        assert demo.certificate["copies"] == []
        assert "Research paper (1)" in demo.titles.values()
    finally:
        demo.rag.close()
        shutil.rmtree(demo.workdir, ignore_errors=True)
