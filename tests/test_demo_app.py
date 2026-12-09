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
