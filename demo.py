"""ForgetMeRAG live demo: a narrated walkthrough for the presentation.

    python demo.py                 # ChromaDB if installed, offline answers
    python demo.py --llm ollama    # answers from a real local LLM
    python demo.py --step          # pause after each scene (press Enter)

Story: Alice owns a research paper, shares it with Bob (editor) and Carol
(viewer). Dave is an outsider. We ask questions, edit, revoke access, then
Alice deletes the paper and ForgetMeRAG proves it is gone, from the content
itself, including Chroma's files on disk. Finally, the same story under the
two baselines shows what regular deletion leaves behind.
"""

import argparse
import os
import shutil
import sys
import tempfile

from forgetmerag import (ForgetMeRAG, audit, chroma_available,
                         make_collection, make_generator)

PAPER = (
    "Our research paper studies verifiable deletion in RAG systems. "
    "We evaluate lineage tracking on synthetic workloads. "
    "The experiment codename is BLUEHERON-7731. "
    "Results show lineage tracking adds little insertion overhead."
)
DAVE_DOC = "Dave's grocery list: apples, oat milk, and coffee beans."
QUESTION = "What is the experiment codename?"
REWORDED = "Which codename does the research paper's experiment use?"

ARGS = None


def scene(title):
    if ARGS.step:
        input("\n(press Enter for the next scene)")
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def show(who, rag, user, question=QUESTION, secret="BLUEHERON-7731"):
    try:
        answer = rag.answer(user, question)
    except Exception as error:              # e.g. erased user
        print(f"  {who:<6} -> error: {error}")
        return
    text = answer["answer"].replace("\n", " ")
    source = "cache" if answer["cached"] else "retrieval"
    flag = "  <-- contains the secret" if secret in text else ""
    print(f"  {who:<6} [{source:9}] {text[:70]}{flag}")


def build(mode, workdir, generator):
    os.makedirs(workdir, exist_ok=True)
    chroma_dir = os.path.join(workdir, f"chroma_{mode}")
    backend = "chroma" if chroma_available() else "memory"
    rag = ForgetMeRAG(
        db_path=os.path.join(workdir, f"{mode}.db"), mode=mode,
        chunk_size=25, generator=generator,
        collection=make_collection(backend, path=chroma_dir
                                   if backend == "chroma" else None,
                                   name=f"demo_{mode}", reset=True))
    if backend == "chroma":
        rag.chroma_dir = chroma_dir
        rag.disk_paths.append(chroma_dir)
    return rag, backend


def plant_hidden_copy(rag, paper, dave_doc):
    """Simulate a bug: a copy of the (current) secret chunk stored under Dave's
    document id, which the lineage never recorded."""
    text = rag.conn.execute(
        "SELECT content FROM chunks WHERE document_id = ? AND content "
        "LIKE '%REDKITE%'", (paper,)).fetchone()[0]
    rag.collection.upsert(
        ids=["copy_from_a_bug"], embeddings=rag.embedder([text]),
        documents=[text],
        metadatas=[{"document_id": dave_doc, "chunk_id": -1, "version": 1}])


def main_story(workdir, generator):
    rag, backend = build("forgetmerag", workdir, generator)
    print(f"Vector store: {backend}. Answers: "
          f"{getattr(generator, 'name', 'offline extractive generator')}.")

    scene("1. Alice uploads a paper and shares it")
    alice, bob, carol, dave = (rag.add_user(n) for n in
                               ("Alice", "Bob", "Carol", "Dave"))
    paper = rag.ingest(alice, PAPER, title="Research_Paper.pdf")
    rag.share(alice, paper, bob, "editor")
    rag.share(alice, paper, carol, "viewer")
    dave_doc = rag.ingest(dave, DAVE_DOC)
    chunks = rag.conn.execute("SELECT COUNT(*) FROM chunks WHERE "
                              "document_id = ?", (paper,)).fetchone()[0]
    print(f"  Paper -> {chunks} chunks -> {chunks} vectors, all recorded in "
          "the lineage table.")
    print("  Roles: Alice=owner, Bob=editor, Carol=viewer, Dave=no access")

    scene("2. Everyone asks about the paper (server-side permission filter)")
    for who, user in (("Alice", alice), ("Bob", bob), ("Carol", carol),
                      ("Dave", dave)):
        show(who, rag, user)
    print("  Dave gets nothing: his search never sees chunks he cannot read.")

    scene("3. Bob (editor) changes the codename")
    report = rag.update_document(bob, paper, PAPER.replace(
        "BLUEHERON-7731", "REDKITE-1200"))
    print(f"  New version {report['version']}; old chunks and vectors removed,"
          f" {report['cache_entries_purged']} stale cached answers purged.")
    for who, user in (("Alice", alice), ("Carol", carol)):
        show(who, rag, user, secret="REDKITE-1200")
    print("  Nobody gets the old codename any more, not even from the cache.")

    scene("4. Carol leaves the shared paper (deletion type 1)")
    report = rag.revoke_access(carol, paper)
    print(f"  Verified: {report['verified']}  (her cached answers purged: "
          f"{report['cache_entries_purged']}, paper preserved for others: "
          f"{bool(report['document_preserved'])})")
    show("Carol", rag, carol, secret="REDKITE-1200")
    show("Bob", rag, bob, secret="REDKITE-1200")

    scene("5. A bug left a hidden copy of the secret under Dave's document")
    plant_hidden_copy(rag, paper, dave_doc)
    print("  A vector containing the codename now carries Dave's "
          "document_id. Lineage does not know about it.")

    scene("6. Alice deletes the paper globally, with a deletion certificate")
    fingerprint = audit.capture(rag, paper)
    report = rag.delete_document(alice, paper, certify=True)
    before = report.get("certificate_before_repair", report["certificate"])
    after = report["certificate"]
    print(f"  Metadata check (nothing labelled with the paper's id): "
          f"{'clean' if report['remaining_vectors_by_metadata'] == 0 else 'NOT clean'}")
    print("  Content certificate, first pass (searches every table, every "
          "vector, the embedding space, retrieval and disk for the paper's "
          "unique content):")
    print(f"    vectors with the text: {before['residue_vectors_by_text']}, "
          f"retrieval-attack hits: {before['residue_retrieval_hits']}  "
          f"-> found the hidden copy")
    if report.get("repaired"):
        print(f"  Repaired: removed {report['repaired']['vectors_removed']} "
              "vector(s), certified again.")
    print(f"  Application level: "
          f"{'DELETED' if after['verified_application'] else 'NOT deleted'}")
    print(f"  On disk right now: "
          f"{'clean' if after['verified_physical'] else 'leftovers in ' + ', '.join(after['residue_disk'])}")

    if backend == "chroma":
        scene("7. Physical scrub of Chroma's own files (batch job)")
        scrub = rag.physical_scrub()
        if "skipped" in scrub:
            print(f"  Skipped: {scrub['skipped']}")
        else:
            cert = audit.certify(rag, fingerprint, rag.disk_paths)
            print(f"  Removed {scrub['log_rows_removed']} operation-log rows, "
                  f"rewrote the file in {scrub['scrub_ms']:.0f} ms, Chroma "
                  f"healthy: {scrub['chroma_healthy_after']}")
            print(f"  On disk now: "
                  f"{'clean' if cert['verified_physical'] else 'leftovers in ' + ', '.join(cert['residue_disk'])}")

    scene("8. Everyone asks again")
    for who, user in (("Alice", alice), ("Bob", bob), ("Dave", dave)):
        show(who, rag, user, secret="REDKITE-1200")
        show(who, rag, user, REWORDED, secret="REDKITE-1200")
    show("Dave", rag, dave, "What is on Dave's grocery list?",
         secret="(nothing to flag)")
    print("  The paper is gone for everyone; Dave's own document still works.")
    rag.close()


def baseline_contrast(workdir, generator):
    scene("9. Same story with regular deletion (the baselines)")
    print(f"  {'strategy':<12} {'metadata check':<16} {'content proof':<15}"
          f" {'cached answer leaks':<20} vectors left")
    for mode in ("naive", "metadata", "forgetmerag"):
        rag, _ = build(mode, os.path.join(workdir, "contrast"), generator)
        alice = rag.add_user("Alice")
        paper = rag.ingest(alice, PAPER)
        rag.ingest(alice, DAVE_DOC)
        rag.answer(alice, QUESTION)
        fingerprint = audit.capture(rag, paper)
        rag.delete_document(alice, paper)
        labelled = rag.verify_document_deleted(paper)
        cert = audit.certify(rag, fingerprint)
        leak = "BLUEHERON-7731" in rag.answer(alice, QUESTION)["answer"]
        metadata_clean = (labelled["remaining_vectors_by_metadata"] == 0
                          and labelled["remaining_chunks"] == 0)
        print(f"  {mode:<12} {'deleted' if metadata_clean else 'NOT deleted':<16}"
              f" {'deleted' if cert['verified_application'] else 'NOT deleted':<15}"
              f" {'YES' if leak else 'no':<20} "
              f"{labelled['remaining_vectors_by_metadata']}")
        rag.close()
    print("  The metadata baseline passes a metadata check but still serves "
          "the deleted secret from its answer cache.")


def main():
    global ARGS
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--llm", choices=["ollama", "anthropic", "openai"],
                        help="use a real LLM for answers")
    parser.add_argument("--step", action="store_true",
                        help="pause after each scene")
    ARGS = parser.parse_args()
    generator = make_generator(ARGS.llm) if ARGS.llm else None
    if generator is not None and ARGS.llm == "ollama":
        print("Loading the LLM (the first request can take a minute) ...")
        generator("warm-up", ["warm-up"])
    workdir = tempfile.mkdtemp(prefix="forgetmerag_demo_")
    try:
        main_story(workdir, generator)
        baseline_contrast(workdir, generator)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    print("\nDemo finished.")


if __name__ == "__main__":
    sys.exit(main())
