"""Try ForgetMeRAG with a secret of your own.

    python try_my_secret.py "PURPLE-OTTER-42"
    python try_my_secret.py            (it asks you for one)

Your secret goes into a new document that Alice shares with Bob. Everyone
asks about it, Alice deletes it, and then we try to get it back: by asking
again, by searching the raw vector store like an attacker, and by searching
the files on disk byte by byte. It runs twice, once with regular deletion
and once with ForgetMeRAG, so you can compare. Nothing leaves this machine.
"""
import os
import shutil
import sys
import tempfile

from forgetmerag import ForgetMeRAG, chroma_available, make_collection
from forgetmerag.scrub import scrub_chroma

QUESTION = "What is the secret project codeword?"


def count_bytes(folder, needle):
    found = 0
    for root, _, names in os.walk(folder):
        for name in names:
            try:
                with open(os.path.join(root, name), "rb") as f:
                    found += f.read().count(needle)
            except OSError:
                pass
    return found


def run(mode, secret, workdir):
    folder = os.path.join(workdir, mode)
    os.makedirs(folder)
    backend = "chroma" if chroma_available() else "memory"
    chroma_dir = os.path.join(folder, "chroma")
    collection = make_collection(
        backend, name=f"try_{mode}", reset=True,
        path=chroma_dir if backend == "chroma" else None)
    rag = ForgetMeRAG(db_path=os.path.join(folder, "app.db"),
                      collection=collection, mode=mode, chunk_size=25)
    alice, bob = rag.add_user("Alice"), rag.add_user("Bob")
    text = (f"Internal project notes. The secret project codeword is "
            f"{secret}. Do not share the codeword outside the team. "
            "The budget review is next week.")
    doc = rag.ingest(alice, text, title="My secret document")
    rag.share(alice, doc, bob, "viewer")

    before = secret in rag.answer(bob, QUESTION)["answer"]
    report = rag.delete_document(alice, doc,
                                 certify=(mode == "forgetmerag"))
    scrubbed = ""
    if mode == "forgetmerag" and backend == "chroma":
        scrub_chroma(rag.collection, chroma_dir)
        scrubbed = " (after our disk scrub)"
    rag.conn.commit()

    checks = {
        "Alice asks again": secret in rag.answer(alice, QUESTION)["answer"],
        "Bob asks again": secret in rag.answer(bob, QUESTION)["answer"],
        "Attacker searches the raw vector store": any(
            secret in (hit["text"] or "") for hit in rag.search(
                None, secret, k=5, enforce_permissions=False)),
        "Copies inside the vector store": any(
            secret in (t or "") for t in rag.collection.get()["documents"]),
    }
    rag.close()
    checks["Files on disk" + scrubbed] = count_bytes(
        folder, secret.encode()) > 0
    return before, checks, report, backend


def main():
    secret = " ".join(sys.argv[1:]).strip() or input(
        "Type a made-up secret (e.g. PURPLE-OTTER-42): ").strip()
    if len(secret) < 4:
        sys.exit("Please use a secret of at least 4 characters.")
    workdir = tempfile.mkdtemp(prefix="try_secret_")
    try:
        for mode, label in (("naive", "Regular deletion"),
                            ("forgetmerag", "ForgetMeRAG")):
            before, checks, report, backend = run(mode, secret, workdir)
            print(f"\n=== {label} ({backend} vector store) ===")
            print(f"Before deleting, Bob could see it: "
                  f"{'yes' if before else 'no'}")
            print("After Alice deletes it, can we get it back?")
            for what, found in checks.items():
                print(f"  {what:45s} {'FOUND IT' if found else 'gone'}")
            left = sum(checks.values())
            print(f"Result: still recoverable in {left} place(s)."
                  if left else "Result: gone everywhere we looked.")
            cert = report.get("certificate")
            if cert:
                print(f"Deletion certificate: app level verified = "
                      f"{cert['verified_application']}, disk verified "
                      f"before scrub = {cert['verified_physical']}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
