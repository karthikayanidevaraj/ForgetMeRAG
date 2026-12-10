"""ForgetMeRAG live demo: a local web app for the presentation.

    python app/server.py                  # open http://localhost:8000
    python app/server.py --llm ollama     # answers from a real local LLM
    python app/server.py --port 8080

Standard library only (plus the project's own dependencies). Runs entirely on
this machine. Everything lives in a temporary folder that is reset with the
"Reset" button and removed when the server stops.
"""

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from forgetmerag import (AccessDenied, ForgetMeRAG, audit,  # noqa: E402
                         chroma_available, make_collection, make_generator)

HERE = os.path.dirname(os.path.abspath(__file__))
PEOPLE = ["Alice", "Bob", "Carol", "Dave"]
PAPER = (
    "Our research paper studies verifiable deletion in RAG systems. "
    "We evaluate lineage tracking on synthetic workloads. "
    "The experiment codename is BLUEHERON-7731. "
    "Results show lineage tracking adds little insertion overhead."
)
GROCERIES = "Dave's grocery list: apples, oat milk and coffee beans."


class Demo:
    def __init__(self, llm=None):
        self.workdir = tempfile.mkdtemp(prefix="forgetmerag_live_")
        self.generator = make_generator(llm) if llm else None
        self.llm_name = getattr(self.generator, "name", None)
        self.backend = "chroma" if chroma_available() else "memory"
        self.round = 0
        self.rag = None
        self.reset("forgetmerag")

    # ------------------------------------------------------------- setup
    def reset(self, mode, secret=None):
        # A new secret replaces the old one; otherwise keep the current one.
        self.secret = secret or getattr(self, "secret", "BLUEHERON-7731")
        if self.rag is not None:
            self.rag.close()
        self.round += 1
        folder = os.path.join(self.workdir, f"round{self.round}")
        os.makedirs(folder, exist_ok=True)
        chroma_dir = os.path.join(folder, "chroma")
        collection = make_collection(
            self.backend, name=f"live_{self.round}", reset=True,
            path=chroma_dir if self.backend == "chroma" else None)
        self.rag = ForgetMeRAG(db_path=os.path.join(folder, "app.db"),
                               collection=collection, mode=mode,
                               chunk_size=25, generator=self.generator)
        if self.backend == "chroma":
            self.rag.chroma_dir = chroma_dir
            self.rag.disk_paths.append(chroma_dir)
        self.mode = mode
        self.titles = {}
        self.deleted = []          # (doc_id, title, fingerprint)
        self.log = []
        self.certificate = None
        self.users = {name: self.rag.add_user(name) for name in PEOPLE}
        paper = self.upload("Alice", "Research paper",
                            PAPER.replace("BLUEHERON-7731", self.secret),
                            quiet=True)
        self.rag.share(self.users["Alice"], paper, self.users["Bob"],
                       "editor")
        self.rag.share(self.users["Alice"], paper, self.users["Carol"],
                       "viewer")
        self.upload("Dave", "Grocery list", GROCERIES, quiet=True)
        self.note(f"Started in {LABEL[mode]} mode. Alice shared her research "
                  "paper with Bob (editor) and Carol (viewer).")

    def note(self, text):
        self.log.insert(0, text)
        del self.log[30:]

    def uid(self, name):
        return self.users[name]

    def name_of(self, user_id):
        return next((n for n, u in self.users.items() if u == user_id), "?")

    # ----------------------------------------------------------- actions
    def upload(self, who, title, text, quiet=False):
        doc = self.rag.ingest(self.uid(who), text, title=title)
        self.titles[doc] = title
        if not quiet:
            self.note(f"{who} uploaded “{title}”.")
        return doc

    def ask(self, who, question):
        result = self.rag.answer(self.uid(who), question)
        sources = sorted({self.titles.get(s["document_id"], "?")
                          for s in result["sources"]})
        self.note(f"{who} asked “{question}” and got an answer from "
                  f"{'the answer cache' if result['cached'] else 'retrieval'}.")
        return {"who": who, "question": question,
                "answer": result["answer"], "cached": result["cached"],
                "sources": sources,
                "secrets": [self.secret] if self.secret in result["answer"]
                else []}

    def share(self, actor, doc, target, role):
        self.rag.share(self.uid(actor), doc, self.uid(target), role)
        self.note(f"{actor} shared “{self.titles[doc]}” with {target} as "
                  f"{role}.")

    def edit(self, actor, doc, text):
        report = self.rag.update_document(self.uid(actor), doc, text)
        self.note(f"{actor} edited “{self.titles[doc]}” (now version "
                  f"{report['version']}).")

    def revoke(self, actor, doc, target):
        report = self.rag.revoke_access(self.uid(actor), doc,
                                        self.uid(target))
        who = "left" if actor == target else f"was removed by {actor}"
        self.note(f"{target} {who} “{self.titles[doc]}”." + (
            f" Verified: {report['verified']}." if report.get("verified")
            is not None else " (No verification in this mode.)"))

    def duplicate(self, actor="Alice"):
        """The same paper uploaded again under a slightly different name,
        the way a browser saves a second download as "name (1)"."""
        paper = self.paper_id()
        if paper is None:
            raise ValueError("The research paper is already deleted.")
        text = self.rag.conn.execute(
            "SELECT content FROM documents WHERE document_id = ?",
            (paper,)).fetchone()[0]
        if "Research paper (1)" in self.titles.values():
            raise ValueError("Alice already uploaded “Research paper (1)”.")
        return self.upload(actor, "Research paper (1)", text)

    def copies_of(self, doc):
        """Other live documents holding this one's content, as ForgetMeRAG
        reports them. Regular deletion has no way to know about them."""
        if self.mode != "forgetmerag":
            return []
        return [{"id": c["document_id"],
                 "title": self.titles.get(c["document_id"],
                                          f"#{c['document_id']}"),
                 "owner": self.name_of(c["owner_id"]), "kind": c["kind"]}
                for c in self.rag.find_copies(doc)]

    def delete_copies(self, actor, ids):
        """'Delete my copies too': only the actor's own duplicates."""
        removed = []
        for doc in ids:
            owner = self.rag.conn.execute(
                "SELECT owner_id FROM documents WHERE document_id = ?",
                (doc,)).fetchone()
            if owner and owner[0] == self.uid(actor):
                fingerprint = audit.capture(self.rag, doc)
                self.rag.delete_document(self.uid(actor), doc, certify=True)
                removed.append(self.titles.get(doc, f"#{doc}"))
                self.deleted.append((doc, removed[-1], fingerprint))
        self.rag.conn.commit()
        if self.certificate:
            self.certificate["copies"] = [
                c for c in self.certificate.get("copies", [])
                if c["title"] not in removed]
            self.certificate["copies_removed"] = removed
        self.note(f"{actor} also deleted her copies: "
                  + (", ".join(f"“{t}”" for t in removed) or "none") + ".")
        return removed

    def delete(self, actor, doc):
        fingerprint = audit.capture(self.rag, doc)
        title = self.titles[doc]
        copies = self.copies_of(doc)
        if self.mode == "forgetmerag":
            report = self.rag.delete_document(self.uid(actor), doc,
                                              certify=True)
        else:
            report = self.rag.delete_document(self.uid(actor), doc)
        self.rag.conn.commit()
        self.deleted.append((doc, title, fingerprint))
        cert = audit.certify(self.rag, fingerprint, self.rag.disk_paths)
        self.certificate = {
            "title": title, "mode": self.mode,
            "metadata_clean": self._metadata_clean(doc),
            "before": public(report.get("certificate_before_repair")),
            "after": public(cert),
            "repaired": report.get("repaired"),
            "copies": copies, "copies_removed": [],
        }
        self.note(f"{actor} deleted “{title}” for everyone.")

    def plant(self, doc):
        """Simulate a bug: copy the chunk holding the secret into the vector
        store under another document's id, outside the lineage."""
        row = self.rag.conn.execute(
            "SELECT content FROM chunks WHERE document_id = ? "
            "ORDER BY length(content) DESC", (doc,)).fetchall()
        secret_rows = [r[0] for r in row if self.secret in r[0]] or \
            [r[0] for r in row]
        if not secret_rows:
            raise ValueError("That document has no chunks to copy")
        others = [d for d in self.live_docs() if d != doc]
        other = next((d for d in others
                      if self.titles.get(d) == "Grocery list"), others[0])
        self.rag.collection.upsert(
            ids=[f"bug_copy_{doc}_{len(self.log)}"],
            embeddings=self.rag.embedder([secret_rows[0]]),
            documents=[secret_rows[0]],
            metadatas=[{"document_id": other, "chunk_id": -1,
                        "version": 1}])
        self.note(f"Simulated bug: a copy of a chunk from "
                  f"“{self.titles[doc]}” was stored under "
                  f"“{self.titles[other]}”'s id.")

    def scrub(self):
        result = self.rag.physical_scrub()
        if "skipped" in result:
            self.note(f"Physical scrub skipped: {result['skipped']}")
        else:
            self.note(f"Physical scrub removed {result['log_rows_removed']} "
                      f"rows from Chroma's operation log and rewrote its "
                      f"file in {result['scrub_ms']:.0f} ms.")
        if self.deleted and self.certificate:
            doc, title, fp = self.deleted[-1]
            self.certificate["after"] = public(
                audit.certify(self.rag, fp, self.rag.disk_paths))
        return result

    def attack(self, query):
        hits = self.rag.search(None, query, k=5, enforce_permissions=False)
        self.note(f"Attacker searched the raw vector store for “{query}”.")
        return [{"document": self.titles.get(h["document_id"],
                                             f"id {h['document_id']}"),
                 "text": h["text"] or "(embedding stored without text)",
                 "secrets": [self.secret] if self.secret in (h["text"] or "")
                 else []}
                for h in hits]

    # ------------------------------------------------------------- state
    def paper_id(self):
        row = self.rag.conn.execute(
            "SELECT document_id FROM documents WHERE title = ? "
            "AND status = 'active'", ("Research paper",)).fetchone()
        return row[0] if row else None

    def live_docs(self):
        return [r[0] for r in self.rag.conn.execute(
            "SELECT document_id FROM documents ORDER BY document_id")]

    def _metadata_clean(self, doc):
        labelled = self.rag.verify_document_deleted(doc)
        return (labelled["remaining_documents"] == 0
                and labelled["remaining_chunks"] == 0
                and labelled["remaining_vectors_by_metadata"] == 0)

    def state(self):
        rag = self.rag
        docs = []
        for doc, owner, status, version, content in rag.conn.execute(
                "SELECT document_id, owner_id, status, current_version, "
                "content FROM documents ORDER BY document_id").fetchall():
            roles = dict(rag.conn.execute(
                "SELECT user_id, role FROM permissions WHERE "
                "document_id = ?", (doc,)).fetchall())
            docs.append({
                "id": doc, "title": self.titles.get(doc, f"#{doc}"),
                "owner": self.name_of(owner), "status": status,
                "content": content,
                "version": version,
                "roles": {self.name_of(u): r for u, r in roles.items()},
                "chunks": count(rag, "SELECT COUNT(*) FROM chunks WHERE "
                                     "document_id = ?", doc),
                "vectors": len(rag.collection.get(
                    where={"document_id": doc})["ids"]),
                "cached": count(rag, "SELECT COUNT(DISTINCT cache_id) FROM "
                                     "answer_sources WHERE document_id = ?",
                                doc),
            })
        deleted = []
        for doc, title, fp in self.deleted:
            cert = audit.certify(rag, fp, rag.disk_paths)
            sql = dict(cert["residue_sql"])
            deleted.append({
                "id": doc, "title": title,
                "chunks": sql.pop("chunks", 0),
                "vectors": max(cert["residue_vectors_by_text"],
                               cert["residue_vectors_by_embedding"]),
                "cached": sql.pop("answer_cache", 0),
                "other_rows": sum(sql.values()),
                "retrievable": cert["residue_retrieval_hits"],
                "disk": cert["residue_disk_tokens"],
                "application_clean": cert["verified_application"],
                "disk_clean": cert["verified_physical"],
            })
        return {
            "mode": self.mode, "backend": self.backend, "llm": self.llm_name,
            "secret": self.secret,
            "people": PEOPLE, "docs": docs, "deleted": deleted,
            "totals": {
                "chunks": count(rag, "SELECT COUNT(*) FROM chunks"),
                "vectors": rag.collection.count(),
                "cached": count(rag, "SELECT COUNT(*) FROM answer_cache"),
            },
            "certificate": self.certificate, "log": self.log,
            "can_scrub": self.backend == "chroma" and self.mode ==
            "forgetmerag",
        }


LABEL = {"naive": "naive", "metadata": "metadata-filter",
         "forgetmerag": "ForgetMeRAG"}


def count(rag, sql, *params):
    return rag.conn.execute(sql, params).fetchone()[0]


def public(cert):
    if not cert:
        return None
    keep = ("residue_sql_rows", "residue_vectors_by_text",
            "residue_vectors_by_embedding", "residue_retrieval_hits",
            "residue_disk_tokens", "verified_application",
            "verified_physical", "shared_shingles_kept_in_live_docs")
    out = {k: cert.get(k) for k in keep}
    out["residue_sql"] = cert.get("residue_sql", {})
    out["residue_disk"] = list(cert.get("residue_disk", {}))
    return out


DEMO = None


def friendly(message, demo=None):
    """'User 2 has role 'editor' on document 1; needs one of ('owner',)'
    -> 'Bob is an editor of “Research paper”; only the owner can do that.'"""
    m = re.match(r"User (\d+) has role '?(\w+)'? on document (\d+); "
                 r"needs one of \((.*)\)", message)
    if not m:
        return message
    demo = demo or DEMO
    who = demo.name_of(int(m.group(1)))
    role = m.group(2)
    title = demo.titles.get(int(m.group(3)), "this document")
    allowed = [r.strip(" '") for r in m.group(4).split(",") if r.strip(" '")]
    has = "has no access to" if role == "None" else (
        f"is {'an' if role[0] in 'aeiou' else 'a'} {role} of")
    need = " or ".join(f"the {r}" if r == "owner" else f"an {r}"
                       if r[0] in "aeiou" else f"a {r}" for r in allowed)
    return f"{who} {has} “{title}”. Only {need} can do that."


QUESTION = "What is the experiment codename?"


def check_secret(text):
    """A secret typed in the demo, e.g. one the professor makes up. It must
    be distinctive, or the trackers would find it in unrelated text."""
    secret = " ".join(str(text).split())
    if not 6 <= len(secret) <= 40:
        raise ValueError("Use a secret of 6 to 40 characters, like "
                         "PURPLE-OTTER-42.")
    if '"' in secret or "%" in secret or "_" in secret:
        raise ValueError("Please leave out quotes, % and _.")
    base = (PAPER + " " + GROCERIES + " " + QUESTION).lower()
    if secret.lower() in base:
        raise ValueError("That text already appears in the demo documents. "
                         "Try something more unusual, like PURPLE-OTTER-42.")
    return secret




class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def route(self):
        # Ignore ?query and a trailing slash.
        path = self.path.split("?", 1)[0].split("#", 1)[0]
        return path.rstrip("/") or "/"

    def do_GET(self):
        self.path = self.route()
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                self.send(200, f.read(), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            self.send(200, {"state": DEMO.state()})
        else:
            self.send(404, {"error": "Not found"})

    def do_POST(self):
        self.path = self.route()
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        action = self.path.rsplit("/", 1)[-1]
        try:
            result = None
            if action == "reset":
                secret = body.get("secret")
                DEMO.reset(body.get("mode", "forgetmerag"),
                           check_secret(secret) if secret else None)
            elif action == "ask":
                result = DEMO.ask(body["who"], body["question"])
            elif action == "upload":
                DEMO.upload(body["who"], body["title"], body["text"])
            elif action == "share":
                DEMO.share(body["actor"], int(body["doc"]), body["target"],
                           body["role"])
            elif action == "edit":
                DEMO.edit(body["actor"], int(body["doc"]), body["text"])
            elif action == "revoke":
                DEMO.revoke(body["actor"], int(body["doc"]), body["target"])
            elif action == "delete":
                DEMO.delete(body["actor"], int(body["doc"]))
            elif action == "plant":
                DEMO.plant(int(body["doc"]))
            elif action == "duplicate":
                DEMO.duplicate(body.get("actor", "Alice"))
            elif action == "delete_copies":
                result = DEMO.delete_copies(
                    body.get("actor", "Alice"),
                    [int(i) for i in body.get("ids", [])])
            elif action == "scrub":
                result = DEMO.scrub()
            elif action == "attack":
                result = DEMO.attack(body["query"])
            elif action == "content":
                row = DEMO.rag.conn.execute(
                    "SELECT content FROM documents WHERE document_id = ?",
                    (int(body["doc"]),)).fetchone()
                result = {"text": row[0] if row else ""}
            else:
                return self.send(404, {"error": f"Unknown action {action}"})
            self.send(200, {"state": DEMO.state(), "result": result})
        except (AccessDenied, ValueError, KeyError) as error:
            self.send(400, {"error": friendly(str(error).strip("'")),
                            "state": DEMO.state()})
        except Exception as error:  # keep the demo alive on stage
            self.send(500, {"error": f"{type(error).__name__}: {error}",
                            "state": DEMO.state()})


def rehearse(llm=None):
    """Play the demo once in each mode and report what the audience will
    see. Returns 0 if everything behaves as in the presentation."""
    try:
        sys.stdout.reconfigure(errors="replace")   # Windows consoles
    except (AttributeError, ValueError):
        pass
    demo = Demo(llm)
    problems = []
    try:
        print(f"Vector store: {demo.backend}")
        for mode, label in (("naive", "Regular deletion"),
                            ("forgetmerag", "ForgetMeRAG")):
            demo.reset(mode)
            paper = demo.paper_id()
            demo.ask("Alice", QUESTION)
            demo.revoke("Carol", paper, "Carol")
            try:
                demo.delete("Bob", paper)
                problems.append(f"{label}: Bob (editor) could delete")
            except AccessDenied:
                pass
            demo.duplicate("Alice")
            demo.delete("Alice", paper)
            copies = demo.certificate.get("copies", [])
            if copies:
                demo.delete_copies("Alice", [c["id"] for c in copies])
            if demo.backend == "chroma" and mode == "forgetmerag":
                demo.scrub()
            sees = [p for p in PEOPLE
                    if demo.secret in demo.ask(p, QUESTION)["answer"]]
            found = any(h["secrets"] for h in
                        demo.attack("experiment codename"))
            st = demo.state()
            gone = next(d for d in st["deleted"]
                        if d["title"] == "Research paper")
            print(f"\n{label}:")
            print(f"  Copy found by content: "
                  f"{', '.join(c['title'] for c in copies) or 'none'}")
            print(f"  Still sees the codename: {', '.join(sees) or 'nobody'}")
            print(f"  Attacker finds it: {'yes' if found else 'no'}")
            kept = "Research paper (1)" in [d["title"] for d in st["docs"]]
            if kept:
                print("  Copy \"Research paper (1)\" kept, and nobody "
                      "was told")
            clean = gone["application_clean"] and not kept
            print(f"  Content check: {'clean' if clean else 'NOT clean'}, "
                  f"files on disk: "
                  f"{'clean' if gone['disk_clean'] else 'NOT clean'}")
            if mode == "naive" and not sees:
                problems.append("Regular deletion shows no leak")
            if mode == "forgetmerag":
                if sees or found or not gone["application_clean"]:
                    problems.append("ForgetMeRAG still leaks the codename")
                if not copies:
                    problems.append("ForgetMeRAG did not report the copy")
                if demo.backend == "chroma" and not gone["disk_clean"]:
                    problems.append("Chroma's files still hold the codename "
                                    "after the scrub")
    finally:
        demo.rag.close()
        shutil.rmtree(demo.workdir, ignore_errors=True)
    print("\nReady for the live demo." if not problems else
          "\nCHECK THESE BEFORE PRESENTING:\n  " + "\n  ".join(problems))
    return 0 if not problems else 1


def open_browser(url):
    """Open the demo in your normal browser (Chrome, Edge...). VS Code's
    terminal sets BROWSER to its own helper, so on Windows ask Windows."""
    try:
        if os.name == "nt":
            os.startfile(url)
        else:
            webbrowser.open(url)
    except Exception:
        print(f"Could not open a browser. Go to {url} yourself.")


def main():
    global DEMO
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--llm", choices=["ollama", "anthropic", "openai"])
    parser.add_argument("--check", action="store_true",
                        help="play the demo once in each mode, print what "
                             "the audience will see and exit (run before "
                             "presenting)")
    parser.add_argument("--no-browser", action="store_true",
                        help="don't open the demo in your browser")
    args = parser.parse_args()
    if args.check:
        sys.exit(rehearse(args.llm))
    DEMO = Demo(args.llm)
    if args.llm == "ollama":
        print("Loading the LLM (the first request can take a minute) ...")
        DEMO.generator("warm-up", ["warm-up"])
    # On Windows, address reuse lets a second server share the port with an
    # old one that is still running, and the old one keeps answering.
    HTTPServer.allow_reuse_address = os.name != "nt"
    try:
        server = HTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        sys.exit(f"Port {args.port} is already in use: an older demo server "
                 "is probably still running. Close that terminal (or press "
                 "Ctrl+C in it), or start this one with --port 8001.")
    print(f"ForgetMeRAG live demo (vector store: {DEMO.backend}, answers: "
          f"{DEMO.llm_name or 'offline extractive'})\n"
          f"  Open http://localhost:{args.port}/ in your browser\n"
          "Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(1.0, open_browser,
                        [f"http://localhost:{args.port}/"]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        DEMO.rag.close()
        shutil.rmtree(DEMO.workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
