"""Run the whole ForgetMeRAG project with one command.

    python run_all.py            # quick check, about 5 minutes
    python run_all.py --full     # the full evaluation used in the paper
    python run_all.py --llm      # also the real-LLM experiment (needs Ollama)

Steps: check the setup, run the tests, run the narrated demo, run the
experiments, draw the figures, then print where everything is. The quick
check writes to results_check/ and figures_check/ so it never overwrites the
results in results/.
"""

import argparse
import importlib.util
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def banner(text):
    print("\n" + "=" * 72 + f"\n{text}\n" + "=" * 72, flush=True)


def has(module):
    return importlib.util.find_spec(module) is not None


def ollama_running():
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        return True
    except Exception:
        return False


def run(step, args):
    started = time.time()
    code = subprocess.call([PY] + args, cwd=ROOT)
    took = time.time() - started
    status = "ok" if code == 0 else f"FAILED (exit code {code})"
    print(f"\n-> {step}: {status} in {took:.0f} s", flush=True)
    return code == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--full", action="store_true",
                        help="full evaluation (about 30-40 min) into results/")
    parser.add_argument("--llm", action="store_true",
                        help="include the real-LLM experiment (needs Ollama)")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    banner("1. Checking the setup")
    print(f"Python {sys.version.split()[0]}")
    missing = [m for m in ("numpy", "pytest") if not has(m)]
    if missing:
        sys.exit(f"Missing packages: {', '.join(missing)}. "
                 "Run: pip install -r requirements.txt")
    print(f"ChromaDB:   {'yes' if has('chromadb') else 'no (an in-memory store is used instead)'}")
    print(f"matplotlib: {'yes' if has('matplotlib') else 'no (figures are skipped)'}")
    llm = args.llm and ollama_running()
    if args.llm and not llm:
        print("Ollama:     not running, so the real-LLM experiment is "
              "skipped (install from https://ollama.com, then "
              "'ollama pull llama3.2')")
    elif args.llm:
        print("Ollama:     running")

    results = "results" if args.full else "results_check"
    figures = "figures" if args.full else "figures_check"
    outcome = {}

    if not args.skip_tests:
        banner("2. Running the tests")
        outcome["tests"] = run("tests", ["-m", "pytest", "-q"])

    banner("3. The story: delete a shared document and prove it is gone")
    outcome["demo"] = run("demo", ["demo.py"])

    banner(f"4. Experiments ({'full' if args.full else 'quick'}) -> "
           f"{results}/")
    experiments = "e1,e2,e3,e4,e5,e6,e7,e9,e10,e11" + (",e8" if llm else "")
    command = ["experiments/run_evaluation.py", "--only", experiments,
               "--out", results]
    if args.full:
        command += ["--scale-users", "100,1000,3000"]
    else:
        command += ["--scale-users", "100,1000", "--deletes", "100",
                    "--new-docs", "100", "--ablation-trials", "5",
                    "--copy-trials", "5", "--coowner-trials", "10",
                    "--crash-trials", "10",
                    "--shared-trials", "10", "--reuse-trials", "20",
                    "--llm-docs", "6"]
    outcome["experiments"] = run("experiments", command)

    if has("matplotlib"):
        banner(f"5. Figures -> {figures}/")
        outcome["figures"] = run("figures", [
            "experiments/make_figures.py", "--results", results,
            "--out", figures])

    banner("Done")
    for step, ok in outcome.items():
        print(f"  {step:<12} {'ok' if ok else 'FAILED'}")
    folder = os.path.join(ROOT, results)
    summary = sorted(f for f in os.listdir(folder)
                     if f.startswith("summary") and f.endswith(".md")) \
        if os.path.isdir(folder) else []
    print(f"""
Where to look:
  README.md                      design, explanations and all results
  {results}/{summary[0] if summary else 'summary.md'}
                                 every table from this run
  {figures}/                     charts
  results/, results_semantic/    the full runs reported in the README

Live demo for the presentation:
  python app/server.py           then open http://localhost:8000
""")
    sys.exit(0 if all(outcome.values()) else 1)


if __name__ == "__main__":
    main()
