"""Figures for the paper, built from the CSVs in results/.

    python experiments/make_figures.py            # reads results/, writes figures/
    python experiments/make_figures.py --results results --out figures

Each figure is skipped if its CSV is missing. Needs matplotlib.

Colour follows the strategy in every figure (validated categorical palette,
first three slots; passes colour-vision-deficiency checks for all pairs).
Lines are also labelled at their ends and use different markers, and bars
carry their values, so nothing depends on colour alone (also for print).
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STRATEGIES = ["naive", "metadata", "forgetmerag"]
LABEL = {"naive": "Naive", "metadata": "Metadata filter",
         "forgetmerag": "ForgetMeRAG"}
COLOR = {"naive": "#257de0", "metadata": "#f47230", "forgetmerag": "#00b894"}
MARKER = {"naive": "o", "metadata": "s", "forgetmerag": "D"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def read(results, name):
    path = os.path.join(results, name)
    if not os.path.exists(path):
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def val(row, key, scale=1.0):
    """(mean, min, max) if the run had several seeds, else the value."""
    v, lo, hi = num(row.get(key)), num(row.get(f"{key}_min")), \
        num(row.get(f"{key}_max"))
    if v is None:
        return None
    if lo is None or hi is None:
        return v * scale
    return (v * scale, lo * scale, hi * scale)


def end_labels(ax, ends):
    """Label each line at its last point; nudge labels apart vertically so
    neighbouring lines never print on top of each other."""
    if not ends:
        return
    low, high = ax.get_ylim()
    gap = (high - low) * 0.07
    ends = sorted(ends)
    placed = []
    for y, x, text in ends:
        if placed and y - placed[-1][0] < gap:
            y = placed[-1][0] + gap
        placed.append((y, x, text))
    for y, x, text in placed:
        ax.annotate(text, (x, y), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT,
                    annotation_clip=False)


def line_panels(rows, metrics, titles, ylabel, path, note):
    modes_present = {r["mode"] for r in rows}
    single = len(modes_present) == 1
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics),
                                                     3.4), sharey=False)
    fig.subplots_adjust(wspace=0.65 if not single else 0.35, bottom=0.2)
    axes = axes if len(metrics) > 1 else [axes]
    for ax, metric, title in zip(axes, metrics, titles):
        ends = []
        for mode in STRATEGIES:
            pts = sorted((num(r["primed_docs"]), num(r[metric]),
                          num(r.get(f"{metric}_min")),
                          num(r.get(f"{metric}_max")))
                         for r in rows if r["mode"] == mode
                         and num(r.get(metric)) is not None)
            if not pts:
                continue
            xs, ys, lows, highs = zip(*pts)
            if all(v is not None for v in lows + highs):
                ax.vlines(xs, lows, highs, color=COLOR[mode], linewidth=1.2,
                          alpha=0.7)
            ax.plot(xs, ys, color=COLOR[mode], marker=MARKER[mode],
                    markersize=6, linewidth=2, label=LABEL[mode],
                    markeredgecolor="white", markeredgewidth=1.2)
            ends.append((ys[-1], xs[-1], LABEL[mode]))
        ax.set_xscale("log")
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("documents in the system (log scale)")
        ax.set_ylabel(ylabel)
        xs_all = sorted({num(r["primed_docs"]) for r in rows})
        ax.set_xticks(xs_all)
        ax.set_xticklabels([f"{int(x):,}" for x in xs_all])
        ax.minorticks_off()
        ax.margins(x=0.15)
        ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.08)
        if not single:
            end_labels(ax, ends)
    if not single:
        axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.text(0.02, 0.0, note, fontsize=8, color=MUTED, ha="left",
             va="bottom")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def grouped_bars(categories, values, ylabel, path, title, note,
                 percent=True):
    """values: {strategy: [value per category]}"""
    fig, ax = plt.subplots(figsize=(1.9 * len(categories) + 1.5, 3.6))
    modes = [m for m in STRATEGIES if m in values]
    width = 0.8 / len(modes)
    for i, mode in enumerate(modes):
        xs = [c + (i - (len(modes) - 1) / 2) * width
              for c in range(len(categories))]
        ys = [v[0] if isinstance(v, tuple) else v for v in values[mode]]
        ranges = [v[1:] if isinstance(v, tuple) else (None, None)
                  for v in values[mode]]
        bars = ax.bar(xs, [y if y is not None else 0 for y in ys],
                      width=width - 0.03, color=COLOR[mode],
                      label=LABEL[mode], edgecolor="white", linewidth=1)
        for x, y, (lo, hi) in zip(xs, ys, ranges):
            if y is not None and lo is not None and hi is not None \
                    and lo != hi:
                ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none",
                            ecolor=TEXT, elinewidth=1, capsize=3)
        for bar, y, (lo, hi) in zip(bars, ys, ranges):
            text = "n/a" if y is None else (f"{y:.0%}" if percent
                                            else f"{y:.0f}")
            top = max(bar.get_height(), hi if hi is not None else 0)
            ax.annotate(text, (bar.get_x() + bar.get_width() / 2, top),
                        xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, fontsize=9)
    ax.grid(axis="x", visible=False)
    if percent:
        ax.set_ylim(0, 1.12)
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.18))
    fig.text(0, -0.12, note, fontsize=8, color=MUTED, ha="left")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    scale = read(args.results, "scale_summary.csv")
    if scale:
        line_panels(
            scale, ["delete_p50_ms", "delete_p99_ms"],
            ["Deletion latency, median (p50)",
             "Deletion latency, tail (p99)"],
            "ms per deleted document",
            os.path.join(args.out, "fig1_deletion_latency_at_scale.png"),
            "Primed with n users x 3 documents, then 300 single-document "
            "deletions. Naive is fastest because it never removes "
            "embeddings.")
        line_panels(
            scale, ["insert_p50_ms", "insert_p99_ms"],
            ["Insert latency, median (p50)", "Insert latency, tail (p99)"],
            "ms per new document",
            os.path.join(args.out, "fig2_insert_latency_at_scale.png"),
            "200 single-document inserts after priming. ForgetMeRAG also "
            "writes lineage rows.")
        ours = [r for r in scale if r["mode"] == "forgetmerag"
                and num(r.get("verify_p50_ms")) is not None]
        if ours:
            line_panels(
                ours, ["delete_p50_ms", "verify_p50_ms"],
                ["ForgetMeRAG: delete (p50)", "ForgetMeRAG: verify (p50)"],
                "ms per deleted document",
                os.path.join(args.out, "fig3_delete_vs_verify_cost.png"),
                "Removing a document via lineage stays cheap; verification "
                "(storage counts + retrieval probes) grows with the "
                "collection.")

    proof = read(args.results, "proof_of_deletion.csv")
    if proof:
        rows = {r["mode"]: r for r in proof if r["hidden_copies"] == "yes"}
        cats = ["metadata check\nsays deleted",
                "content proof:\ndeleted (application)",
                "clean on disk\nright after delete"]
        keys = ["metadata_says_deleted", "content_certified_deleted",
                "physically_clean_on_disk"]
        has_scrub = any(num(r.get("physically_clean_after_scrub"))
                        is not None for r in rows.values())
        if has_scrub:
            cats.append("clean on disk\nafter batch scrub")
            keys.append("physically_clean_after_scrub")
        grouped_bars(
            cats, {m: [val(rows[m], k) for k in keys]
                   for m in STRATEGIES if m in rows},
            "share of deleted documents",
            os.path.join(args.out, "fig4_proof_of_deletion.png"),
            "Deleted from the metadata vs deleted from the content",
            "20 deletions, each with hidden copies of the secret planted "
            "under another document's id. Scrub applies to ForgetMeRAG only.")

    ablation = read(args.results, "ablation.csv")
    if ablation:
        ablation_grid(ablation, os.path.join(
            args.out, "fig6_ablation.png"))

    leaks, cats = {m: [] for m in STRATEGIES}, []
    summary = read(args.results, "summary.csv")
    if summary:
        by = {r["mode"]: r for r in summary}
        cats += ["raw vector\nsearch", "generated\nanswer (cache)"]
        for m in STRATEGIES:
            leaks[m] += [val(by[m], "Q1_leak_unfiltered_retrieval"),
                         val(by[m], "Q1_leak_generated_answer")]
    llm = read(args.results, "llm_answers.csv")
    if llm:
        by = {r["mode"]: r for r in llm}
        cats.append("real LLM,\nsame question")
        for m in STRATEGIES:
            leaks[m].append(val(by[m], "leak_same_question_after"))
    reuse = read(args.results, "id_reuse.csv")
    if reuse:
        by = {r["mode"]: r for r in reuse}
        cats.append("next uploader\n(id reuse)")
        for m in STRATEGIES:
            leaks[m].append(val(by[m], "leaked_to_new_user",
                                1 / num(by[m]["trials"])))
    if cats:
        grouped_bars(
            cats, leaks, "deleted secrets recovered",
            os.path.join(args.out, "fig5_leakage_after_deletion.png"),
            "Can deleted information be recovered? (lower is better)",
            "Synthetic documents with one planted secret each; rates over "
            "deleted documents.")


def ablation_grid(rows, path):
    """Variants x scenarios, shaded by failure rate (one hue, light to
    dark), with the value printed in every cell."""
    from matplotlib.colors import LinearSegmentedColormap

    scenarios = [("cache_after_delete", "cached answer\nafter deletion"),
                 ("cache_after_leave", "cached answer\nafter leaving"),
                 ("hidden_copy", "hidden copy\nafter deletion"),
                 ("stale_update", "old text after\ncrashed edit"),
                 ("crashed_delete", "incomplete after\ncrashed delete"),
                 ("lost_vector_delete", "lost vector delete\n+ id reuse"),
                 ("bytes_on_disk", "text left in\ndatabase file")]
    cols = [k for k, _ in scenarios if k in rows[0]]
    grid = [[num(r[k]) or 0 for k in cols] for r in rows]
    cmap = LinearSegmentedColormap.from_list(
        "failure", ["#ffffff", "#f6c9c5", "#c8322b"])
    fig, ax = plt.subplots(figsize=(1.25 * len(cols) + 3.2,
                                    0.46 * len(rows) + 1.6))
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=9,
                    color="#ffffff" if v > 0.6 else TEXT)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([dict(scenarios)[k] for k in cols], fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["variant"] for r in rows], fontsize=9)
    ax.tick_params(which="both", length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(cols))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.set_title("Which ForgetMeRAG feature prevents which failure? "
                 "(failure rate, lower is better)", loc="left", fontsize=10,
                 color=TEXT, pad=40)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
