"""
Analysis of the graded results (run after run_eval.py has graded every model).

Reads   results/vllm/<model>/<condition>.jsonl
Writes  results/analysis/
          summary.csv        one row per model and condition
          by_level.csv       accuracy per difficulty level (1-5)
          judge_check.csv    En-Only answers the judge model counted as correct (for a manual check)
          fig_accuracy.png   accuracy per model and condition
          fig_by_level.png   accuracy per difficulty level, one panel per model
          fig_length.png     mean answer length per model and condition

Usage (in ~/upt, venv on):  python analyze.py
"""

import csv
import json
import os
import statistics
import sys

sys.path.insert(0, "exercises")
from hendrycks_utils import last_boxed_only_string

MODELS = ["1.5B", "7B", "14B", "32B"]
CONDITIONS = ["en_only", "en_cot", "target_cot"]
NAMES = {"en_only": "En-Only", "en_cot": "En-CoT", "target_cot": "Target-CoT"}
COLORS = {"en_only": "#257de0", "en_cot": "#f47230", "target_cot": "#00b894"}   # validated palette
HATCHES = {"en_only": "", "en_cot": "//", "target_cot": ".."}                   # for black-and-white print
MARKERS = {"en_only": "o", "en_cot": "s", "target_cot": "^"}
LABELS = {"1.5B": "1,5B", "7B": "7B", "14B": "14B", "32B": "32B"}           # Estonian decimal comma
IN_DIR = os.path.join("results", "vllm")
OUT_DIR = os.path.join("results", "analysis")


def load(model, condition):
    path = os.path.join(IN_DIR, model, f"{condition}.jsonl")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(x):
    """Estonian number format: 87,8"""
    return f"{x:.1f}".replace(".", ",")


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = {}
    for m in MODELS:
        for c in CONDITIONS:
            recs = load(m, c)
            if recs is None:
                print(f"missing: {m} {c} (not graded yet?)")
                continue
            data[(m, c)] = recs

    # 1) Summary per model and condition
    summary = []
    for (m, c), recs in data.items():
        n = len(recs)
        tokens = [r["n_output_tokens"] for r in recs]
        summary.append({
            "model": m,
            "condition": NAMES[c],
            "n": n,
            "correct": sum(r["correct"] for r in recs),
            "accuracy_pct": round(100 * sum(r["correct"] for r in recs) / n, 1),
            "answer_correct": sum(r["answer_alone"] for r in recs),
            "language_ok": sum(r["language_compliance"] == 1 for r in recs),
            "hit_limit": sum(r["hit_limit"] for r in recs),
            "no_boxed": sum(r["verified_by"] == "no_boxed" for r in recs),
            "correct_by_is_equiv": sum(r["verified_by"] == "is_equiv" for r in recs),
            "judge_used": sum(r["verified_by"] in ("judge", "judge_failed") for r in recs),
            "judge_said_correct": sum(r["verified_by"] == "judge" and r["answer_alone"] == 1 for r in recs),
            "judge_failed": sum(r["verified_by"] == "judge_failed" for r in recs),
            "mean_tokens": round(statistics.mean(tokens)),
            "median_tokens": round(statistics.median(tokens)),
        })
    write_csv(os.path.join(OUT_DIR, "summary.csv"), summary)

    # 2) Accuracy per difficulty level
    by_level = []
    for (m, c), recs in data.items():
        for level in ["1", "2", "3", "4", "5"]:
            sub = [r for r in recs if str(r["level"]) == level]
            if sub:
                by_level.append({
                    "model": m, "condition": NAMES[c], "level": int(level), "n": len(sub),
                    "accuracy_pct": round(100 * sum(r["correct"] for r in sub) / len(sub), 1),
                })
    write_csv(os.path.join(OUT_DIR, "by_level.csv"), by_level)

    # 3) Answers the judge counted as correct in En-Only, for a manual check
    check = []
    for m in MODELS:
        for r in data.get((m, "en_only"), []):
            if r["verified_by"] == "judge" and r["answer_alone"] == 1:
                boxed = last_boxed_only_string(r["response"]) or ""
                check.append({"model": m, "problem": r["row_index"], "gold": r["answer"], "model_answer": boxed})
    if check:
        write_csv(os.path.join(OUT_DIR, "judge_check.csv"), check)

    # Print the main table
    print(f"\n{'model':<6}{'condition':<12}{'accuracy':>9}{'answer ok':>11}{'lang ok':>9}{'limit':>7}"
          f"{'judge used':>12}{'judge ok':>10}{'mean tok':>10}")
    for s in summary:
        print(f"{s['model']:<6}{s['condition']:<12}{s['accuracy_pct']:>8}%{s['answer_correct']:>11}"
              f"{s['language_ok']:>9}{s['hit_limit']:>7}{s['judge_used']:>12}{s['judge_said_correct']:>10}"
              f"{s['mean_tokens']:>10}")

    make_figures(summary, by_level)
    print(f"\nSaved to {OUT_DIR}/")


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#666666")
    ax.tick_params(colors="#191919", labelsize=10)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def grouped_bars(summary, key, ylabel, fname, fmt, ymax=None):
    import matplotlib.pyplot as plt
    models = [m for m in MODELS if any(s["model"] == m for s in summary)]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    width = 0.26
    for i, c in enumerate(CONDITIONS):
        vals = [next((s[key] for s in summary if s["model"] == m and s["condition"] == NAMES[c]), 0) for m in models]
        xs = [j + (i - 1) * (width + 0.02) for j in range(len(models))]
        bars = ax.bar(xs, vals, width, color=COLORS[c], hatch=HATCHES[c], edgecolor="white",
                      linewidth=1.5, label=NAMES[c])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt(v), ha="center", va="bottom",
                    fontsize=8, color="#191919")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([LABELS[m] for m in models])
    ax.set_xlabel("Mudel", color="#191919")
    ax.set_ylabel(ylabel, color="#191919")
    if ymax:
        ax.set_ylim(0, ymax)
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
    style(ax)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, fname), facecolor="white")
    plt.close(fig)


def make_figures(summary, by_level):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: pip install matplotlib  (tables were saved anyway)")
        return

    grouped_bars(summary, "accuracy_pct", "Täpsus (%)", "fig_accuracy.png", pct, ymax=105)
    grouped_bars(summary, "mean_tokens", "Vastuse keskmine pikkus (tokenit)", "fig_length.png",
                 lambda v: f"{v:,}".replace(",", " "))

    level_figure(by_level)


def level_figure(by_level):
    import matplotlib.pyplot as plt
    models = [m for m in MODELS if any(r["model"] == m for r in by_level)]
    # 2x2 grid so the figure stays readable at A4 text width
    fig, axes = plt.subplots(2, 2, figsize=(7, 6), dpi=200, sharey=True, sharex=True)
    axes = axes.flatten()
    for ax, m in zip(axes, models):
        for c in CONDITIONS:
            pts = sorted((r["level"], r["accuracy_pct"]) for r in by_level
                         if r["model"] == m and r["condition"] == NAMES[c])
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS[c], linewidth=2,
                        marker=MARKERS[c], markersize=7, markeredgecolor="white", markeredgewidth=1.2,
                        label=NAMES[c])
        ax.set_title(LABELS[m], fontsize=12, color="#191919", pad=8)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_ylim(0, 105)
        style(ax)
        # every panel gets its own axis labels and tick labels
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.set_xlabel("Ülesande raskusaste", color="#191919", fontsize=11)
        ax.set_ylabel("Täpsus (%)", color="#191919", fontsize=11)
    for ax in axes[len(models):]:
        ax.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0),
               fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_by_level.png"), facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
