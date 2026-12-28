#! /usr/bin/env python3
"""Per-task scatter plots of run.py's results, in the usual ICAPS style.

One point per task: x is our lifted encoding, y the compilation (Alba), both
on the same log scale, with the y = x diagonal. Points above the diagonal are
tasks where ours needs less. Tasks one approach did not finish (time-out,
memory-out, error) go on a separate band beyond the limit, marked by a dashed
line and labelled with --fail-label. One marker shape and colour per domain.

Writes one single-column PDF per metric (default: time, memory, grounding
size), sized for the AAAI/ICAPS template, with Times text.

  python scatter.py                          # all metrics, results.csv
  python scatter.py --metric time --no-tex   # without a LaTeX install
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent

# AAAI/ICAPS single column: 3.3125 in wide; 8 pt text next to 10 pt body.
COLUMN_WIDTH = 3.3125
FONT_SIZE = 8

# Okabe-Ito hues, one per domain in fixed order, each with its own marker so
# that identity never rests on colour alone (print, colour-vision deficiency).
STYLES = [
    ("#0072B2", "o"),
    ("#D55E00", "s"),
    ("#009E73", "^"),
    ("#CC79A7", "D"),
    ("#E69F00", "v"),
    ("#56B4E9", "P"),
    ("#000000", "X"),
]

METRICS = {
    # name: (csv column, axis quantity, needs the run to finish)
    "time": ("wall_time", "time (s)", True),
    "memory": ("peak_memory_mib", "peak memory (MiB)", True),
    "grounding": ("ground_rules", "ground rules", False),
}


def load(path, script):
    runs = defaultdict(dict)
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["script"] == script:
                runs[row["name"]][row["approach"]] = row
    return {name: r for name, r in runs.items() if "ours" in r and "alba" in r}


def value(row, column, needs_ok):
    """The run's value, or None when it counts as not solved."""
    if needs_ok and row["status"] != "ok":
        return None
    if row[column] in ("", None):
        return None
    return max(float(row[column]), 1e-9)


def setup_style(use_tex):
    params = {
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE - 1,
        "xtick.labelsize": FONT_SIZE - 1,
        "ytick.labelsize": FONT_SIZE - 1,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "pdf.fonttype": 42,  # embed TrueType: required by the AAAI checker
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,
    }
    if use_tex:
        params.update({
            "text.usetex": True,
            "font.family": "serif",
            "text.latex.preamble": r"\usepackage{newtxtext}\usepackage{newtxmath}",
        })
    else:
        params.update({"font.family": "serif",
                       "font.serif": ["Times New Roman", "Nimbus Roman",
                                      "TeX Gyre Termes", "STIXGeneral"],
                       "mathtext.fontset": "stix"})
    matplotlib.rcParams.update(params)


def scatter(runs, metric, args, out):
    column, quantity, needs_ok = METRICS[metric]
    points = []  # (domain, x, y) with None for unsolved
    for name, r in sorted(runs.items()):
        x = value(r["ours"], column, needs_ok)
        y = value(r["alba"], column, needs_ok)
        if x is None and y is None and not args.keep_both_failed:
            continue
        points.append((r["ours"]["domain"], x, y))
    if not points:
        print(f"{metric}: no data, skipped")
        return

    solved = [v for _, x, y in points for v in (x, y) if v is not None]
    lo = args.min if args.min else 10 ** math.floor(math.log10(min(solved)))
    if metric == "time" and args.time_limit:
        limit = args.time_limit
    elif metric == "memory" and args.memory_limit:
        limit = args.memory_limit
    else:
        limit = 10 ** math.ceil(math.log10(max(solved) * 1.01))
    # Unsolved band sits beyond the limit, at a fixed fraction of a decade.
    fail = limit * 10 ** 0.35
    hi = limit * 10 ** 0.55

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH * args.scale,
                                    COLUMN_WIDTH * args.scale))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")

    grey = "0.55"
    ax.plot([lo, hi], [lo, hi], color=grey, lw=0.6, zorder=1)
    for factor in args.factor_lines:
        for f in (factor, 1 / factor):
            ax.plot([lo, hi], [lo * f, hi * f], color=grey, lw=0.4, ls=":", zorder=1)
    has_fail = any(x is None or y is None for _, x, y in points)
    if has_fail:
        ax.axvline(limit, color=grey, lw=0.5, ls="--", zorder=1)
        ax.axhline(limit, color=grey, lw=0.5, ls="--", zorder=1)

    domains = sorted({d for d, _, _ in points})
    styles = {d: STYLES[i % len(STYLES)] for i, d in enumerate(domains)}
    for domain in domains:
        color, marker = styles[domain]
        xs = [fail if x is None else x for d, x, _ in points if d == domain]
        ys = [fail if y is None else y for d, _, y in points if d == domain]
        ax.scatter(xs, ys, s=args.marker_size, marker=marker, facecolor=color,
                   edgecolor="white", linewidth=0.4, alpha=0.9, zorder=3,
                   clip_on=False, label=domain)

    # Decade ticks only, plus the unsolved band.
    ticks = [10 ** e for e in range(round(math.log10(lo)), round(math.log10(limit)) + 1)
             if lo <= 10 ** e <= limit]
    labels = [tick_label(t) for t in ticks]
    if has_fail:
        ticks.append(fail)
        labels.append(args.fail_label)
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.minorticks_off()

    ax.set_xlabel(f"{args.x_label}: {quantity}")
    ax.set_ylabel(f"{args.y_label}: {quantity}")

    handles = [Line2D([], [], ls="", marker=styles[d][1], markersize=4,
                      markerfacecolor=styles[d][0], markeredgecolor="white",
                      markeredgewidth=0.4, label=args.domain_names.get(d, d))
               for d in domains]
    ax.legend(handles=handles, loc="best", frameon=False,
              handletextpad=0.2, borderaxespad=0.3, labelspacing=0.25)

    fig.savefig(out)
    plt.close(fig)

    below = sum(1 for _, x, y in points if better(x, y))
    above = sum(1 for _, x, y in points if better(y, x))
    print(f"{metric}: {len(points)} tasks -> {out.name}  "
          f"(ours lower on {below}, compilation lower on {above})")


def better(a, b):
    """a strictly lower than b, unsolved counting as infinite."""
    if a is None:
        return False
    return b is None or a < b


def tick_label(t):
    if matplotlib.rcParams["text.usetex"]:
        return rf"$10^{{{round(math.log10(t))}}}$"
    return rf"$10^{{{round(math.log10(t))}}}$"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=HERE / "results.csv")
    parser.add_argument("--out-dir", type=Path, default=HERE / "plots")
    parser.add_argument("--script", default="list-facets",
                        help="which fasb workload of the results to plot")
    parser.add_argument("--metric", choices=METRICS, action="append")
    parser.add_argument("--time-limit", type=float, default=300,
                        help="must match run.py; unsolved go beyond it")
    parser.add_argument("--memory-limit", type=float, default=3072)
    parser.add_argument("--min", type=float, help="lower axis limit")
    parser.add_argument("--factor-lines", type=float, nargs="*", default=[10],
                        help="dotted y = f·x guides (none: --factor-lines)")
    parser.add_argument("--x-label", default="Lifted encoding (ours)")
    parser.add_argument("--y-label", default="Compilation")
    parser.add_argument("--fail-label", default="unsolved")
    parser.add_argument("--marker-size", type=float, default=14)
    parser.add_argument("--scale", type=float, default=1.0,
                        help="figure width in columns (2.1 for a full-width figure)")
    parser.add_argument("--keep-both-failed", action="store_true",
                        help="also draw tasks neither approach solved")
    parser.add_argument("--no-tex", action="store_true")
    args = parser.parse_args()
    args.domain_names = {"barman-opt11-strips": "barman"}

    setup_style(not args.no_tex)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = load(args.results, args.script)
    for metric in args.metric or list(METRICS):
        scatter(runs, metric, args,
                args.out_dir / f"scatter-{args.script}-{metric}.pdf")


if __name__ == "__main__":
    main()
