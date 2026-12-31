#! /usr/bin/env python3
"""Figures and tables of run.py's results, in the usual ICAPS style.

Writes to --out-dir:

  scatter-time.pdf, scatter-memory.pdf, scatter-grounding.pdf
      One point per task: x our lifted encoding, y the compilation, same log
      scale, y = x diagonal and 10x guides. Points above the diagonal: ours
      needs less. Tasks one approach did not finish go on a band beyond the
      limit (dashed line). Colour/marker per domain when there are few domains,
      otherwise per number k of lifted atoms.
  cactus.pdf
      Number of tasks solved within each time, one curve per approach.
  coverage.tex
      Per-domain coverage (booktabs), best per row in bold, with the tasks
      where both approaches find exactly the same facets.
  summary.txt
      Totals, facet agreement and the tasks that need a look (no plan, facet
      mismatch).

Figures are single-column AAAI/ICAPS (3.3125 in, Times, no Type 3 fonts).
"""

import argparse
import csv
import math
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from run import task_facets  # noqa: E402

HERE = Path(__file__).resolve().parent

COLUMN_WIDTH = 3.3125
FONT_SIZE = 8
GREY = "0.55"

# Okabe-Ito hues in fixed order, each with its own marker (identity never by
# colour alone). Validated: no adjacent pair below the CVD floor without the
# marker as secondary encoding.
STYLES = [
    ("#0072B2", "o"),
    ("#D55E00", "s"),
    ("#009E73", "^"),
    ("#CC79A7", "D"),
    ("#E69F00", "v"),
    ("#56B4E9", "P"),
    ("#000000", "X"),
]
APPROACH_STYLE = {"ours": ("#0072B2", "-"), "alba": ("#D55E00", "--")}

METRICS = {
    # name: (csv column, axis quantity, counts only finished runs)
    "time": ("wall_time", "time (s)", True),
    "memory": ("peak_memory_mib", "peak memory (MiB)", True),
    "grounding": ("ground_rules", "ground rules", False),
}


def setup_style(use_tex):
    params = {
        "font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE - 1,
        "xtick.labelsize": FONT_SIZE - 1, "ytick.labelsize": FONT_SIZE - 1,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.01,
    }
    if use_tex:
        params.update({"text.usetex": True, "font.family": "serif",
                       "text.latex.preamble":
                           r"\usepackage{newtxtext}\usepackage{newtxmath}"})
    else:
        params.update({"font.family": "serif",
                       "font.serif": ["Times New Roman", "Nimbus Roman",
                                      "TeX Gyre Termes", "STIXGeneral"],
                       "mathtext.fontset": "stix"})
    matplotlib.rcParams.update(params)


def load(path, script):
    runs = defaultdict(dict)
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["script"] == script:
                runs[row["name"]][row["approach"]] = row
    return {n: r for n, r in runs.items() if "ours" in r and "alba" in r}


def solved(row):
    return row["status"] == "ok" and row["satisfiable"] != "no"


def value(row, column, needs_ok):
    if needs_ok and not solved(row):
        return None
    if row[column] in ("", None):
        return None
    # Failed or plan-less runs leave an incomplete program: its size means nothing.
    if row["status"] == "error" or row["satisfiable"] == "no":
        return None
    return max(float(row[column]), 1e-9)


def decade_ticks(lo, hi):
    return [10 ** e for e in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
            if lo <= 10 ** e <= hi]


def tick_label(t):
    return rf"$10^{{{round(math.log10(t))}}}$"


# --------------------------------------------------------------------------
# Scatter
# --------------------------------------------------------------------------

def scatter(runs, metric, args, out):
    column, quantity, needs_ok = METRICS[metric]
    points = []  # (category, x, y); None = not solved
    for r in runs.values():
        x = value(r["ours"], column, needs_ok)
        y = value(r["alba"], column, needs_ok)
        if x is None and y is None:
            continue
        points.append((category(r["ours"], args), x, y))
    if not points:
        print(f"{metric}: no data")
        return

    finished = [v for _, x, y in points for v in (x, y) if v is not None]
    lo = 10 ** math.floor(math.log10(min(finished)))
    limit = {"time": args.time_limit, "memory": args.memory_limit}.get(metric) \
        or 10 ** math.ceil(math.log10(max(finished) * 1.01))
    fail = limit * 10 ** 0.35
    hi = limit * 10 ** 0.55

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, COLUMN_WIDTH))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.plot([lo, hi], [lo, hi], color=GREY, lw=0.6, zorder=1)
    for f in (10, 0.1):
        ax.plot([lo, hi], [lo * f, hi * f], color=GREY, lw=0.4, ls=":", zorder=1)
    has_fail = any(x is None or y is None for _, x, y in points)
    if has_fail:
        ax.axvline(limit, color=GREY, lw=0.5, ls="--", zorder=1)
        ax.axhline(limit, color=GREY, lw=0.5, ls="--", zorder=1)

    categories = sorted({c for c, _, _ in points}, key=str)
    styles = {c: STYLES[i % len(STYLES)] for i, c in enumerate(categories)}
    for c in categories:
        color, marker = styles[c]
        xs = [fail if x is None else x for cc, x, _ in points if cc == c]
        ys = [fail if y is None else y for cc, _, y in points if cc == c]
        ax.scatter(xs, ys, s=12, marker=marker, facecolor=color, edgecolor="white",
                   linewidth=0.4, alpha=0.85, zorder=3, clip_on=False)

    ticks = [t for t in decade_ticks(lo, limit) if not has_fail or t < fail / 4]
    labels = [tick_label(t) for t in ticks]
    if has_fail:
        ticks.append(fail)
        labels.append("unsolved" if needs_ok else "none")
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.minorticks_off()
    ax.set_xlabel(f"{args.x_label}: {quantity}")
    ax.set_ylabel(f"{args.y_label}: {quantity}")
    if len(categories) > 1:
        handles = [Line2D([], [], ls="", marker=styles[c][1], markersize=4,
                          markerfacecolor=styles[c][0], markeredgecolor="white",
                          markeredgewidth=0.4, label=category_label(c, args))
                   for c in categories]
        if category_title(args):
            handles.insert(0, Line2D([], [], ls="", label=category_title(args) + ":"))
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  ncol=min(len(handles), 4), frameon=False, handletextpad=0.1,
                  columnspacing=1.0, borderaxespad=0.2)
    fig.savefig(out)
    plt.close(fig)

    ours = sum(1 for _, x, y in points if lower(x, y))
    alba = sum(1 for _, x, y in points if lower(y, x))
    return (f"{metric}: {len(points)} tasks; ours lower on {ours}, "
            f"compilation lower on {alba}")


def lower(a, b):
    return a is not None and (b is None or a < b)


def category(row, args):
    return row["domain"] if args.color_by == "domain" else int(row["k"])


def category_label(c, args):
    return f"$k={c}$" if args.color_by == "k" else str(c)


def category_title(args):
    return "lifted atoms" if args.color_by == "k" else None


# --------------------------------------------------------------------------
# Cactus
# --------------------------------------------------------------------------

def cactus(runs, args, out):
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, COLUMN_WIDTH * 0.72))
    lo = 0.1
    ends = []
    for approach, name in (("ours", args.x_label), ("alba", args.y_label)):
        times = sorted(max(float(r[approach]["wall_time"]), lo)
                       for r in runs.values() if solved(r[approach]))
        xs = [lo] + times + [args.time_limit]
        ys = [0] + list(range(1, len(times) + 1)) + [len(times)]
        color, style = APPROACH_STYLE[approach]
        ax.step(xs, ys, where="post", color=color, ls=style, lw=1.0, label=name)
        ends.append((len(times), name, color))
    ax.set_xscale("log")
    ax.set_xlim(lo, args.time_limit)
    ax.set_ylim(0, len(runs) * 1.02)
    ax.axhline(len(runs), color=GREY, lw=0.5, ls=":")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("solved tasks")
    ax.grid(True, which="major", color="0.9", lw=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(out)
    plt.close(fig)
    return "cactus: " + ", ".join(f"{name} {n}/{len(runs)}" for n, name, _ in ends)


# --------------------------------------------------------------------------
# Tables and summary
# --------------------------------------------------------------------------

def facets_agree(r):
    o, a = r["ours"], r["alba"]
    if not (solved(o) and solved(a)) or o["task_facets_hash"] == "":
        return False
    return (o["task_facets_hash"] == a["task_facets_hash"]
            or agree_up_to_parameter_order(o, a))


def agree_up_to_parameter_order(o, a):
    """Same facets once each action's parameters are put in the same order.

    The compilation may reorder the parameters of an action (pipesworld). Only
    one fixed permutation per action schema is accepted, for all its facets.
    """
    shift = int(a["horizon"]) - int(o["horizon"])
    if not all((HERE / row["run_dir"] / "run.log").exists() for row in (o, a)):
        return False  # runs/ is not in git: without the logs this cannot be checked
    by_action = []
    for row, steps in ((o, 0), (a, shift)):
        facets = task_facets((HERE / row["run_dir"] / "run.log").read_text(), steps)
        groups = defaultdict(set)
        for facet in facets or ():
            step, action, *arguments = facet.split(" ")
            if step == "init":
                groups[step].add((action, *arguments))
            else:
                groups[action].add((step, *arguments))
        by_action.append(groups)
    ours, alba = by_action
    if not ours or ours.keys() != alba.keys() or ours["init"] != alba["init"]:
        return False
    for action in ours.keys() - {"init"}:
        size = len(next(iter(ours[action])))
        if not any({(f[0], *(f[i] for i in order)) for f in alba[action]} == ours[action]
                   for order in permutations(range(1, size))):
            return False
    return True


def coverage_table(runs, args, out):
    by_domain = defaultdict(list)
    for r in runs.values():
        by_domain[r["ours"]["domain"]].append(r)

    def row(name, rs):
        ours = sum(solved(r["ours"]) for r in rs)
        alba = sum(solved(r["alba"]) for r in rs)
        both = sum(solved(r["ours"]) and solved(r["alba"]) for r in rs)
        same = sum(facets_agree(r) for r in rs)
        o, a = str(ours), str(alba)
        if ours > alba:
            o = rf"\textbf{{{o}}}"
        elif alba > ours:
            a = rf"\textbf{{{a}}}"
        return f"{name} & {len(rs)} & {o} & {a} & {same}/{both} \\\\"

    lines = [
        r"% Generated by report.py. Needs \usepackage{booktabs}.",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        rf"Domain & Tasks & {args.x_short} & {args.y_short} & Same facets \\",
        r"\midrule",
    ]
    lines += [row(d.replace("_", r"\_"), rs) for d, rs in sorted(by_domain.items())]
    lines += [r"\midrule", row("Total", list(runs.values())), r"\bottomrule",
              r"\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")


def summary(runs, notes, out):
    rs = list(runs.values())
    both = [r for r in rs if solved(r["ours"]) and solved(r["alba"])]
    lines = notes + [
        "",
        f"tasks: {len(rs)} in {len({r['ours']['domain'] for r in rs})} domains",
        f"solved: ours {sum(solved(r['ours']) for r in rs)}, "
        f"compilation {sum(solved(r['alba']) for r in rs)}, both {len(both)}",
        f"same facets (tasks solved by both): {sum(facets_agree(r) for r in both)}/{len(both)}",
    ]
    problems = []
    for name, r in sorted(runs.items()):
        for approach in ("ours", "alba"):
            if r[approach]["satisfiable"] == "no" and r[approach]["status"] != "error":
                problems.append(f"  no plan ({approach}, pipeline bug): {name}")
            if r[approach]["status"] == "error":
                problems.append(f"  error ({approach}): {name}  {r[approach]['run_dir']}")
        if r in both and not facets_agree(r):
            problems.append(f"  different facets: {name}  "
                            f"ours {r['ours']['task_facets']}, alba {r['alba']['task_facets']}")
    lines += ["", f"to check ({len(problems)}):"] + (problems or ["  none"])
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:len(notes) + 5]))
    print(f"to check: {len(problems)} (see {out})")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=HERE / "results.csv")
    parser.add_argument("--out-dir", type=Path,
                        help="default: plots/ next to the results file")
    parser.add_argument("--script", default="list-facets")
    parser.add_argument("--time-limit", type=float, default=300)
    parser.add_argument("--memory-limit", type=float, default=2048)
    parser.add_argument("--x-label", default="Lifted encoding (ours)")
    parser.add_argument("--y-label", default="Compilation")
    parser.add_argument("--x-short", default="Ours")
    parser.add_argument("--y-short", default="Compilation")
    parser.add_argument("--color-by", choices=["auto", "domain", "k"], default="auto",
                        help="auto: per domain up to 7 domains, else per k")
    parser.add_argument("--no-tex", action="store_true")
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = args.results.resolve().parent / "plots"

    setup_style(not args.no_tex)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = load(args.results, args.script)
    if args.color_by == "auto":
        domains = {r["ours"]["domain"] for r in runs.values()}
        args.color_by = "domain" if len(domains) <= len(STYLES) else "k"

    notes = [scatter(runs, m, args, args.out_dir / f"scatter-{m}.pdf") for m in METRICS]
    notes.append(cactus(runs, args, args.out_dir / "cactus.pdf"))
    coverage_table(runs, args, args.out_dir / "coverage.tex")
    summary(runs, [n for n in notes if n], args.out_dir / "summary.txt")


if __name__ == "__main__":
    main()
