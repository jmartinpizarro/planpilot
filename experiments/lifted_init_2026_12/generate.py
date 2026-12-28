#! /usr/bin/env python3
"""Generate lifted-initial-state benchmarks in both input formats.

For each base instance, k fluent atoms of the initial state get one argument
replaced by a fresh lifted variable. The variable's type is the type of that
predicate parameter, so the original object is always a candidate and the task
stays solvable within the base instance's optimal plan length.

Each generated task is written twice:

  ours/<name>.pddl + ours/<name>.lifted   PlanPilot --lifted-init
  alba/<name>.pddl                       ?vars directly in :init, for the
                                         compilation in the downward fork

and instances.json records, for each task, the files and both horizons:
PlanPilot uses H (optimal length of the base task); the compilation adds one
assign action per variable and one apply-assignment action per variable group,
so it needs H + 2k.
"""

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLANPILOT = HERE.parents[1]
BENCHMARKS = PLANPILOT / "benchmarks"
DEFAULT_DOWNWARD = Path.home() / "Desktop" / "downward"

# (benchmark folder, domain file, base problems)
BASE_INSTANCES = [
    ("blocks", "domain.pddl",
     [f"probBLOCKS-{n}-{i}.pddl" for n in (4, 5, 6, 7) for i in (0, 1, 2)]),
    ("gripper", "domain.pddl", ["prob01.pddl", "prob02.pddl", "prob03.pddl"]),
    ("rovers", "domain.pddl", ["p01.pddl", "p02.pddl", "p03.pddl"]),
    # barman is left out: the IPC tasks have no optimal plan within minutes
    # (too long a horizon for either ASP approach), and lifted-demo-1.pddl is
    # not solvable on its own, without its .lifted file.
]
NUM_LIFTED = (1, 2, 3)


# --------------------------------------------------------------------------
# Minimal PDDL reading
# --------------------------------------------------------------------------

def parse_sexp(text):
    text = re.sub(r";[^\n]*", "", text).lower()
    tokens = re.findall(r"\(|\)|[^\s()]+", text)
    stack = [[]]
    for token in tokens:
        if token == "(":
            stack.append([])
        elif token == ")":
            last = stack.pop()
            stack[-1].append(last)
        else:
            stack[-1].append(token)
    return stack[0][0]


def typed_list(items):
    """['a', 'b', '-', 't', 'c'] -> [('a', 't'), ('b', 't'), ('c', 'object')]"""
    result, pending = [], []
    i = 0
    while i < len(items):
        if items[i] == "-":
            result += [(name, items[i + 1]) for name in pending]
            pending = []
            i += 2
        else:
            pending.append(items[i])
            i += 1
    return result + [(name, "object") for name in pending]


def section(expr, key):
    for item in expr:
        if isinstance(item, list) and item and item[0] == key:
            return item[1:]
    return None


def read_domain(path):
    expr = parse_sexp(path.read_text())
    parents = {name: parent for name, parent in typed_list(section(expr, ":types") or [])}
    predicates = {p[0]: [t for _, t in typed_list(p[1:])]
                  for p in section(expr, ":predicates")}
    fluents = set()
    for item in expr:
        if isinstance(item, list) and item and item[0] == ":action":
            effect = item[item.index(":effect") + 1]
            fluents |= set(_atom_names(effect))
    return parents, predicates, fluents, section(expr, ":functions") is not None


def _atom_names(expr):
    if not isinstance(expr, list) or not expr:
        return
    if expr[0] in ("and", "not", "forall", "when", "increase"):
        for child in expr[1:]:
            yield from _atom_names(child)
    elif isinstance(expr[0], str):
        yield expr[0]


def is_subtype(type_, ancestor, parents):
    while type_ is not None:
        if type_ == ancestor:
            return True
        type_ = parents.get(type_)
    return ancestor == "object"


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------

def atom_str(atom):
    return "(" + " ".join(atom) + ")"


def problem_text(problem_expr, init_atoms, name, keep_numeric):
    """Rewrites a problem with the given (non-numeric) init and name."""
    lines = [f"(define (problem {name})"]
    for item in problem_expr[2:]:
        head = item[0]
        if head == ":init":
            lines.append(" (:init")
            if keep_numeric:
                lines += ["  " + to_text(a) for a in item[1:] if a[0] == "="]
            lines += ["  " + atom_str(a) for a in init_atoms]
            lines.append(" )")
        elif head == ":metric" and not keep_numeric:
            continue
        else:
            lines.append(" " + to_text(item))
    lines.append(")")
    return "\n".join(lines) + "\n"


def to_text(expr):
    if isinstance(expr, list):
        return "(" + " ".join(to_text(e) for e in expr) + ")"
    return expr


# --------------------------------------------------------------------------
# Optimal horizons
# --------------------------------------------------------------------------

def optimal_length(downward, domain, problem, time_limit):
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            [sys.executable, str(downward / "fast-downward.py"),
             "--overall-time-limit", f"{time_limit}s",
             "--alias", "seq-opt-lmcut", str(domain), str(problem)],
            cwd=tmp, capture_output=True, text=True)
    match = re.search(r"Plan length: (\d+) step", result.stdout)
    return int(match.group(1)) if match else None


# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE / "instances")
    parser.add_argument("--downward", type=Path, default=DEFAULT_DOWNWARD,
                        help="downward fork with the lifted compilation")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--opt-time-limit", type=int, default=120)
    args = parser.parse_args()

    (args.out / "ours").mkdir(parents=True, exist_ok=True)
    (args.out / "alba").mkdir(parents=True, exist_ok=True)
    horizons_file = args.out / "horizons.json"
    horizons = json.loads(horizons_file.read_text()) if horizons_file.exists() else {}

    instances = []
    for folder, domain_name, problems in BASE_INSTANCES:
        domain = BENCHMARKS / folder / domain_name
        parents, predicates, fluents, has_functions = read_domain(domain)
        for problem_name in problems:
            problem_path = BENCHMARKS / folder / problem_name
            problem_expr = parse_sexp(problem_path.read_text())
            objects = typed_list(section(problem_expr, ":objects") or [])
            init = [a for a in section(problem_expr, ":init") if a[0] != "="]
            base = f"{folder}:{problem_name}"

            # The base task, cleaned the same way as the generated ones, is
            # what the optimal horizon is computed on.
            if base not in horizons:
                with tempfile.NamedTemporaryFile("w", suffix=".pddl") as tmp:
                    tmp.write(problem_text(problem_expr, init, "base", has_functions))
                    tmp.flush()
                    horizons[base] = optimal_length(
                        args.downward, domain, tmp.name, args.opt_time_limit)
                horizons_file.write_text(json.dumps(horizons, indent=1))
                print(f"{base}: optimal length {horizons[base]}", flush=True)
            horizon = horizons[base]
            if horizon is None:
                print(f"{base}: no optimal plan within the limit, skipped")
                continue

            liftable = [i for i, a in enumerate(init)
                        if a[0] in fluents and len(a) > 1]
            for k in NUM_LIFTED:
                rng = random.Random(f"{args.seed}:{base}:{k}")
                chosen = sorted(rng.sample(liftable, k))
                lifted, ground = [], []
                for i, atom in enumerate(init):
                    if i not in chosen:
                        ground.append(atom)
                        continue
                    position = rng.randrange(1, len(atom))
                    variable = f"?lv{len(lifted) + 1}"
                    lifted_atom = list(atom)
                    lifted_atom[position] = variable
                    param_type = predicates[atom[0]][position - 1]
                    candidates = sum(is_subtype(t, param_type, parents)
                                     for _, t in objects)
                    lifted.append((lifted_atom, atom, param_type, candidates))

                stem = f"{folder}-{Path(problem_name).stem}-k{k}"
                ours_problem = args.out / "ours" / f"{stem}.pddl"
                ours_lifted = args.out / "ours" / f"{stem}.lifted"
                alba_problem = args.out / "alba" / f"{stem}.pddl"
                ours_problem.write_text(problem_text(problem_expr, ground, stem, False))
                ours_lifted.write_text(
                    f"(define (problem {stem}-init)\n"
                    f" (:domain {section(problem_expr, ':domain')[0]})\n (:init\n"
                    + "".join(f"  {atom_str(a)}\n" for a, *_ in lifted)
                    + "))\n")
                alba_problem.write_text(problem_text(
                    problem_expr, ground + [a for a, *_ in lifted], stem, False))

                instances.append({
                    "name": stem,
                    "domain": folder,
                    "base": base,
                    "k": k,
                    "domain_file": str(domain),
                    "ours_problem": str(ours_problem),
                    "ours_lifted": str(ours_lifted),
                    "alba_problem": str(alba_problem),
                    "horizon": horizon,
                    "alba_horizon": horizon + 2 * k,
                    "lifted_atoms": [{"atom": atom_str(a), "original": atom_str(o),
                                      "type": t, "candidates": c}
                                     for a, o, t, c in lifted],
                })

    (args.out / "instances.json").write_text(json.dumps(instances, indent=1))
    print(f"{len(instances)} instances written to {args.out}")


if __name__ == "__main__":
    main()
