#! /usr/bin/env python3
"""Generate lifted-initial-state tasks from the classical-domains collection.

Domain selection
  Variants of one domain (opt/sat, IPC year, -strips/-adl, ...) are grouped and
  one variant is used: the first one, in the order opt (oldest IPC first),
  plain, sat, whose requirements are supported by both approaches (STRIPS,
  typing, equality, negative preconditions, action costs). Conditional effects,
  quantifiers, disjunctions and derived predicates are left out: the
  compilation does not write them back to PDDL.

Base tasks
  Problems are tried smallest file first; a problem is kept when FD
  (seq-opt-lmcut) finds an optimal plan of at most --max-horizon steps within
  --opt-time-limit. At most --per-domain problems are kept per domain. Action
  costs are removed (PlanPilot counts sequential plans, i.e. unit costs), so
  the domain is rewritten without them.

Lifted tasks
  For each base task and k in 1..3, k fluent initial atoms get one argument
  replaced by a fresh variable, typed by that predicate parameter. The original
  objects stay candidates, so every task has a plan within the optimal length H
  of its base task. Both input formats are written:

    ours/<name>.pddl + ours/<name>.lifted   planpilot.py --lifted-init, horizon H
    alba/<name>.pddl                       ?vars in :init, for the compilation
                                           of the downward fork, horizon H + 2k

instances.json lists the tasks; selection.json records, per domain group, the
variant used and why problems or groups were skipped.
"""

import argparse
import ast
import json
import random
import re
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CLASSICAL = Path.home() / "Desktop" / "classical-domains" / "classical"
DEFAULT_DOWNWARD = Path.home() / "Desktop" / "downward"

SUPPORTED = {":strips", ":typing", ":equality", ":negative-preconditions",
             ":action-costs"}
UNSUPPORTED_SYNTAX = ("forall", "exists", "when", "or", "imply", ":derived")
NUM_LIFTED = (1, 2, 3)


# --------------------------------------------------------------------------
# Minimal PDDL reading and writing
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


def to_text(expr, indent=""):
    if not isinstance(expr, list):
        return expr
    return "(" + " ".join(to_text(e) for e in expr) + ")"


def typed_list(items):
    """['a', 'b', '-', 't', 'c'] -> [('a', 't'), ('b', 't'), ('c', 'object')]"""
    result, pending = [], []
    i = 0
    while i < len(items):
        if items[i] == "-":
            type_ = items[i + 1]
            if isinstance(type_, list):  # (either ...): not supported
                raise ValueError("either types")
            result += [(name, type_) for name in pending]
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


def symbols(expr):
    if isinstance(expr, list):
        for e in expr:
            yield from symbols(e)
    else:
        yield expr


def strip_costs(expr):
    """Removes (increase ...) effects from an expression tree."""
    if not isinstance(expr, list):
        return expr
    return [strip_costs(e) for e in expr
            if not (isinstance(e, list) and e and e[0] in ("increase", "decrease"))]


class Domain:
    def __init__(self, path):
        expr = parse_sexp(path.read_text())
        self.name = section(expr, "domain")[0]
        requirements = section(expr, ":requirements")
        self.requirements = set(requirements) if requirements else {":strips"}
        actions = [item for item in expr
                   if isinstance(item, list) and item and item[0] == ":action"]
        used = set(symbols(actions))
        self.unsupported = sorted(self.requirements - SUPPORTED)
        self.unsupported += [s for s in UNSUPPORTED_SYNTAX if s in used]
        if any(isinstance(i, list) and i and i[0] in (":derived", ":axiom")
               for i in expr):
            self.unsupported.append(":derived")
        self.parents = dict(typed_list(section(expr, ":types") or []))
        self.predicates = {p[0]: [t for _, t in typed_list(p[1:])]
                           for p in section(expr, ":predicates")}
        self.fluents = set()
        for action in actions:
            self.fluents |= set(_atom_names(action[action.index(":effect") + 1]))
        # Unit-cost copy: no :functions, no increase effects, no :action-costs.
        rewritten = []
        for item in expr:
            if isinstance(item, list) and item and item[0] == ":functions":
                continue
            if isinstance(item, list) and item and item[0] == ":requirements":
                item = [r for r in item if r != ":action-costs"]
            if isinstance(item, list) and item and item[0] == ":action":
                item = strip_costs(item)
            rewritten.append(item)
        self.unit_cost_text = "\n".join(
            [f"(define (domain {self.name})"]
            + [" " + to_text(i) for i in rewritten[2:]]) + "\n)\n"

    def is_subtype(self, type_, ancestor):
        # Some domains (tidybot) declare object as its own supertype.
        seen = set()
        while type_ is not None and type_ not in seen:
            if type_ == ancestor:
                return True
            seen.add(type_)
            type_ = self.parents.get(type_)
        return ancestor == "object"


def _atom_names(expr):
    if not isinstance(expr, list) or not expr:
        return
    if expr[0] in ("and", "not"):
        for child in expr[1:]:
            yield from _atom_names(child)
    elif isinstance(expr[0], str) and expr[0] not in ("increase", "decrease"):
        yield expr[0]


def problem_text(problem_expr, init_atoms, name):
    """The problem with the given init (no numeric fluents) and no metric."""
    lines = [f"(define (problem {name})"]
    for item in problem_expr[2:]:
        if item[0] == ":init":
            lines.append(" (:init")
            lines += ["  " + to_text(a) for a in init_atoms]
            lines.append(" )")
        elif item[0] != ":metric":
            lines.append(" " + to_text(item))
    lines.append(")")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------

def group_name(variant):
    name = re.sub(r"-(opt|sat)\d\d", "", variant)
    name = re.sub(r"-(strips|adl|full|fulladl|simpleadl|split|00|02|06|08|98|3op)\b",
                  "", name)
    return name


def variant_order(variant):
    match = re.search(r"-(opt|sat)(\d\d)", variant)
    kind = {"opt": 0, "sat": 2}[match.group(1)] if match else 1
    year = int(match.group(2)) if match else 0
    return (kind, year, variant)


def read_api(directory):
    tree = ast.parse((directory / "api.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "domains":
            return ast.literal_eval(node.value)
    return []


def optimal_length(downward, domain_text, problem_text_, time_limit):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "domain.pddl").write_text(domain_text)
        (tmp / "problem.pddl").write_text(problem_text_)
        try:
            result = subprocess.run(
                [sys.executable, str(downward / "fast-downward.py"),
                 "--overall-time-limit", f"{time_limit}s",
                 "--overall-memory-limit", "2G",
                 "--alias", "seq-opt-lmcut", "domain.pddl", "problem.pddl"],
                cwd=tmp, capture_output=True, text=True, timeout=time_limit + 30)
        except subprocess.TimeoutExpired:
            return None
    match = re.search(r"Plan length: (\d+) step", result.stdout)
    return int(match.group(1)) if match else None


CACHE_LOCK = threading.Lock()


def cached_optimal_length(args, domain_text, problem_text_, key):
    """optimal_length, cached in horizons.json (also failures, with the limit)."""
    with CACHE_LOCK:
        cached = args.cache.get(key)
    if cached is not None and (cached["length"] is not None
                               or cached["time_limit"] >= args.opt_time_limit):
        return cached["length"]
    length = optimal_length(args.downward, domain_text, problem_text_,
                            args.opt_time_limit)
    with CACHE_LOCK:
        args.cache[key] = {"length": length, "time_limit": args.opt_time_limit}
        args.cache_file.write_text(json.dumps(args.cache, indent=1, sort_keys=True))
    return length


def select_group(group, variants, args, log):
    """Base tasks of one domain group: [(variant, domain, problem path, H)]."""
    record = {"variants": variants, "used": None, "skipped": {}}
    for variant in sorted(variants, key=variant_order):
        directory = args.classical / variant
        # Some api.py files list problems that are not in the repository.
        pairs = [(args.classical / d, args.classical / p)
                 for entry in read_api(directory) for d, p in entry["problems"]
                 if (args.classical / d).exists() and (args.classical / p).exists()]
        pairs = list(dict.fromkeys(pairs))  # satellite lists a problem twice
        if not pairs:
            record["skipped"][variant] = "no problems"
            continue
        try:
            domain = Domain(pairs[0][0])
        except (ValueError, TypeError, IndexError) as e:
            record["skipped"][variant] = f"domain not readable: {e}"
            continue
        if domain.unsupported:
            record["skipped"][variant] = "unsupported: " + " ".join(domain.unsupported)
            continue

        bases, tried = [], {}
        for domain_path, problem_path in sorted(pairs, key=lambda p: p[1].stat().st_size):
            if len(bases) == args.per_domain or len(tried) == args.max_tries:
                break
            try:
                if domain_path != pairs[0][0]:
                    domain = Domain(domain_path)
                    if domain.unsupported:
                        continue
                problem_expr = parse_sexp(problem_path.read_text())
                init = [a for a in section(problem_expr, ":init") if a[0] != "="]
                base_text = problem_text(problem_expr, init, "base")
            except (ValueError, TypeError, IndexError) as e:
                tried[problem_path.name] = f"not readable: {e}"
                continue
            horizon = cached_optimal_length(args, domain.unit_cost_text, base_text,
                                            f"{variant}/{problem_path.name}")
            if horizon is None:
                tried[problem_path.name] = "no optimal plan within the limit"
            elif horizon == 0 or horizon > args.max_horizon:
                tried[problem_path.name] = f"optimal length {horizon}"
            else:
                tried[problem_path.name] = f"used, H = {horizon}"
                bases.append((variant, domain, problem_path, problem_expr, init, horizon))
        if bases:
            record["used"] = variant
            record["problems"] = tried
            log(f"{group:22s} {variant:28s} {len(bases)} base tasks")
            return bases, record
        record["skipped"][variant] = {"problems": tried}
    log(f"{group:22s} -- no usable variant")
    return [], record


def safe_select_group(group, variants, args):
    """select_group; an unexpected error only drops that group."""
    try:
        return select_group(group, variants, args, lambda m: print(m, flush=True))
    except Exception as e:  # noqa: BLE001 - recorded in selection.json
        print(f"{group:22s} -- error: {e!r}", flush=True)
        return [], {"variants": variants, "used": None, "error": repr(e)}


def lift(base, k, seed, out):
    variant, domain, problem_path, problem_expr, init, horizon = base
    objects = typed_list(section(problem_expr, ":objects") or [])
    liftable = [i for i, a in enumerate(init) if a[0] in domain.fluents and len(a) > 1]
    if len(liftable) < k:
        return None
    rng = random.Random(f"{seed}:{variant}:{problem_path.name}:{k}")
    chosen = set(rng.sample(liftable, k))
    lifted, ground = [], []
    for i, atom in enumerate(init):
        if i not in chosen:
            ground.append(atom)
            continue
        position = rng.randrange(1, len(atom))
        lifted_atom = list(atom)
        lifted_atom[position] = f"?lv{len(lifted) + 1}"
        param_type = domain.predicates[atom[0]][position - 1]
        candidates = sum(domain.is_subtype(t, param_type) for _, t in objects)
        lifted.append((lifted_atom, atom, param_type, candidates))

    stem = f"{variant}-{problem_path.stem}-k{k}"
    domain_file = out / "domains" / f"{variant}-{problem_path.stem}.pddl"
    domain_file.write_text(domain.unit_cost_text)
    ours_problem = out / "ours" / f"{stem}.pddl"
    ours_lifted = out / "ours" / f"{stem}.lifted"
    alba_problem = out / "alba" / f"{stem}.pddl"
    ours_problem.write_text(problem_text(problem_expr, ground, stem))
    ours_lifted.write_text(
        f"(define (problem {stem}-init)\n (:domain {domain.name})\n (:init\n"
        + "".join(f"  {to_text(a)}\n" for a, *_ in lifted) + "))\n")
    alba_problem.write_text(problem_text(
        problem_expr, ground + [a for a, *_ in lifted], stem))
    return {
        "name": stem, "domain": group_name(variant), "variant": variant,
        "base": f"{variant}:{problem_path.name}", "k": k,
        "domain_file": str(domain_file), "ours_problem": str(ours_problem),
        "ours_lifted": str(ours_lifted), "alba_problem": str(alba_problem),
        "horizon": horizon, "alba_horizon": horizon + 2 * k,
        "lifted_atoms": [{"atom": to_text(a), "original": to_text(o),
                          "type": t, "candidates": c} for a, o, t, c in lifted],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classical", type=Path, default=DEFAULT_CLASSICAL)
    parser.add_argument("--downward", type=Path, default=DEFAULT_DOWNWARD)
    parser.add_argument("--out", type=Path, default=HERE / "instances")
    parser.add_argument("--per-domain", type=int, default=3)
    parser.add_argument("--max-tries", type=int, default=8,
                        help="problems tried per variant")
    parser.add_argument("--max-horizon", type=int, default=40)
    parser.add_argument("--opt-time-limit", type=int, default=60)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    for sub in ("ours", "alba", "domains"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    args.cache_file = args.out / "horizons.json"
    args.cache = (json.loads(args.cache_file.read_text())
                  if args.cache_file.exists() else {})

    groups = {}
    for directory in sorted(args.classical.iterdir()):
        if (directory / "api.py").exists():
            groups.setdefault(group_name(directory.name), []).append(directory.name)

    with ThreadPoolExecutor(args.jobs) as pool:
        results = dict(zip(groups, pool.map(
            lambda g: safe_select_group(g, groups[g], args),
            groups)))

    instances = []
    for group, (bases, _) in results.items():
        for base in bases:
            for k in NUM_LIFTED:
                task = lift(base, k, args.seed, args.out)
                if task:
                    instances.append(task)

    (args.out / "instances.json").write_text(json.dumps(instances, indent=1))
    (args.out / "selection.json").write_text(
        json.dumps({g: r for g, (_, r) in results.items()}, indent=1))
    used = sum(1 for bases, _ in results.values() if bases)
    print(f"{used} of {len(groups)} domain groups used, "
          f"{len(instances)} tasks written to {args.out}")


if __name__ == "__main__":
    main()
