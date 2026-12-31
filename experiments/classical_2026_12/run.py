#! /usr/bin/env python3
"""Run PlanPilot on the generated lifted-initial-state tasks with both approaches.

  ours   planpilot.py --lifted-init  (ASP encoding of the lifted initial state)
  alba   translator of the downward fork (compiles the lifted initial state
         into assign/apply-assignment actions), then grounded planpilot.py on
         the compiled task. Its time and memory include the compilation.

Every experiment writes to its own directory, results/YYYY-MM-DD_HH-MM-SS/:

  config.json    arguments and git commit of the code that was run
  results.csv    one row per run
  progress.log   the lines printed while running
  runs/          log of every run (not in git)

Runs already in results.csv are skipped, so --out with the directory of an
interrupted experiment resumes it. Every run has a wall-clock and an address-space
limit; peak memory is the maximum RSS over the whole process tree.
After a run, the size of the ground program in the run's .lp file is measured
with clingo (also when fasb did not finish, as long as the .lp was written).
"""

import argparse
import csv
import hashlib
import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLANPILOT = HERE.parents[1]
DEFAULT_DOWNWARD = Path.home() / "Desktop" / "downward"

FIELDS = [
    "name", "domain", "k", "approach", "script", "horizon", "status",
    "wall_time", "compile_time", "peak_memory_mib", "num_facets", "num_plans",
    "ground_atoms", "ground_rules", "satisfiable", "task_facets",
    "task_facets_hash", "run_dir",
]


def run_limited(cmd, cwd, log, time_left, memory_mib):
    """Runs cmd; returns (status, wall time, peak RSS in MiB)."""

    def limits():
        limit = memory_mib * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    cmd = [str(c) for c in cmd]
    start = time.monotonic()
    with open(log, "a") as out:
        out.write(f"$ {' '.join(map(str, cmd))}\n")
        out.flush()
        process = subprocess.Popen(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                                   preexec_fn=limits, start_new_session=True)
        status = None
        while True:
            pid, wait_status, usage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                break
            if time.monotonic() - start > time_left:
                os.killpg(process.pid, signal.SIGKILL)
                _, wait_status, usage = os.wait4(process.pid, 0)
                status = "timeout"
                break
            time.sleep(0.05)
    process.returncode = os.waitstatus_to_exitcode(wait_status)
    wall = time.monotonic() - start
    # On Linux ru_maxrss of a waited child covers its waited descendants.
    peak = usage.ru_maxrss / 1024
    if status is None:
        status = "ok" if process.returncode == 0 else "error"
    return status, wall, peak


def classify(status, log_text, peak, memory_mib):
    if status != "error":
        return status
    memory_markers = ("MemoryError", "memory allocation", "bad_alloc",
                      "std::bad_alloc", "Cannot allocate memory", "out of memory")
    if any(m in log_text for m in memory_markers) or peak > 0.9 * memory_mib:
        return "memout"
    return "error"


def ground_size(lp, horizon, timeout, memory_mib):
    """Ground program size, and whether it has any plan at all.

    Every generated task has a plan within its horizon (the original objects
    are candidates), so "no" here means a bug in that approach's pipeline.
    """
    if not lp.exists():
        return None, None, ""
    code = (
        "import clingo, sys\n"
        "ctl = clingo.Control(['-c', 'horizon=' + sys.argv[2], '--warn=none', '1'])\n"
        "ctl.load(sys.argv[1]); ctl.ground([('base', [])])\n"
        "with ctl.solve(async_=True) as h: h.cancel(); h.wait()\n"
        "s = ctl.statistics['problem']['lp']\n"
        "print(int(s['atoms']), int(s['rules']), flush=True)\n"
        "print('yes' if ctl.solve().satisfiable else 'no', flush=True)\n"
    )
    def limits():
        limit = memory_mib * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    try:
        out = subprocess.run([sys.executable, "-c", code, str(lp), str(horizon)],
                             capture_output=True, text=True, timeout=timeout,
                             preexec_fn=limits)
        stdout = out.stdout
    except subprocess.TimeoutExpired as e:
        stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
    lines = stdout.split("\n")
    try:
        atoms, rules = map(int, lines[0].split())
    except ValueError:
        return None, None, ""
    sat = lines[1] if len(lines) > 1 and lines[1] in ("yes", "no") else ""
    return atoms, rules, sat


FACET = re.compile(r'(occurs\(action\(\((.*?)\)\),(\d+)\)|assignment\(([^,]+),(.*?)\))(?= |$)')


def _plain(term):
    """constant("a") / "a" / a -> a"""
    return re.sub(r'constant\(("?)([^")]*)\1\)', r"\2", term).replace('"', "")


def task_facets(log_text, shift):
    """Facets in a representation both approaches share, or None.

    Facets on actions of the task are (action, time step), with the
    compilation's initialisation prefix (shift steps) taken off. The choice of
    initial state is (variable, object): our assignment/2 atoms, the
    compilation's assign actions. Its apply-assignment actions repeat that
    choice and are left out.
    """
    lines = log_text.split("\n")
    for i, line in enumerate(lines):
        if line.rstrip().endswith(":: ?") or line.rstrip().endswith("\x1b[0m ?"):
            break
    else:
        return None
    facets = set()
    for match in FACET.finditer(lines[i + 1] if i + 1 < len(lines) else ""):
        if match.group(2) is not None:
            args = [_plain(a) for a in re.findall(r'constant\("[^"]*"\)|"[^"]*"|[^,]+',
                                                 match.group(2))]
            step = int(match.group(3))
            if args[0] == "assign":  # assign ?v ?next ?type ?object
                facets.add(f"init {args[1]} {args[4]}")
            elif not args[0].startswith("apply-assignment"):
                facets.add(f"{step - shift} {' '.join(args)}")
        else:
            facets.add(f"init {_plain(match.group(4))} {_plain(match.group(5))}")
    return facets


def parse_fasb(log_text):
    facets = re.search(r"#\?\n(\d+)\n", log_text)
    plans = re.search(r"#!\n(\d+)\n", log_text)
    return (int(facets.group(1)) if facets else None,
            int(plans.group(1)) if plans else None)


def run(task, approach, script, args):
    run_dir = args.runs / script.stem / approach / task["name"]
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    log = run_dir / "run.log"
    planpilot = [sys.executable, str(PLANPILOT / "planpilot.py")]
    script_arg = ["--script", str(script.relative_to(PLANPILOT))]

    # Copies, so that each run (and the fork's lifted_* outputs) stays in its dir.
    domain = run_dir / "domain.pddl"
    shutil.copy(task["domain_file"], domain)

    compile_time = None
    if approach == "ours":
        horizon = task["horizon"]
        problem = run_dir / "problem.pddl"
        lifted = run_dir / "problem.lifted"
        shutil.copy(task["ours_problem"], problem)
        shutil.copy(task["ours_lifted"], lifted)
        cmd = planpilot + ["-d", domain, "-i", problem, "--lifted-init", lifted,
                           "--horizon", horizon, "--lp-name", "instance.lp"] + script_arg
        status, wall, peak = run_limited(cmd, run_dir, log, args.time_limit,
                                         args.memory_limit)
    else:
        horizon = task["alba_horizon"]
        problem = run_dir / "problem.pddl"
        shutil.copy(task["alba_problem"], problem)
        status, compile_time, peak = run_limited(
            [sys.executable, args.downward / "fast-downward.py", "--translate",
             domain, problem],
            run_dir, log, args.time_limit, args.memory_limit)
        wall = compile_time
        if status == "ok" and not (run_dir / "lifted_problem.pddl").exists():
            status = "error"
        if status == "ok":
            cmd = planpilot + ["-d", run_dir / "lifted_domain.pddl",
                               "-i", run_dir / "lifted_problem.pddl",
                               "--horizon", horizon, "--lp-name", "instance.lp"] + script_arg
            status, wall2, peak2 = run_limited(cmd, run_dir, log,
                                               args.time_limit - compile_time,
                                               args.memory_limit)
            wall += wall2
            peak = max(peak, peak2)

    log_text = log.read_text(errors="replace")
    status = classify(status, log_text, peak, args.memory_limit)
    if status == "ok" and "fasb return code: 0" not in log_text:
        status = classify("error", log_text, peak, args.memory_limit)
    facets, plans = parse_fasb(log_text)
    shift = task["alba_horizon"] - task["horizon"] if approach == "alba" else 0
    shared = task_facets(log_text, shift) if status == "ok" else None
    shared_hash = (hashlib.sha1("\n".join(sorted(shared)).encode()).hexdigest()[:16]
                   if shared is not None else "")
    atoms, rules, sat = ground_size(run_dir / "instance.lp", horizon,
                                    args.ground_time_limit, args.memory_limit)

    # The .lp files and translator outputs are large; keep only the log.
    if not args.keep_files:
        for f in run_dir.iterdir():
            if f.name != "run.log":
                f.unlink()

    row = {
        "name": task["name"], "domain": task["domain"], "k": task["k"],
        "approach": approach, "script": script.stem, "horizon": horizon,
        "status": status, "wall_time": f"{wall:.3f}",
        "compile_time": "" if compile_time is None else f"{compile_time:.3f}",
        "peak_memory_mib": f"{peak:.1f}",
        "num_facets": "" if facets is None else facets,
        "task_facets": "" if shared is None else len(shared),
        "task_facets_hash": shared_hash,
        "num_plans": "" if plans is None else plans,
        "ground_atoms": "" if atoms is None else atoms,
        "ground_rules": "" if rules is None else rules,
        "satisfiable": sat,
        "run_dir": os.path.relpath(run_dir, HERE),
    }
    flag = "  <-- NO PLAN: pipeline bug" if sat == "no" else ""
    say(args, f"{status:8s} {wall:8.2f}s {peak:8.1f}MiB  {approach:4s} {task['name']}{flag}")
    return row


def say(args, line):
    """Prints a line and keeps it in the experiment's progress.log."""
    print(line, flush=True)
    with open(args.out / "progress.log", "a") as f:
        f.write(line + "\n")


def write_config(args):
    """Records what is being run; one entry per start, so resuming adds one."""
    def git(*command):
        return subprocess.run(["git", "-C", str(PLANPILOT), *command],
                              capture_output=True, text=True).stdout.rstrip()

    path = args.out / "config.json"
    starts = json.loads(path.read_text()) if path.exists() else []
    starts.append({
        "started": datetime.now().isoformat(timespec="seconds"),
        "commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": git("status", "--porcelain", "--untracked-files=no").splitlines(),
        "arguments": {k: str(v) if isinstance(v, Path) else v
                      for k, v in vars(args).items() if k != "script"},
        "scripts": [str(s) for s in args.script or ["scripts/list-facets.fasb"]],
    })
    path.write_text(json.dumps(starts, indent=1) + "\n")


def inhibit_sleep():
    """Keeps the machine from suspending or hibernating while this script runs.

    A suspended machine freezes the runs and the wall clock keeps going, so
    runs would end as time-outs. systemd-inhibit holds the lock until this
    process exits (tail --pid), however it exits. No-op without systemd.
    """
    if not shutil.which("systemd-inhibit"):
        print("systemd-inhibit not found: the machine may suspend during the runs")
        return
    subprocess.Popen(
        ["systemd-inhibit", "--what=sleep:idle:handle-lid-switch",
         "--who=planpilot experiments", "--mode=block",
         f"--why=lifted-init experiment running (PID {os.getpid()})",
         "tail", f"--pid={os.getpid()}", "-f", "/dev/null"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instances", type=Path,
                        default=HERE / "instances" / "instances.json")
    parser.add_argument("--out", type=Path,
                        help="experiment directory; an existing one is resumed "
                             "(default: a new results/YYYY-MM-DD_HH-MM-SS)")
    parser.add_argument("--downward", type=Path, default=DEFAULT_DOWNWARD)
    parser.add_argument("--script", type=Path, action="append",
                        help="fasb script(s), relative to the PlanPilot root "
                             "(default: scripts/list-facets.fasb)")
    parser.add_argument("--approach", choices=["ours", "alba"], action="append")
    parser.add_argument("--time-limit", type=float, default=300, help="seconds")
    parser.add_argument("--memory-limit", type=int, default=2048, help="MiB")
    parser.add_argument("--ground-time-limit", type=float, default=120)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--filter", default="", help="regex on task names")
    parser.add_argument("--keep-files", action="store_true")
    parser.add_argument("--allow-sleep", action="store_true",
                        help="do not keep the machine awake during the runs")
    args = parser.parse_args()
    if args.out is None:
        args.out = HERE / "results" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    args.results = args.out / "results.csv"
    args.runs = args.out / "runs"
    write_config(args)
    if not args.allow_sleep:
        inhibit_sleep()

    scripts = [PLANPILOT / s for s in (args.script or ["scripts/list-facets.fasb"])]
    approaches = args.approach or ["ours", "alba"]
    tasks = [t for t in json.loads(args.instances.read_text())
             if re.search(args.filter, t["name"])]

    done = set()
    if args.results.exists():
        with open(args.results) as f:
            done = {(r["name"], r["approach"], r["script"]) for r in csv.DictReader(f)}
    else:
        with open(args.results, "w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()

    jobs = [(t, a, s) for s in scripts for t in tasks for a in approaches
            if (t["name"], a, s.stem) not in done]
    say(args, f"{args.out}: {len(jobs)} runs to do ({len(done)} already done)")

    with ThreadPoolExecutor(args.jobs) as pool:
        futures = {pool.submit(run, *job, args): job for job in jobs}
        for future in as_completed(futures):
            try:
                row = future.result()
            except Exception as e:  # noqa: BLE001 - not recorded, so a rerun retries it
                task, approach, _ = futures[future]
                say(args, f"FAILED   {approach:4s} {task['name']}: {e!r}")
                continue
            with open(args.results, "a", newline="") as f:
                csv.DictWriter(f, FIELDS).writerow(row)


if __name__ == "__main__":
    main()
