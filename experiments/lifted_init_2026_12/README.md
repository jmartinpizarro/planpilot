# Lifted initial states: ASP encoding vs. compilation

Compares two ways of running PlanPilot on a task whose initial state is lifted
(some atoms have variables instead of objects):

- **ours**: `planpilot.py --lifted-init`, the ASP encoding in
  `encodings/lifted-initial-state.lp`;
- **alba**: the compilation of the lifted initial state into a PDDL task with
  `assign` / `apply-assignment-*` actions (`pddl_to_lifted` in the downward fork,
  by default `~/Desktop/downward`), then grounded `planpilot.py` on the result.

Both get the same plans: with the exact horizon, plan counts match task by task
(the compilation needs `H + #variables + #groups` steps for the `H` of ours).

## Steps

```bash
uv venv .venv && uv pip install --python .venv/bin/python matplotlib clingo
(cd ~/Desktop/downward && ./build.py)   # the driver runs the translator copy in builds/

.venv/bin/python experiments/lifted_init_2026_12/generate.py   # instances/
.venv/bin/python experiments/lifted_init_2026_12/run.py        # results.csv
.venv/bin/python experiments/lifted_init_2026_12/scatter.py    # plots/*.pdf
```

- `generate.py` lifts one argument of k = 1, 2, 3 fluent initial atoms of each
  base task (blocks, gripper, rovers) and writes both input formats. The horizon
  is the optimal plan length of the base task (FD, `seq-opt-lmcut`); the original
  objects stay candidates, so every task has a plan within it.
- `run.py` runs both approaches (default workload `scripts/list-facets.fasb`,
  300 s, 3 GiB, `--jobs 4`), one directory per run, and appends to `results.csv`:
  wall time, peak memory of the process tree, ground program size (clingo), and
  `satisfiable`, a check that the task has a plan; `no` means a bug in that
  approach's pipeline. The time of the compilation includes its translator.
  Reruns skip what is already in `results.csv`.
- `scatter.py` draws one single-column (AAAI/ICAPS) PDF per metric: log-log,
  ours on x, the compilation on y, diagonal and 10x guides, unsolved runs on a
  band beyond the limit. `--no-tex` without a LaTeX install, `--scale 2.1` for
  a full-width figure, `--x-label/--y-label` for the names in the paper.

barman is not included: the IPC tasks have no optimal plan within minutes (too
long a horizon for either approach), and `lifted-demo-1.pddl` is not solvable
without its `.lifted` file.
