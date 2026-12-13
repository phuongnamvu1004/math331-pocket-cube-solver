# Pocket cube solver: shortest-path-tree LP with Gurobi

Solves every pocket cube configuration at once with the minimum-cost flow linear program of
Lyu et al. (2022), then answers scrambles by following the optimal shortest-path tree.

## Setup

Install the required packages (Python 3.10 or later is recommended):

```bash
pip install -r requirements.txt
```

You need a full Gurobi license (the academic license is fine).

**Memory:** Use a machine with at least 8 GB of RAM. 16 GB is comfortable.

## Run

```bash
python main.py               # solve the LP (or load it), then scramble and solve
python selftest.py           # check the move table, indexing and the saved tree (after main.py)
python analytics.py          # compare the saved results with Lyu et al. (2022)
python main.py --integer     # keep the integrality constraint, to compare with the LP
python analytics.py --integer
python main.py --force       # solve again even if a solution is saved
python main.py --seed 7      # reproducible scramble
```

Results are saved to `output/` (git-ignored); with `--integer` the files start with
`ip_` instead of `lp_`:

| File | Contents |
|---|---|
| `output/lp_tree.npz` | the shortest-path tree (`parent`, `parent_move` for every configuration) |
| `output/lp_summary.json` | solve statistics: objective, times, iterations, fractionality |

`main.py` writes the tree and summary; later runs load them and skip the solve. `analytics.py` only reads the files, so it never needs Gurobi.

The first solve takes a few minutes for the default (continuous) model, for my machine it takes less than 2 minutes. However, when using the integer programming (IP) model (with the `--integer` flag), be mindful that the solve time increases significantly. `main.py` then asks how many moves the scramble should have and prints a random scramble of that length together with an optimal solution:

```
How many moves for the random scramble? 11

Random scramble (11 moves): B' D' B D' B R' B' R D B R
Solution (9 moves): R' B' B' D R' B' R D B
```

Apply the scramble to a solved cube, then the solution, to check it. Hold the cube with **red up, blue front, white right**, the convention described in the paper, so the red-yellow-blue cubelet is in the up-left-front corner. Only `R`, `D`, `B` and their inverses (quarter turns) are used.

## What `analytics.py` should show

* optimal objective **39,190,008** (the sum of all distances, from Lyu et al.'s Table 1)
* largest |x - round(x)| of **0** (the LP solution is integral without branching)
* largest distance **14** moves
* every one of the **3,674,160** configurations reached by the tree (the LP is feasible only
  if all of them are reachable from the solved state)
