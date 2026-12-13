import argparse
import sys

from pocketcube.cache import load_solution
from pocketcube.constants import (
    EXPECTED_MAX_DISTANCE,
    EXPECTED_OBJECTIVE,
    LYU_DISTRIBUTION,
    NUM_STATES,
    OUTPUT_DIR,
    SOLVED_INDEX,
)
from pocketcube.tree import depths, distribution


def check(ok):
    return "ok" if ok else "MISMATCH"


def distribution_table(counts):
    total = sum(counts)
    rows = max(len(counts), len(LYU_DISTRIBUTION))
    lines = ["distance       count   percent    Lyu et al."]
    for d in range(rows):
        count = counts[d] if d < len(counts) else 0
        expected = LYU_DISTRIBUTION[d] if d < len(LYU_DISTRIBUTION) else 0
        mark = "ok" if count == expected else f"expected {expected:,}"
        lines.append(f"{d:>8}   {count:>9,}   {100 * count / total:>6.2f}%   {mark}")
    lines.append(f"{'total':>8}   {total:>9,}")
    return "\n".join(lines)


def report_solve(summary):
    print("Solve")
    print(f"  solved at                  {summary.solved_at}")
    print(f"  model build time           {summary.build_seconds:,.1f} s")
    print(f"  Gurobi solve time          {summary.solve_seconds:,.1f} s")
    print(f"  simplex/barrier iterations {summary.iterations:,.0f}")
    if summary.integer:
        print(f"  branch-and-bound nodes     {summary.nodes:,.0f}")
    print(
        f"  optimal objective          {summary.objective:,.0f}"
        f"   expected {EXPECTED_OBJECTIVE:,}   {check(round(summary.objective) == EXPECTED_OBJECTIVE)}"
    )
    print(
        f"  largest |x - round(x)|     {summary.max_fractionality:.2e}"
        f"   (0 means the LP solution is integral)"
    )


def report_tree(parent, dist):
    reached = 1 + int((parent >= 0).sum())  # the root plus every configuration with a parent
    print("\nShortest-path tree")
    print(
        f"  configurations reached     {reached:,} of {NUM_STATES:,}"
        f"   {check(reached == NUM_STATES)}"
    )
    print(
        f"  sum of tree distances      {int(dist.sum()):,}"
        f"   {check(int(dist.sum()) == EXPECTED_OBJECTIVE)}"
    )
    print(
        f"  largest distance           {int(dist.max())} moves"
        f"   expected {EXPECTED_MAX_DISTANCE}"
        f"   {check(int(dist.max()) == EXPECTED_MAX_DISTANCE)}"
    )
    print("\nTree distance distribution vs. Lyu et al. Table 1")
    print(distribution_table(distribution(dist)))


def main():
    parser = argparse.ArgumentParser(
        description="Compare the saved solve results in output/ with Lyu et al. (2022)."
    )
    parser.add_argument(
        "--integer", action="store_true", help="report the integer-program run instead"
    )
    args = parser.parse_args()

    flag = " --integer" if args.integer else ""
    cached = load_solution(args.integer, NUM_STATES)
    if cached is None:
        sys.exit(f"No solution in {OUTPUT_DIR}. Run `python main.py{flag}` first.")
    parent, _, summary = cached

    report_solve(summary)
    report_tree(parent, depths(parent, SOLVED_INDEX))


if __name__ == "__main__":
    main()
