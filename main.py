import argparse

import numpy as np

from pocketcube.cache import SolveSummary, load_solution, save_solution
from pocketcube.constants import NUM_STATES, OUTPUT_DIR, SOLVED_INDEX
from pocketcube.cube import random_walk
from pocketcube.statespace import build_graph, config_index
from pocketcube.tree import extract_parents, trace_solution


DESCRIPTION = "Solve the pocket cube with the shortest-path-tree linear program."


def parse_args():
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument(
        "--integer",
        action="store_true",
        help="keep the integrality constraint (solve as an IP) for comparison",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-run the optimization even if a cached solution exists in output/",
    )
    parser.add_argument("--quiet", action="store_true", help="hide the Gurobi log")
    parser.add_argument("--seed", type=int, default=None, help="seed for the random scramble")
    return parser.parse_args()


def run_optimization(args, nbr):
    """Solve the flow program with Gurobi and cache the resulting tree in output/."""
    # imported here so --help works without Gurobi
    from pocketcube.lp_solver import solve_shortest_path_tree

    kind = "integer program" if args.integer else "linear program"
    print(f"Solving the shortest-path-tree {kind} with Gurobi ...")
    result = solve_shortest_path_tree(
        nbr,
        SOLVED_INDEX,
        integer=args.integer,
        verbose=not args.quiet,
    )
    parent, parent_move = extract_parents(result.flow, nbr, SOLVED_INDEX)
    summary = SolveSummary(
        integer=args.integer,
        num_states=NUM_STATES,
        objective=result.objective,
        build_seconds=result.build_seconds,
        solve_seconds=result.solve_seconds,
        iterations=result.iterations,
        nodes=result.nodes,
        max_fractionality=result.max_fractionality,
    )
    tree_path, summary_path = save_solution(parent, parent_move, summary)
    print(f"\nSaved the solution to {tree_path} and {summary_path}")
    return parent, parent_move, summary


def solve(args):
    """Load the shortest-path tree from output/, or build the graph and solve the LP."""
    cached = None if args.force else load_solution(args.integer, NUM_STATES)
    if cached is not None:
        parent, parent_move, summary = cached
        print(f"Loaded the cached solution from {OUTPUT_DIR} (solved {summary.solved_at}).")
        print("  Run with --force to solve again.")
    else:
        parent, parent_move, _ = run_optimization(args, build_graph())
    return parent, parent_move


def ask_scramble_length():
    while True:
        text = input("\nHow many moves for the random scramble? ").strip()
        if text.isdigit():
            return int(text)
        print("  Please enter a non-negative whole number.")


def main():
    args = parse_args()
    parent, parent_move = solve(args)
    length = ask_scramble_length()
    scramble, config = random_walk(np.random.default_rng(args.seed), length)
    solution = trace_solution(config_index(config), parent, parent_move, SOLVED_INDEX)
    print(f"\nRandom scramble ({len(scramble)} moves): {' '.join(scramble) or '-'}")
    print(f"Solution ({len(solution)} moves): {' '.join(solution) or '(already solved)'}")


if __name__ == "__main__":
    main()
