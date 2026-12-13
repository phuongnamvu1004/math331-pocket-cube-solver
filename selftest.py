import itertools
import sys

import numpy as np

from pocketcube.cache import load_solution
from pocketcube.constants import (
    MOVES,
    NUM_STATES,
    OUTPUT_DIR,
    SOLVED,
    SOLVED_INDEX,
)
from pocketcube.cube import apply_sequence, inverse, random_walk
from pocketcube.statespace import (
    all_states,
    build_state_graph,
    config_index,
    decode_index,
    permutation_rank,
)
from pocketcube.tree import trace_solution


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        raise SystemExit(1)


def test_moves():
    print("Moves")
    for move in MOVES:
        check(apply_sequence(SOLVED, [move] * 4) == SOLVED, f"{move} four times is the identity")
        check(
            apply_sequence(SOLVED, [move, inverse(move)]) == SOLVED,
            f"{move} then {inverse(move)} is the identity",
        )
    # Table 2 of Lyu et al.: the configurations at distance 1 and 2.
    check(
        apply_sequence(SOLVED, ["D'"])
        == ((0, 0), (1, 0), (2, 0), (3, 0), (5, 0), (6, 0), (7, 0), (4, 0)),
        "D' matches Lyu et al.'s distance-1 configuration",
    )
    check(
        apply_sequence(SOLVED, ["D'", "D'"])
        == ((0, 0), (1, 0), (2, 0), (3, 0), (6, 0), (7, 0), (4, 0), (5, 0)),
        "D' D' matches Lyu et al.'s distance-2 configuration",
    )
    # A scramble checked by hand on a physical cube.
    scramble = ["R", "D'", "B", "R'", "D", "B'", "R", "D", "B", "R'", "D'"]
    check(
        apply_sequence(SOLVED, scramble)
        == ((0, 0), (4, 1), (1, 1), (7, 0), (6, 2), (3, 2), (2, 2), (5, 1)),
        "an 11-move scramble gives the expected configuration",
    )


def test_indexing():
    print("Indexing")
    perms = list(itertools.permutations(range(1, 8)))
    ranks = permutation_rank(np.array([[0, *p] for p in perms]))
    check(np.array_equal(ranks, np.arange(len(perms))), "permutation rank = lexicographic position")
    check(config_index(SOLVED) == SOLVED_INDEX, "solved configuration has index 0")
    rng = np.random.default_rng(0)
    indices = rng.integers(NUM_STATES, size=2000)
    ok = all(config_index(decode_index(int(i))) == i for i in indices)
    check(ok, "index and decode are inverse on 2,000 random indices")
    perm, twist = all_states()
    check(perm.shape[0] == NUM_STATES == 3_674_160, "7! * 3^6 = 3,674,160 configurations")
    check(bool(np.all(twist.astype(int).sum(axis=1) % 3 == 0)), "every twist sum is 0 mod 3")
    check(
        decode_index(123_456, perm, twist) == decode_index(123_456),
        "row i of all_states() is the configuration with index i",
    )


def test_state_graph():
    print("State graph")
    perm, twist, nbr = build_state_graph()
    check(int(nbr.min()) >= 0 and int(nbr.max()) < NUM_STATES, "every move stays inside V")
    rows = np.arange(NUM_STATES)[:, None]
    check(not bool(np.any(nbr == rows)), "no move leaves a configuration unchanged")
    sorted_nbr = np.sort(nbr, axis=1)
    check(
        not bool(np.any(sorted_nbr[:, 1:] == sorted_nbr[:, :-1])),
        "the six moves lead to six different configurations",
    )
    inverse_col = [MOVES.index(inverse(m)) for m in MOVES]
    back = nbr[nbr, inverse_col]
    check(bool(np.all(back == rows)), "every arc has a reverse arc (the graph is symmetric)")
    return nbr


# ---------------------------------------------------------------------------------------
# The saved shortest-path tree in output/ (run main.py first)
# ---------------------------------------------------------------------------------------


def load_tree():
    cached = load_solution(False, NUM_STATES)
    if cached is None:
        sys.exit(f"No solution in {OUTPUT_DIR}. Run `python main.py` first.")
    parent, parent_move, _ = cached
    return parent, parent_move


def test_tree(parent, parent_move, nbr):
    print("Saved tree")
    nonroot = np.flatnonzero(parent >= 0)
    check(
        len(nonroot) == NUM_STATES - 1 and parent[SOLVED_INDEX] == -1,
        "every configuration except the solved one has a parent",
    )
    check(
        bool(np.all(nbr[parent[nonroot], parent_move[nonroot]] == nonroot)),
        "parent_move leads from the parent to the child",
    )


def test_trace_random(parent, parent_move):
    print("Tracing solutions")
    rng = np.random.default_rng(1)
    indices = rng.integers(NUM_STATES, size=500)
    ok = all(
        apply_sequence(decode_index(int(i)), trace_solution(i, parent, parent_move, SOLVED_INDEX))
        == SOLVED
        for i in indices
    )
    check(ok, "500 random configurations are solved")


def test_trace_scramble(parent, parent_move):
    _, config = random_walk(np.random.default_rng(2), 11)
    moves = trace_solution(config_index(config), parent, parent_move, SOLVED_INDEX)
    check(apply_sequence(config, moves) == SOLVED, "an 11-move random scramble is solved")


if __name__ == "__main__":
    parent, parent_move = load_tree()
    test_moves()
    test_indexing()
    nbr = test_state_graph()
    test_tree(parent, parent_move, nbr)
    test_trace_random(parent, parent_move)
    test_trace_scramble(parent, parent_move)
    print("\nAll checks passed.")
