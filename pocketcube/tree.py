import numpy as np

from .constants import MOVES
from .cube import inverse


def extract_parents(flow, nbr, source, tol=1e-6):
    """Return ``(parent, parent_move)`` arrays from an optimal flow.

    ``parent[j]`` is the tail of an arc into j with positive flow and ``parent_move[j]`` is
    the index (into MOVES) of the move on that arc; both are -1 for the source.
    """
    n, d = nbr.shape
    arcs = np.flatnonzero(flow > tol)
    heads = nbr.reshape(-1)[arcs]
    parent = np.full(n, -1, dtype=np.int64)
    parent_move = np.full(n, -1, dtype=np.int8)
    parent[heads] = arcs // d
    parent_move[heads] = arcs % d
    parent[source] = -1
    parent_move[source] = -1

    missing = np.flatnonzero(parent < 0)
    if len(missing) != 1 or missing[0] != source:
        raise RuntimeError(f"{len(missing) - 1} configurations received no flow")
    return parent, parent_move


def depths(parent, source):
    """Number of arcs from the source to each node, following parent pointers."""
    has_parent = parent >= 0
    safe_parent = np.where(has_parent, parent, source)
    depth = np.zeros(len(parent), dtype=np.int64)
    for _ in range(len(parent)):
        new_depth = np.where(has_parent, depth[safe_parent] + 1, 0)
        if np.array_equal(new_depth, depth):
            return depth
        depth = new_depth
    raise RuntimeError("parent pointers contain a cycle")


def distribution(dist):
    """Number of configurations at each distance 0, 1, ..., max(dist)."""
    return np.bincount(dist).tolist()


def trace_solution(index, parent, parent_move, source):
    """The moves that solve the configuration with the given index.

    The arc from parent[j] to j applies MOVES[parent_move[j]]; to go back from j to its
    parent we apply the inverse move.
    """
    moves = []
    while index != source:
        moves.append(inverse(MOVES[parent_move[index]]))
        index = parent[index]
        if len(moves) > len(parent):
            raise RuntimeError("parent pointers contain a cycle")
    return moves
