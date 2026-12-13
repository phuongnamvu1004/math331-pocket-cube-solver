import itertools
import math
import time

import numpy as np

from .constants import MOVES, NUM_PERMS, NUM_SLOTS, NUM_STATES, NUM_TWISTS
from .cube import apply_move_arrays, from_arrays, to_arrays

_FACT = [math.factorial(i) for i in range(8)]


def permutation_rank(perm):
    """Lexicographic rank of the cubelets in slots C_1..C_7 (works on arrays of rows)."""
    a = np.asarray(perm)[..., 1:].astype(np.int64)
    rank = np.zeros(a.shape[:-1], dtype=np.int64)
    for p in range(7):
        smaller_later = (a[..., p + 1 :] < a[..., p : p + 1]).sum(axis=-1)
        rank += smaller_later * _FACT[6 - p]
    return rank


def twist_code(twist):
    """theta_1..theta_6 read as a base-3 number (works on arrays of rows)."""
    t = np.asarray(twist)[..., 1:7].astype(np.int64)
    code = np.zeros(t.shape[:-1], dtype=np.int64)
    for k in range(6):
        code = code * 3 + t[..., k]
    return code


def state_index(perm, twist):
    return permutation_rank(perm) * NUM_TWISTS + twist_code(twist)


def config_index(config):
    perm, twist = to_arrays(config)
    return int(state_index(perm, twist))


def all_states():
    """Every reachable configuration, as arrays ``perm`` and ``twist`` of shape (n, 8).

    Row i is the configuration with index i.
    """
    # itertools.permutations of a sorted list is in lexicographic order, so position = rank.
    perms = np.array(list(itertools.permutations(range(1, NUM_SLOTS))), dtype=np.int8)
    twists6 = np.array(list(itertools.product(range(3), repeat=6)), dtype=np.int8)

    perm = np.zeros((NUM_STATES, NUM_SLOTS), dtype=np.int8)
    twist = np.zeros((NUM_STATES, NUM_SLOTS), dtype=np.int8)
    perm[:, 1:] = np.repeat(perms, NUM_TWISTS, axis=0)
    twist[:, 1:7] = np.tile(twists6, (NUM_PERMS, 1))
    twist[:, 7] = (-twist[:, 1:7].astype(np.int64).sum(axis=1)) % 3
    return perm, twist


def decode_index(index, perm=None, twist=None):
    """The configuration with the given index."""
    if perm is not None:
        return from_arrays(perm[index], twist[index])
    rank, code = divmod(int(index), NUM_TWISTS)
    remaining = list(range(1, NUM_SLOTS))
    cubelets = [0]
    for p in range(7):
        digit, rank = divmod(rank, _FACT[6 - p])
        cubelets.append(remaining.pop(digit))
    thetas = []
    for k in range(6):
        thetas.append(code // 3 ** (5 - k) % 3)
    theta = [0] + thetas + [(-sum(thetas)) % 3]
    return tuple(zip(cubelets, theta))


def neighbor_table(perm, twist):
    """``nbr[i, m]`` is the index of the configuration reached from i by move MOVES[m].

    Each row gives the six arcs leaving configuration i; arc i * 6 + m goes from i to
    nbr[i, m].
    """
    nbr = np.empty((perm.shape[0], len(MOVES)), dtype=np.int32)
    for m, move in enumerate(MOVES):
        new_perm, new_twist = apply_move_arrays(perm, twist, move)
        nbr[:, m] = state_index(new_perm, new_twist)
    return nbr


def build_state_graph():
    """Return ``(perm, twist, nbr)`` for the full state graph."""
    perm, twist = all_states()
    nbr = neighbor_table(perm, twist)
    return perm, twist, nbr


def build_graph():
    """``build_state_graph`` with a progress message; returns only the neighbor table."""
    print("Building the state graph ...")
    start = time.perf_counter()
    _, _, nbr = build_state_graph()
    print(
        f"  {NUM_STATES:,} configurations, {nbr.size:,} arcs "
        f"({time.perf_counter() - start:.1f} s)\n"
    )
    return nbr
