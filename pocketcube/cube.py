import numpy as np

from .constants import CLOCKWISE_MOVES, MOVES, SOLVED


def _invert(entries):
    """The counterclockwise move reverses every arrow and negates every twist."""
    return [(k2, k, (-t) % 3) for (k, k2, t) in entries]


MOVE_TABLE = {}
for _face, _entries in CLOCKWISE_MOVES.items():
    MOVE_TABLE[_face] = _entries
    MOVE_TABLE[_face + "'"] = _invert(_entries)


def inverse(move):
    """The move that undoes ``move``."""
    return move[:-1] if move.endswith("'") else move + "'"


# ---------------------------------------------------------------------------------------
# Applying moves
# ---------------------------------------------------------------------------------------


def apply_move_arrays(perm, twist, move):
    """Apply ``move`` to many configurations at once.

    ``perm[..., k]`` is the cubelet in slot C_k and ``twist[..., k]`` its twist. Returns new
    arrays; the inputs are not modified.
    """
    new_perm = perm.copy()
    new_twist = twist.copy()
    for k, k2, t in MOVE_TABLE[move]:
        new_perm[..., k2] = perm[..., k]
        new_twist[..., k2] = (twist[..., k] + t) % 3
    return new_perm, new_twist


def to_arrays(config):
    perm = np.array([c for c, _ in config], dtype=np.int8)
    twist = np.array([t for _, t in config], dtype=np.int8)
    return perm, twist


def from_arrays(perm, twist):
    return tuple((int(c), int(t)) for c, t in zip(perm, twist))


def apply_move(config, move):
    perm, twist = to_arrays(config)
    return from_arrays(*apply_move_arrays(perm, twist, move))


def apply_sequence(config, moves):
    for move in moves:
        config = apply_move(config, move)
    return config


def random_walk(rng, length):
    """``length`` random quarter turns from the solved cube, never turning the same face
    twice in a row (so no move immediately undoes the previous one)."""
    moves = []
    while len(moves) < length:
        move = MOVES[rng.integers(len(MOVES))]
        if moves and moves[-1][0] == move[0]:
            continue
        moves.append(move)
    return moves, apply_sequence(SOLVED, moves)
