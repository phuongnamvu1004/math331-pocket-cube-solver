import math
from pathlib import Path

# ---------------------------------------------------------------------------------------
# The cube
# ---------------------------------------------------------------------------------------

NUM_SLOTS = 8
SOLVED = tuple((k, 0) for k in range(NUM_SLOTS))

# Table 2: for each clockwise move, the entries (k, k', t) mean that the cubelet
# in slot C_k moves to slot C_k' and its twist increases by t modulo 3.
CLOCKWISE_MOVES = {
    "R": [(1, 2, 2), (2, 6, 1), (6, 5, 2), (5, 1, 1)],
    "D": [(4, 5, 0), (5, 6, 0), (6, 7, 0), (7, 4, 0)],
    "B": [(2, 3, 2), (3, 7, 1), (7, 6, 2), (6, 2, 1)],
}

# The order of the six moves fixes the arc numbering: arc i * 6 + m leaves configuration i
# by move MOVES[m].
MOVES = ["R", "R'", "D", "D'", "B", "B'"]

# ---------------------------------------------------------------------------------------
# The state space
# ---------------------------------------------------------------------------------------

NUM_PERMS = math.factorial(7)  # 5,040
NUM_TWISTS = 3**6  # 729
NUM_STATES = NUM_PERMS * NUM_TWISTS  # 3,674,160
SOLVED_INDEX = 0

# ---------------------------------------------------------------------------------------
# Reference results: Table 1 of Lyu et al. (2022)
# ---------------------------------------------------------------------------------------

# Number of configurations at each distance 0..14 (quarter-turn metric).
LYU_DISTRIBUTION = [
    1,
    6,
    27,
    120,
    534,
    2256,
    8969,
    33058,
    114149,
    360508,
    930588,
    1350852,
    782536,
    90280,
    276,
]
EXPECTED_OBJECTIVE = sum(d * count for d, count in enumerate(LYU_DISTRIBUTION))  # 39,190,008
EXPECTED_MAX_DISTANCE = len(LYU_DISTRIBUTION) - 1  # 14

# ---------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"
