import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import numpy as np

from .constants import OUTPUT_DIR


@dataclass
class SolveSummary:
    integer: bool
    num_states: int
    objective: float
    build_seconds: float
    solve_seconds: float
    iterations: float
    nodes: float
    max_fractionality: float
    solved_at: str = ""


def _stem(integer):
    return "ip" if integer else "lp"


def _paths(integer):
    stem = _stem(integer)
    return OUTPUT_DIR / f"{stem}_tree.npz", OUTPUT_DIR / f"{stem}_summary.json"


def save_solution(parent, parent_move, summary):
    """Write the shortest-path tree (npz) and the solve summary (json) to output/."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    tree_path, summary_path = _paths(summary.integer)
    summary.solved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    np.savez_compressed(tree_path, parent=parent, parent_move=parent_move)
    summary_path.write_text(json.dumps(asdict(summary), indent=2) + "\n")
    return tree_path, summary_path


def load_solution(integer, num_states):
    """Return ``(parent, parent_move, summary)`` from output/, or None if no valid cache."""
    tree_path, summary_path = _paths(integer)
    if not (tree_path.exists() and summary_path.exists()):
        return None
    try:
        summary = SolveSummary(**json.loads(summary_path.read_text()))
        with np.load(tree_path) as data:
            parent, parent_move = data["parent"], data["parent_move"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if summary.num_states != num_states or len(parent) != num_states:
        return None
    return parent, parent_move, summary
