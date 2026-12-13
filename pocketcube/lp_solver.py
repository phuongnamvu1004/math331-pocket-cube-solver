import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

import gurobipy as gp
from gurobipy import GRB


@dataclass
class LPResult:
    flow: np.ndarray  # x_ij for every arc, arc a = i * d + m
    objective: float
    build_seconds: float
    solve_seconds: float
    iterations: float
    nodes: float  # branch-and-bound nodes (only meaningful when integer=True)
    max_fractionality: float  # largest distance of any x_ij from an integer


def incidence_matrix(nbr):
    """Node-arc incidence matrix: column i * d + m has +1 in row i and -1 in row nbr[i, m]."""
    n, d = nbr.shape
    num_arcs = n * d
    arcs = np.arange(num_arcs, dtype=np.int32)
    tails = np.repeat(np.arange(n, dtype=np.int32), d)
    heads = nbr.reshape(-1).astype(np.int32)
    rows = np.concatenate([tails, heads])
    cols = np.concatenate([arcs, arcs])
    data = np.concatenate([np.ones(num_arcs), -np.ones(num_arcs)])
    return sp.csr_matrix((data, (rows, cols)), shape=(n, num_arcs))


def supply_vector(n, source):
    """Right-hand side: the source supplies n - 1 units, every other node demands 1."""
    b = -np.ones(n)
    b[source] = n - 1
    return b


def solve_shortest_path_tree(nbr, source, integer=False, verbose=True):
    """Build and solve the flow program on the graph given by ``nbr``."""
    n, d = nbr.shape
    start = time.perf_counter()

    model = gp.Model("pocket_cube_shortest_path_tree")
    model.Params.OutputFlag = 1 if verbose else 0

    # ---------------------------------------------------------------------------------------
    # Variables: x_ij >= 0, the flow on arc (i, j); arc a = i * d + m applies move m to i.
    # Continuous for the LP relaxation, integer only with integer=True.
    # ---------------------------------------------------------------------------------------
    vtype = GRB.INTEGER if integer else GRB.CONTINUOUS

    # ---------------------------------------------------------------------------------------
    # Objective: minimize the sum of x_ij over all arcs (i, j)
    # Every arc costs 1 (obj=1.0), so the optimum is the sum of all distances from s.
    # ---------------------------------------------------------------------------------------
    x = model.addMVar(n * d, lb=0.0, obj=1.0, vtype=vtype, name="x")
    model.ModelSense = GRB.MINIMIZE

    # ---------------------------------------------------------------------------------------
    # Constraints (flow conservation), written as A x = b with A the node-arc incidence matrix:
    #   sum_j x_sj - sum_j x_js = n - 1     at the source s (the solved configuration)
    #   sum_j x_ij - sum_j x_ji = -1        at every other configuration i
    # ---------------------------------------------------------------------------------------
    A = incidence_matrix(nbr)
    model.addMConstr(A, x, "=", supply_vector(n, source), name="flow")
    del A
    model.update()
    build_seconds = time.perf_counter() - start

    model.optimize()
    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(f"Gurobi did not find an optimal solution (status {model.Status})")

    flow = np.asarray(x.X)
    nodes = model.NodeCount if integer else 0.0
    result = LPResult(
        flow=flow,
        objective=model.ObjVal,
        build_seconds=build_seconds,
        solve_seconds=model.Runtime,
        iterations=model.IterCount,
        nodes=nodes,
        max_fractionality=float(np.max(np.abs(flow - np.round(flow)))),
    )
    model.dispose()
    return result
