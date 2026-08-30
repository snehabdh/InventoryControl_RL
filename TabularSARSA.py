"""
Tabular SARSA policy for Industrial Inventory Control.

The on-policy sibling of TabularQLearning.py: same lookup-table structure
and same state discretization (see discretize_state below, identical to
TabularQLearning.py's), but the TD target uses the value of the action the
BEHAVIOUR POLICY actually takes next (Q(s',a')), not a max over all
actions. This is the textbook Q-learning vs. SARSA distinction, at the
tabular level with no function approximation at all.

Cells for states never visited during training default to all-zero
Q-values (i.e. "order nothing" wins the argmax tie), which is an expected,
disclosed limitation of pure tabular methods, not a bug.
"""
from pathlib import Path
import pickle

import numpy as np

NUM_PRODUCTS = 3
NUM_BRANCH_ACTIONS = 11  # order index in {0, 1, ..., 10} per product

# Coarse discretization bins -- identical to TabularQLearning.py, reused
# verbatim from TDLambda.py's bin edges for consistency across the
# project's techniques.
_POSITION_EDGES = [50.0, 100.0, 150.0, 200.0, 300.0]  # 6 bins
_DEMAND_EDGES = [15.0, 25.0, 35.0, 45.0, 60.0]         # 6 bins
_DAY_EDGES = [10.0, 20.0, 30.0, 40.0]                  # 5 bins
_CAPACITY_EDGES = [0.2, 0.4, 0.6, 0.8]                 # 5 bins

# Public reference lead times from the problem statement's own Section 4
# table (Product 1: 3 days, Product 2: 2 days, Product 3: 1 day) -- NOT
# private per-student variant info, so using them here is fair game and
# identical for every student.
HORIZON = 50
LAST_DAY_INDEX = HORIZON - 1  # 49
REFERENCE_LEAD_TIMES = np.array([3, 2, 1], dtype=np.float64)


def _bin_index(value: float, edges: list[float]) -> int:
    return int(np.digitize([value], edges)[0])


def discretize_state(observation) -> tuple:
    """Map the official observation dict to a small discrete state key
    (a tuple of small integers), suitable for use as a Python dict key.
    Identical scheme to TabularQLearning.discretize_state -- see that
    module's docstring for the reasoning, including the horizon-aware
    order_still_useful flags baked into the key.
    """
    inventory = np.asarray(observation["inventory"], dtype=np.float64)
    pipeline = np.asarray(observation["arrival_pipeline"], dtype=np.float64)
    demand_history = np.asarray(observation["demand_history"], dtype=np.float64)
    day = float(np.asarray(observation["day"], dtype=np.float64).flatten()[0])
    capacity = float(np.asarray(observation["capacity_utilisation"], dtype=np.float64).flatten()[0])

    inventory_position = inventory + pipeline.sum(axis=1)
    avg_recent_demand = demand_history.mean(axis=0)

    position_bins = tuple(_bin_index(v, _POSITION_EDGES) for v in inventory_position)
    demand_bins = tuple(_bin_index(v, _DEMAND_EDGES) for v in avg_recent_demand)
    day_bin = _bin_index(day, _DAY_EDGES)
    capacity_bin = _bin_index(capacity, _CAPACITY_EDGES)

    days_remaining_after_today = LAST_DAY_INDEX - day
    order_still_useful = tuple(
        int(days_remaining_after_today >= lead_time) for lead_time in REFERENCE_LEAD_TIMES
    )

    return position_bins + demand_bins + (day_bin, capacity_bin) + order_still_useful


def get_q_values(table: dict, state_key: tuple) -> np.ndarray:
    """Lazily initialize and return the (NUM_PRODUCTS, NUM_BRANCH_ACTIONS)
    Q-value block for a discrete state. Unseen states start at all zeros."""
    q_block = table.get(state_key)
    if q_block is None:
        q_block = np.zeros((NUM_PRODUCTS, NUM_BRANCH_ACTIONS), dtype=np.float64)
        table[state_key] = q_block
    return q_block


MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "tabular_sarsa_inventory.pkl"

if MODEL_PATH.exists():
    with open(MODEL_PATH, "rb") as f:
        Q_TABLE = pickle.load(f)
else:
    import warnings
    warnings.warn(f"Model file {MODEL_PATH} not found. Running with an empty (all-zero) Q-table.")
    Q_TABLE = {}


def run_policy(observation):
    """
    Return the order quantities for the three products.

    Input:
        observation: Dictionary containing the current environment observation.

    Output:
        A list of three order QUANTITIES, each one of {0, 10, 20, ..., 100}
        (e.g. 30 means "order 30 units"). NOTE: rl_submission_guide.pdf
        describes an auto-detect scheme where returning raw action indices
        (0..10) is also supposed to work, but real submission testing on
        the leaderboard showed the server rejects index values with
        "Runtime Evaluation Error: Each policy action must be one of
        {0, 10, 20, ..., 100}." Genuine quantities, as returned below, are
        the convention that actually works on the real server.
    """

    """
    Tabular SARSA deterministic inference policy.
    """

    state_key = discretize_state(observation)
    q_block = Q_TABLE.get(state_key)

    if q_block is None:
        # Never visited during training -- fall back to "order nothing"
        # for every product, the argmax of an all-zero row.
        return [0, 0, 0]

    action_indices = np.argmax(q_block, axis=1)
    return (action_indices.astype(int) * 10).tolist()
