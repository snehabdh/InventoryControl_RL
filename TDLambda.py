from pathlib import Path

import numpy as np

ACTION_VALUES = np.arange(0, 101, 10, dtype=np.int64)
NUM_PRODUCTS = 3
NUM_BRANCH_ACTIONS = 5  # order in {80, 90, 100, 110, 120} per product

# Bin edges used to build coarse one-hot ("tile-coding style") features.
# These are hand-chosen around the reference demand means / inventory
# levels declared in the problem statement -- NOT learned, and NOT a
# modification of the environment itself.
_POSITION_EDGES = [50.0, 100.0, 150.0, 200.0, 300.0]      # 6 bins
_DEMAND_EDGES = [15.0, 25.0, 35.0, 45.0, 60.0]             # 6 bins
_DAY_EDGES = [10.0, 20.0, 30.0, 40.0]                      # 5 bins
_CAPACITY_EDGES = [0.2, 0.4, 0.6, 0.8]                     # 5 bins

FEATURE_DIM = 38 + 3 * 6 + 3 * 6 + 5 + 5 + 1  # = 85


def _one_hot_scalar(value: float, edges: list[float]) -> np.ndarray:
    bin_index = int(np.digitize([value], edges)[0])
    vec = np.zeros(len(edges) + 1, dtype=np.float64)
    vec[bin_index] = 1.0
    return vec


def _one_hot_bin(values: np.ndarray, edges: list[float]) -> np.ndarray:
    return np.concatenate([_one_hot_scalar(v, edges) for v in values])


def build_features(observation) -> np.ndarray:
    """Linear-function-approximation feature vector: the same normalized
    continuous block used by the neural-network techniques, concatenated
    with coarse one-hot ("tile coding"-style) bins over the aggregates that
    matter most for an (s, S)-style ordering decision -- per-product
    inventory position (on-hand + everything already on order) and recent
    average demand -- plus a bias term. This is what makes a purely LINEAR
    Q-function expressive enough to be worth training, while keeping the
    whole model a genuine linear-in-features approximator (no hidden
    nonlinear layers), which is what TD(lambda) with eligibility traces
    classically assumes.
    """
    inventory = np.asarray(observation["inventory"], dtype=np.float64)
    pipeline = np.asarray(observation["arrival_pipeline"], dtype=np.float64)
    demand_history = np.asarray(observation["demand_history"], dtype=np.float64)
    day = float(np.asarray(observation["day"], dtype=np.float64).flatten()[0])
    capacity = float(np.asarray(observation["capacity_utilisation"], dtype=np.float64).flatten()[0])

    pipeline_sum = pipeline.sum(axis=1)
    inventory_position = inventory + pipeline_sum
    avg_recent_demand = demand_history.mean(axis=0)

    continuous = np.concatenate([
        inventory / 100.0,
        pipeline.flatten() / 100.0,
        demand_history.flatten() / 100.0,
        [day / 50.0],
        [capacity],
    ])

    position_bins = _one_hot_bin(inventory_position, _POSITION_EDGES)
    demand_bins = _one_hot_bin(avg_recent_demand, _DEMAND_EDGES)
    day_bin = _one_hot_scalar(day, _DAY_EDGES)
    capacity_bin = _one_hot_scalar(capacity, _CAPACITY_EDGES)

    features = np.concatenate([
        continuous, position_bins, demand_bins, day_bin, capacity_bin, [1.0]
    ])
    return features.astype(np.float32)


MODEL_DIR = Path(__file__).resolve().parent
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "td_lambda_inventory.npz"

if MODEL_PATH.exists():
    _weights = np.load(MODEL_PATH)["weights"]  # (NUM_PRODUCTS, FEATURE_DIM, NUM_BRANCH_ACTIONS)
else:
    import warnings
    warnings.warn(f"Model file {MODEL_PATH} not found. Running with zero-initialised weights.")
    _weights = np.zeros((NUM_PRODUCTS, FEATURE_DIM, NUM_BRANCH_ACTIONS), dtype=np.float32)

WEIGHTS = _weights


def run_policy(observation):
    """
    Return the order quantities for the three products.

    Input:
        observation: Dictionary containing the current environment observation.

    Output:
        A list of three order quantities.
        Each quantity must be one of:
        0, 10, 20, ..., 100
    """

    """
    SARSA(lambda) with eligibility traces, linear function approximation.
    Deterministic inference policy. Returns actual order quantities.
    """

    features = build_features(observation)  # (FEATURE_DIM,)

    action_indices = np.empty(NUM_PRODUCTS, dtype=np.int64)
    for branch in range(NUM_PRODUCTS):
        q_values = features @ WEIGHTS[branch]  # (NUM_BRANCH_ACTIONS,)
        action_indices[branch] = int(np.argmax(q_values))

    quantities = ACTION_VALUES[action_indices]

    return quantities.astype(int).tolist()
