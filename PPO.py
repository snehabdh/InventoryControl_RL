"""
Deterministic inference policy for the PPO submission.

Loads a stable-baselines3 PPO model trained on the environment's native
MultiDiscrete([11, 11, 11]) action space (see train_ppo.py) and performs
inference only, per the policy-submission interface: no env.step() /
env.reset() calls, no access to anything beyond the documented observation,
and deterministic action selection.
"""
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO as PPOAlgorithm

ACTION_VALUES = np.arange(0, 101, 10, dtype=np.int64)

# Public reference lead times from the problem statement's own Section 4
# table (Product 1: 3 days, Product 2: 2 days, Product 3: 1 day) -- NOT
# private per-student variant info, so using them here is fair game and
# identical for every student.
HORIZON = 50
LAST_DAY_INDEX = HORIZON - 1  # 49
REFERENCE_LEAD_TIMES = np.array([3, 2, 1], dtype=np.float32)


def augment_observation(observation):
    """Add two horizon-aware engineered keys to the official observation
    dict, mirroring HorizonFeatureWrapper in train_ppo.py exactly so the
    model sees the same feature layout it was trained on:
      - days_remaining_frac: (1,) how much of the episode is left (1.0 at
        day 0, ~0.0 on the last day).
      - order_still_useful: (3,) per product, 1.0 if an order placed TODAY
        could still arrive before the episode ends, else 0.0.
    Built purely from the documented 'day' observation and the public
    reference lead times above -- no hidden state, no env.step() calls.
    """
    day_value = float(np.asarray(observation["day"], dtype=np.float32).flatten()[0])
    days_remaining_after_today = LAST_DAY_INDEX - day_value
    days_remaining_frac = np.array([days_remaining_after_today / LAST_DAY_INDEX], dtype=np.float32)
    order_still_useful = (days_remaining_after_today >= REFERENCE_LEAD_TIMES).astype(np.float32)

    augmented = dict(observation)
    augmented["days_remaining_frac"] = days_remaining_frac
    augmented["order_still_useful"] = order_still_useful
    return augmented


MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "ppo_inventory.zip"

if MODEL_PATH.exists():
    PPO_MODEL = PPOAlgorithm.load(MODEL_PATH, device="cpu")
else:
    PPO_MODEL = None
    import warnings
    warnings.warn(
        f"Model file {MODEL_PATH} not found. run_policy will return all-zero "
        f"orders until train_ppo.py has been run."
    )

# Older checkpoints (trained before the horizon-feature addition) have a
# 5-key observation space and would raise a KeyError if handed the 7-key
# augmented dict below. Detect which layout THIS checkpoint expects and
# only augment when it does, so old checkpoints keep working (with a
# warning to retrain) instead of crashing.
_MODEL_EXPECTS_HORIZON_FEATURES = (
    PPO_MODEL is not None and "days_remaining_frac" in PPO_MODEL.observation_space.spaces
)
if PPO_MODEL is not None and not _MODEL_EXPECTS_HORIZON_FEATURES:
    import warnings
    warnings.warn(
        f"Model file {MODEL_PATH} was trained before the horizon-feature "
        f"addition (5-key observation space). Running it as-is without the "
        f"engineered features. Re-run train_ppo.py to pick them up."
    )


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
    PPO deterministic inference policy.
    """

    if PPO_MODEL is None:
        return [0, 0, 0]

    obs_for_model = augment_observation(observation) if _MODEL_EXPECTS_HORIZON_FEATURES else observation

    action_indices, _ = PPO_MODEL.predict(obs_for_model, deterministic=True)
    action_indices = np.asarray(action_indices).reshape(-1)  # per-branch indices, 0..10

    return (action_indices.astype(int) * 10).tolist()
