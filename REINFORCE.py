from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ACTION_VALUES = np.arange(0, 101, 10, dtype=np.int64)
NUM_PRODUCTS = 3
NUM_BRANCH_ACTIONS = 11  # order in {0, 10, ..., 100} per product


def preprocess_observation(observation):
    """
    Convert the official dictionary observation into a flat
    numerical state vector with scaled features.

    Observation:
        inventory             : (3,) scaled by 100
        arrival_pipeline      : (3,4) scaled by 100
        demand_history        : (7,3) scaled by 100
        day                   : scalar scaled by 50
        capacity_utilisation  : scalar (0 to 1)
    """

    inventory = np.asarray(
        observation["inventory"], dtype=np.float32
    ) / 100.0

    pipeline = np.asarray(
        observation["arrival_pipeline"], dtype=np.float32
    ) / 100.0

    demand_history = np.asarray(
        observation["demand_history"], dtype=np.float32
    ) / 100.0

    day = np.asarray(
        observation["day"],
        dtype=np.float32
    ).flatten() / 50.0

    capacity = np.asarray(
        observation["capacity_utilisation"],
        dtype=np.float32
    ).flatten()

    state = np.concatenate([
        inventory,
        pipeline.flatten(),
        demand_history.flatten(),
        day,
        capacity,
    ])

    return state.astype(np.float32)


class PolicyNetwork(nn.Module):
    """Factored (per-product) categorical policy network.

    A shared trunk feeds THREE independent 11-way softmax heads (one per
    product), instead of a single 1331-way joint-action distribution.
    A joint action is the product of the three per-branch distributions:
    pi(a1, a2, a3 | s) = pi_1(a1|s) * pi_2(a2|s) * pi_3(a3|s).

    This is a policy-gradient method: exploration comes from *sampling*
    this stochastic policy during training (see train_reinforce.py), not
    from epsilon-greedy over a value function. Deterministic inference
    here simply takes the argmax of each branch's probabilities.
    """

    def __init__(self, state_dim=38, num_branches=NUM_PRODUCTS, actions_per_branch=NUM_BRANCH_ACTIONS):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.branch_heads = nn.ModuleList([
            nn.Linear(256, actions_per_branch) for _ in range(num_branches)
        ])

    def forward(self, x):
        """Returns logits with shape (batch, num_branches, actions_per_branch)."""
        features = self.trunk(x)
        logits = [head(features) for head in self.branch_heads]
        return torch.stack(logits, dim=1)


POLICY_MODEL = PolicyNetwork().to(DEVICE)
MODEL_DIR = Path(__file__).resolve().parent
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "reinforce_inventory.pt"

if MODEL_PATH.exists():
    POLICY_MODEL.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE)
    )
else:
    import warnings
    warnings.warn(f"Model file {MODEL_PATH} not found. Running with uninitialized weights.")

POLICY_MODEL.eval()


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
    REINFORCE (with baseline) deterministic inference policy.
    Returns actual order quantities.
    """

    state = preprocess_observation(observation)

    state_tensor = torch.tensor(
        state,
        dtype=torch.float32,
        device=DEVICE
    ).unsqueeze(0)

    with torch.no_grad():
        logits = POLICY_MODEL(state_tensor)  # (1, 3, 11)
        action_indices = torch.argmax(logits, dim=2).squeeze(0)  # (3,)

    quantities = ACTION_VALUES[action_indices.cpu().numpy()]

    return quantities.astype(int).tolist()
