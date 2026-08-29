import itertools
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ACTION_VALUES = np.arange(0, 101, 10, dtype=np.int64)

# Kept for compatibility with anything that still wants the flattened joint
# action table (e.g. quick comparisons against the earlier submission), but
# the branching architecture below does NOT use this -- it acts on each
# product's 11-way action independently.
JOINT_ACTIONS = np.array(
    list(itertools.product(range(11), repeat=3)),
    dtype=np.int64
)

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


class BranchingDuelingQNetwork(nn.Module):
    """Action-branching dueling Q-network (Tavakoli et al., 2018).

    Instead of one 1331-way head over the full joint action space, this
    network has ONE shared trunk feeding:
      - a scalar shared state-value stream V(s);
      - three independent 11-way advantage streams A_d(s, .), one per
        product ("branch").

    Per-branch Q-values are recombined with the usual dueling formula:
        Q_d(s, a) = V(s) + A_d(s, a) - mean_a' A_d(s, a')

    This cuts the effective output size from 11^3 = 1331 to 3 x 11 = 33 and
    lets the network exploit the fact that the three order decisions are
    only weakly coupled (through the shared warehouse-capacity constraint),
    which is what plain flattened-action DQN could not represent directly.
    """

    def __init__(self, state_dim=38, num_branches=NUM_PRODUCTS, actions_per_branch=NUM_BRANCH_ACTIONS):
        super().__init__()
        self.num_branches = num_branches
        self.actions_per_branch = actions_per_branch

        self.trunk = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )

        self.value_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

        self.advantage_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, actions_per_branch),
            )
            for _ in range(num_branches)
        ])

    def forward(self, x):
        """Returns Q-values with shape (batch, num_branches, actions_per_branch)."""
        features = self.trunk(x)
        value = self.value_head(features)  # (batch, 1)

        branch_q = []
        for head in self.advantage_heads:
            advantage = head(features)  # (batch, actions_per_branch)
            centered = advantage - advantage.mean(dim=1, keepdim=True)
            branch_q.append(value + centered)  # broadcast (batch, actions_per_branch)

        return torch.stack(branch_q, dim=1)  # (batch, num_branches, actions_per_branch)


DQN_MODEL = BranchingDuelingQNetwork().to(DEVICE)
MODEL_DIR = Path(__file__).resolve().parent 
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "dqn_inventory.pt"

if MODEL_PATH.exists():
    import warnings
    try:
        DQN_MODEL.load_state_dict(
            torch.load(MODEL_PATH, map_location=DEVICE)
        )
    except RuntimeError as exc:
        warnings.warn(
            f"Model file {MODEL_PATH} does not match the current network "
            f"architecture (likely a checkpoint from before the branching-"
            f"dueling rewrite). Re-run train_dqn.py to regenerate it. "
            f"Running with uninitialized weights. Details: {exc}"
        )
else:
    import warnings
    warnings.warn(f"Model file {MODEL_PATH} not found. Running with uninitialized weights.")

DQN_MODEL.eval()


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
    Plain (branching dueling) DQN deterministic inference policy.
    Returns actual order quantities.
    """

    state = preprocess_observation(observation)

    state_tensor = torch.tensor(
        state,
        dtype=torch.float32,
        device=DEVICE
    ).unsqueeze(0)

    with torch.no_grad():
        branch_q = DQN_MODEL(state_tensor)  # (1, 3, 11)
        action_indices = torch.argmax(branch_q, dim=2).squeeze(0)  # (3,)

    quantities = ACTION_VALUES[action_indices.cpu().numpy()]

    return quantities.astype(int).tolist()
