"""
Train a Tabular SARSA agent for Industrial Inventory Control.

The on-policy sibling of train_tabular_qlearning.py: same independent
per-branch lookup tables, but the TD target uses Q(s',a') for the action
the epsilon-greedy BEHAVIOUR policy actually selects next, not a max over
all actions -- Q(s,a) += alpha * (r + gamma * Q(s',a') - Q(s,a)). No
neural network, no linear features, no eligibility traces (that would be
SARSA(lambda), already covered by TDLambda.py / train_td_lambda.py).

Saves the trained Q-table (a Python dict keyed by discrete state) to
models/tabular_sarsa_inventory.pkl
"""
import pickle
import random
from pathlib import Path

import numpy as np

from industrial_inventory_env import IndustrialInventoryEnv, generate_student_config
from TabularSARSA import (
    discretize_state, get_q_values, NUM_PRODUCTS, NUM_BRANCH_ACTIONS,
    LAST_DAY_INDEX, REFERENCE_LEAD_TIMES,
)

# --- Training-only reward shaping (Section 11: shaped/surrogate rewards are
# allowed during training; official leaderboard evaluation always uses the
# base reward/cost, which this never touches). ---
FUTILE_ORDER_PENALTY = 1.0  # extra penalty, in reward units, for an order that cannot arrive in time

# EXPERIMENTAL, OFF BY DEFAULT. Per-unit stockout costs (Rs 300-500) are
# roughly 60-100x per-unit holding cost (Rs 5/volume/day) in this
# environment, so biasing the agent toward holding-cost avoidance early in
# the episode generally works AGAINST lower total cost. Flip this on only
# to test that hypothesis yourself against USE_EARLY_HOLDING_SHAPING=False.
USE_EARLY_HOLDING_SHAPING = False
EARLY_HOLDING_WEIGHT = 0.5


def shape_reward(base_reward, step_info):
    """Return a training-time-only reward. Never affects the official cost
    used for local evaluation (evaluate_all_policies.py) or the leaderboard.
    """
    day = step_info["day"]
    days_remaining_after_today = LAST_DAY_INDEX - day
    order_quantities = step_info["order_quantities"]

    shaped = base_reward

    for product in range(3):
        if order_quantities[product] > 0 and days_remaining_after_today < REFERENCE_LEAD_TIMES[product]:
            shaped -= FUTILE_ORDER_PENALTY

    if USE_EARLY_HOLDING_SHAPING:
        early_weight = EARLY_HOLDING_WEIGHT * (days_remaining_after_today / LAST_DAY_INDEX)
        shaped -= early_weight * (step_info["costs"]["holding"] / 100.0)

    return shaped


def epsilon_greedy_action(table, state_key, epsilon):
    q_block = get_q_values(table, state_key)
    action_indices = np.empty(NUM_PRODUCTS, dtype=np.int64)
    for branch in range(NUM_PRODUCTS):
        if random.random() < epsilon:
            action_indices[branch] = random.randint(0, NUM_BRANCH_ACTIONS - 1)
        else:
            action_indices[branch] = int(np.argmax(q_block[branch]))
    return action_indices


def evaluate_agent(table, eval_env, num_episodes=10):
    total_costs = []
    for ep in range(num_episodes):
        obs, info = eval_env.reset(seed=3000 + ep)
        ep_cost = 0.0
        done = False

        while not done:
            state_key = discretize_state(obs)
            q_block = get_q_values(table, state_key)
            action_indices = np.argmax(q_block, axis=1)

            obs, reward, terminated, truncated, step_info = eval_env.step(action_indices)
            ep_cost += step_info["costs"]["daily_total"]
            done = terminated or truncated

        total_costs.append(ep_cost)

    return float(np.mean(total_costs)), float(np.std(total_costs))


def train():
    roll_number = "DA25M621"
    student_config = generate_student_config(roll_number)

    scenarios = ["stationary", "seasonal", "trend", "shock", "mixed", "random"]

    env = IndustrialInventoryEnv(
        student_config=student_config,
        scenario_mode="random",
        domain_randomization=True,
    )

    eval_env = IndustrialInventoryEnv(
        student_config=student_config,
        scenario_mode="mixed",
        domain_randomization=True,
    )

    table: dict = {}

    num_episodes = 3000  # tabular methods need more episodes: no generalization across states
    gamma = 0.99
    alpha = 0.1
    epsilon_start = 1.0
    epsilon_end = 0.05
    epsilon_decay_episodes = 2000

    best_eval_cost = float("inf")
    model_dir = Path(__file__).resolve().parent / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    save_path = model_dir / "tabular_sarsa_inventory.pkl"

    print("Starting Tabular SARSA Training...")
    print(f"Model will be saved to: {save_path}")

    for episode in range(1, num_episodes + 1):
        scenario = scenarios[(episode - 1) % len(scenarios)]
        obs, info = env.reset(seed=episode, options={"scenario_mode": scenario})

        epsilon = max(
            epsilon_end,
            epsilon_start - (epsilon_start - epsilon_end) * (episode / epsilon_decay_episodes),
        )

        # SARSA needs the action actually taken at s to also be chosen
        # BEFORE stepping, exactly like TD(lambda)'s loop structure.
        state_key = discretize_state(obs)
        action_indices = epsilon_greedy_action(table, state_key, epsilon)

        episode_cost = 0.0
        done = False

        while not done:
            next_obs, reward, terminated, truncated, step_info = env.step(action_indices)
            done = terminated or truncated
            episode_cost += step_info["costs"]["daily_total"]

            shaped_reward = shape_reward(reward, step_info)

            next_state_key = discretize_state(next_obs)
            next_action_indices = epsilon_greedy_action(table, next_state_key, epsilon)

            q_block = get_q_values(table, state_key)
            next_q_block = get_q_values(table, next_state_key)

            for branch in range(NUM_PRODUCTS):
                a = action_indices[branch]
                if done:
                    target = shaped_reward
                else:
                    a_next = next_action_indices[branch]
                    target = shaped_reward + gamma * next_q_block[branch, a_next]
                q_block[branch, a] += alpha * (target - q_block[branch, a])

            state_key = next_state_key
            action_indices = next_action_indices
            obs = next_obs

        if episode % 200 == 0 or episode == num_episodes:
            mean_cost, std_cost = evaluate_agent(table, eval_env, num_episodes=10)
            print(
                f"Episode {episode:4d}/{num_episodes} | Epsilon: {epsilon:.3f} | "
                f"States visited: {len(table):6d} | "
                f"Ep Cost: {episode_cost:8.2f} | Eval Mean Cost: {mean_cost:8.2f} (±{std_cost:.1f})"
            )
            if mean_cost < best_eval_cost:
                best_eval_cost = mean_cost
                with open(save_path, "wb") as f:
                    pickle.dump(table, f)
                print(f"  --> Saved new best model checkpoint to {save_path} (Cost: {best_eval_cost:.2f})")

    if not save_path.exists() or best_eval_cost == float("inf"):
        with open(save_path, "wb") as f:
            pickle.dump(table, f)
        print(f"Saved final model checkpoint to {save_path}")

    print("Tabular SARSA Training Complete!")


if __name__ == "__main__":
    train()
