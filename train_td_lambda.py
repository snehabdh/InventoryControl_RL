"""
Train a SARSA(lambda) agent with eligibility traces and LINEAR function
approximation for Industrial Inventory Control.

This is the most structurally different technique in the whole submission
set: no neural network anywhere. A linear Q-function per product branch,
Q_d(s, a) = features(s) . W_d[:, a], is updated with accumulating
eligibility traces that decay by (gamma * lambda) every step. Eligibility
traces let a single reward propagate credit back across MULTIPLE recent
decisions in one update (instead of only the immediately preceding one, as
in one-step TD/DQN-style bootstrapping) -- which is a good match for this
environment's lead-time delay between placing an order and it arriving.

It is also on-policy (SARSA, not Q-learning): the TD target uses the value
of the action the behaviour policy actually takes next, not a max over all
actions.

Saves the trained per-branch linear weights to models/td_lambda_inventory.npz
"""
import random
from pathlib import Path

import numpy as np

from industrial_inventory_env import IndustrialInventoryEnv, generate_student_config
from TDLambda import (
    build_features, FEATURE_DIM, NUM_PRODUCTS, NUM_BRANCH_ACTIONS,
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


def epsilon_greedy_action(features, weights, epsilon):
    """Independent epsilon-greedy action selection per branch."""
    action_indices = np.empty(NUM_PRODUCTS, dtype=np.int64)
    for branch in range(NUM_PRODUCTS):
        if random.random() < epsilon:
            action_indices[branch] = random.randint(0, NUM_BRANCH_ACTIONS - 1)
        else:
            q_values = features @ weights[branch]
            action_indices[branch] = int(np.argmax(q_values))
    return action_indices


def evaluate_agent(weights, eval_env, num_episodes=10):
    total_costs = []
    for ep in range(num_episodes):
        obs, info = eval_env.reset(seed=3000 + ep)
        ep_cost = 0.0
        done = False

        while not done:
            features = build_features(obs)
            action_indices = np.empty(NUM_PRODUCTS, dtype=np.int64)
            for branch in range(NUM_PRODUCTS):
                q_values = features @ weights[branch]
                action_indices[branch] = int(np.argmax(q_values))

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

    weights = np.zeros((NUM_PRODUCTS, FEATURE_DIM, NUM_BRANCH_ACTIONS), dtype=np.float64)

    num_episodes = 2000
    gamma = 0.99
    trace_lambda = 0.9
    alpha = 2e-4
    td_error_clip = 500.0  # guards against a single very costly day dominating the update
    epsilon_start = 1.0
    epsilon_end = 0.05
    epsilon_decay_episodes = 1500

    best_eval_cost = float("inf")
    model_dir = Path(__file__).resolve().parent / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    save_path = model_dir / "td_lambda_inventory.npz"

    print("Starting SARSA(lambda) Training (linear function approximation)...")
    print(f"Model will be saved to: {save_path}")

    for episode in range(1, num_episodes + 1):
        scenario = scenarios[(episode - 1) % len(scenarios)]
        obs, info = env.reset(seed=episode, options={"scenario_mode": scenario})

        epsilon = max(
            epsilon_end,
            epsilon_start - (epsilon_start - epsilon_end) * (episode / epsilon_decay_episodes),
        )

        eligibility = np.zeros_like(weights)

        features = build_features(obs)
        action_indices = epsilon_greedy_action(features, weights, epsilon)

        episode_cost = 0.0
        done = False

        while not done:
            next_obs, reward, terminated, truncated, step_info = env.step(action_indices)
            done = terminated or truncated
            episode_cost += step_info["costs"]["daily_total"]

            next_features = build_features(next_obs)
            next_action_indices = epsilon_greedy_action(next_features, weights, epsilon)

            shaped_reward = shape_reward(reward, step_info)

            for branch in range(NUM_PRODUCTS):
                q_sa = float(features @ weights[branch, :, action_indices[branch]])
                if done:
                    q_next = 0.0
                else:
                    q_next = float(next_features @ weights[branch, :, next_action_indices[branch]])

                td_error = shaped_reward + gamma * q_next - q_sa
                td_error = float(np.clip(td_error, -td_error_clip, td_error_clip))

                # Decay all traces, then accumulate for the action just taken.
                eligibility[branch] *= gamma * trace_lambda
                eligibility[branch][:, action_indices[branch]] += features

                weights[branch] += alpha * td_error * eligibility[branch]

            features = next_features
            action_indices = next_action_indices
            obs = next_obs

        if episode % 100 == 0 or episode == num_episodes:
            mean_cost, std_cost = evaluate_agent(weights, eval_env, num_episodes=10)
            print(
                f"Episode {episode:4d}/{num_episodes} | Epsilon: {epsilon:.3f} | "
                f"Ep Cost: {episode_cost:8.2f} | Eval Mean Cost: {mean_cost:8.2f} (±{std_cost:.1f})"
            )
            if mean_cost < best_eval_cost:
                best_eval_cost = mean_cost
                np.savez(save_path, weights=weights.astype(np.float32))
                print(f"  --> Saved new best model checkpoint to {save_path} (Cost: {best_eval_cost:.2f})")

    if not save_path.exists() or best_eval_cost == float("inf"):
        np.savez(save_path, weights=weights.astype(np.float32))
        print(f"Saved final model checkpoint to {save_path}")

    print("SARSA(lambda) Training Complete!")


if __name__ == "__main__":
    train()
