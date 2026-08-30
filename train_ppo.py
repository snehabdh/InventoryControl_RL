"""
Train a PPO agent for Industrial Inventory Control using stable-baselines3.

Unlike the value-based techniques (DQN, Double DQN, NN Q-Learning), this
technique acts directly on the environment's NATIVE MultiDiscrete([11, 11,
11]) action space. stable-baselines3's MultiInputPolicy factors that into
THREE independent 11-way categorical distributions (one per product), fed
by a shared feature extractor over the Dict observation -- there is no
flattened 1331-way joint action space anywhere in this technique. This is
the main structural difference from the DQN family and the reason it is
expected to learn substantially faster on this multi-product problem.

Saves the trained model to models/ppo_inventory.zip
"""
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from industrial_inventory_env import IndustrialInventoryEnv, generate_student_config

# Public reference lead times from the problem statement's own Section 4
# table (Product 1: 3 days, Product 2: 2 days, Product 3: 1 day) -- NOT
# private per-student variant info, so using them here is fair game and
# identical for every student.
HORIZON = 50
LAST_DAY_INDEX = HORIZON - 1  # 49
REFERENCE_LEAD_TIMES = np.array([3, 2, 1], dtype=np.float32)


class HorizonFeatureWrapper(gym.ObservationWrapper):
    """Augments the Dict observation with two horizon-aware engineered
    features derived purely from the public 'day' observation and the
    reference lead times above:
      - days_remaining_frac: (1,) how much of the episode is left.
      - order_still_useful: (3,) per product, whether an order placed today
        could still arrive before the episode ends.
    Mirrors PPO.py's augment_observation() exactly, so the model sees the
    same feature layout at inference time that it was trained on.
    """

    def __init__(self, env):
        super().__init__(env)
        augmented_spaces = dict(self.observation_space.spaces)
        augmented_spaces["days_remaining_frac"] = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        augmented_spaces["order_still_useful"] = spaces.Box(low=0.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Dict(augmented_spaces)

    def observation(self, observation):
        day_value = float(np.asarray(observation["day"], dtype=np.float32).flatten()[0])
        days_remaining_after_today = LAST_DAY_INDEX - day_value
        days_remaining_frac = np.array([days_remaining_after_today / LAST_DAY_INDEX], dtype=np.float32)
        order_still_useful = (days_remaining_after_today >= REFERENCE_LEAD_TIMES).astype(np.float32)

        augmented = dict(observation)
        augmented["days_remaining_frac"] = days_remaining_frac
        augmented["order_still_useful"] = order_still_useful
        return augmented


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


class RewardShapingWrapper(gym.Wrapper):
    """Training-only reward shaping (Section 11 permits shaped/surrogate
    rewards during training). Never touches step_info["costs"], which
    evaluate_agent() below (and the real leaderboard) uses for the actual
    performance number -- only the reward SB3 optimizes against is shaped.
    """

    def step(self, action):
        obs, reward, terminated, truncated, step_info = self.env.step(action)

        day = step_info["day"]
        days_remaining_after_today = LAST_DAY_INDEX - day
        order_quantities = step_info["order_quantities"]

        shaped = reward
        for product in range(3):
            if order_quantities[product] > 0 and days_remaining_after_today < REFERENCE_LEAD_TIMES[product]:
                shaped -= FUTILE_ORDER_PENALTY

        if USE_EARLY_HOLDING_SHAPING:
            early_weight = EARLY_HOLDING_WEIGHT * (days_remaining_after_today / LAST_DAY_INDEX)
            shaped -= early_weight * (step_info["costs"]["holding"] / 100.0)

        return obs, shaped, terminated, truncated, step_info


def make_env(student_config, scenario_mode="random"):
    def _init():
        env = IndustrialInventoryEnv(
            student_config=student_config,
            scenario_mode=scenario_mode,
            domain_randomization=True,
        )
        env = HorizonFeatureWrapper(env)
        env = RewardShapingWrapper(env)
        return Monitor(env)
    return _init


def evaluate_agent(model, eval_env, num_episodes=10, seed_offset=3000):
    """Custom evaluation using the OFFICIAL unscaled cost, for comparability
    with the DQN-family training scripts' printed metrics."""
    total_costs = []
    for ep in range(num_episodes):
        obs, info = eval_env.reset(seed=seed_offset + ep)
        ep_cost = 0.0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, step_info = eval_env.step(action)
            ep_cost += step_info["costs"]["daily_total"]
            done = terminated or truncated
        total_costs.append(ep_cost)
    return float(np.mean(total_costs)), float(np.std(total_costs))


def train():
    roll_number = "DA25M621"
    student_config = generate_student_config(roll_number)

    train_env = DummyVecEnv([make_env(student_config, scenario_mode="random")])

    # Separate, un-vectorized (raw Gymnasium API) env for our own
    # cost-based evaluation -- kept distinct from the training env, and
    # using "mixed" scenarios like the DQN-family scripts' eval_env. Needs
    # the SAME observation layout the model was trained on (hence
    # HorizonFeatureWrapper), but NOT reward shaping -- evaluate_agent()
    # reads the official unscaled cost straight from step_info, never the
    # reward.
    eval_env = HorizonFeatureWrapper(
        IndustrialInventoryEnv(
            student_config=student_config,
            scenario_mode="mixed",
            domain_randomization=True,
        )
    )

    model_dir = Path(__file__).resolve().parent / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    save_path = model_dir / "ppo_inventory"

    model = PPO(
        "MultiInputPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=0,
        seed=0,
    )

    # Roughly 4000 episodes' worth of environment interaction -- on-policy
    # methods need more environment steps than the replay-buffer-based DQN
    # family (1000 episodes there). Reduce total_timesteps if you need
    # faster turnaround; it does not affect what technique this is.
    total_timesteps = 200_000
    eval_interval_steps = 10_000
    num_chunks = total_timesteps // eval_interval_steps

    best_eval_cost = float("inf")

    print("Starting PPO Training...")
    print(f"Total timesteps: {total_timesteps}")
    print(f"Model will be saved to: {save_path}.zip")

    for chunk in range(1, num_chunks + 1):
        model.learn(total_timesteps=eval_interval_steps, reset_num_timesteps=False)

        mean_cost, std_cost = evaluate_agent(model, eval_env, num_episodes=10)
        steps_so_far = chunk * eval_interval_steps
        print(
            f"Timesteps {steps_so_far:7d}/{total_timesteps} | "
            f"Eval Mean Cost: {mean_cost:8.2f} (±{std_cost:.1f})"
        )
        if mean_cost < best_eval_cost:
            best_eval_cost = mean_cost
            model.save(save_path)
            print(f"  --> Saved new best model checkpoint to {save_path}.zip (Cost: {best_eval_cost:.2f})")

    if not (model_dir / "ppo_inventory.zip").exists():
        model.save(save_path)
        print(f"Saved final model checkpoint to {save_path}.zip")

    print("PPO Training Complete!")


if __name__ == "__main__":
    train()
