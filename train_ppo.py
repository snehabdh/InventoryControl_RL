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

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from industrial_inventory_env import IndustrialInventoryEnv, generate_student_config


def make_env(student_config, scenario_mode="random"):
    def _init():
        env = IndustrialInventoryEnv(
            student_config=student_config,
            scenario_mode=scenario_mode,
            domain_randomization=True,
        )
        return Monitor(env)
    return _init


def evaluate_agent(model, eval_env, num_episodes=10, seed_offset=1000):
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
    # using "mixed" scenarios like the DQN-family scripts' eval_env.
    eval_env = IndustrialInventoryEnv(
        student_config=student_config,
        scenario_mode="mixed",
        domain_randomization=True,
    )

    model_dir = Path(__file__).resolve().parent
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
