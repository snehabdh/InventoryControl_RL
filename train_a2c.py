"""
Train an A2C agent for Industrial Inventory Control using stable-baselines3.

Same idea as train_ppo.py -- acts on the environment's native
MultiDiscrete([11, 11, 11]) action space via three independent per-product
categorical heads, no flattened joint action space. A2C differs from PPO in
being a simpler, synchronous actor-critic method: it updates after every
short n-step rollout using a single gradient step (no clipped surrogate
objective, no multi-epoch minibatch reuse of each rollout). Expect it to be
cheaper per update but typically noisier / less sample-efficient than PPO.

Saves the trained model to models/a2c_inventory.zip
"""
from pathlib import Path

import numpy as np
from stable_baselines3 import A2C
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
    with the other training scripts' printed metrics."""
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

    eval_env = IndustrialInventoryEnv(
        student_config=student_config,
        scenario_mode="mixed",
        domain_randomization=True,
    )

    model_dir = Path(__file__).resolve().parent
    model_dir.mkdir(parents=True, exist_ok=True)
    save_path = model_dir / "a2c_inventory"

    model = A2C(
        "MultiInputPolicy",
        train_env,
        learning_rate=7e-4,
        n_steps=20,
        gamma=0.99,
        gae_lambda=1.0,
        ent_coef=0.01,
        vf_coef=0.5,
        verbose=0,
        seed=0,
    )

    total_timesteps = 200_000
    eval_interval_steps = 10_000
    num_chunks = total_timesteps // eval_interval_steps

    best_eval_cost = float("inf")

    print("Starting A2C Training...")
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

    if not (model_dir / "a2c_inventory.zip").exists():
        model.save(save_path)
        print(f"Saved final model checkpoint to {save_path}.zip")

    print("A2C Training Complete!")


if __name__ == "__main__":
    train()
