"""
Local multi-scenario test harness for every run_policy() submission in this
project.

WHY THIS SCRIPT (rather than just eyeballing training logs): the training
scripts feed action INDICES straight into env.step() for speed. That is NOT
how the leaderboard evaluator calls your submission. The evaluator only
ever calls run_policy(observation) -> [q1, q2, q3] and converts those
quantities to the internal action itself. This script goes through that
exact same path (run_policy -> quantities_to_action_indices -> env.step()),
so a good result here is actually representative of what qualifies.

It evaluates every technique across ALL of the demand-scenario families
named in the problem statement (stationary, seasonal, trend, shock) plus
the environment's "mixed" and "random" combination modes, over multiple
seeds each -- with domain_randomization=True, so initial inventory and
lead-time delay probability are also varied per episode, per the project's
declared robustness axes (different demand patterns, initial inventory
levels, limited supplier delays).

Usage
-----
    python evaluate_all_policies.py
    python evaluate_all_policies.py --episodes-per-scenario 20 --seed-start 5000
    python evaluate_all_policies.py --techniques DQN PPO TDLambda

Output
------
Prints a per-technique x per-scenario cost/service-level table to the
console, and writes the full results to evaluation_results.csv (one row per
technique x scenario x seed) plus a summary CSV (one row per technique,
averaged over everything) for use in your report's comparison table.
"""
import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from industrial_inventory_env import IndustrialInventoryEnv, generate_student_config

ROLL_NUMBER = "DA25M621"

# label -> module name (must expose run_policy(observation))
ALL_TECHNIQUES = {
    "NN Q-Learning": "NNQLearning",
    "DQN": "DQN",
    "Double DQN": "DoubleDQN",
    "PPO": "PPO",
    "A2C": "A2C",
    "REINFORCE": "REINFORCE",
    "TD(lambda)": "TDLambda",
}

SCENARIO_FAMILIES = ["stationary", "seasonal", "trend", "shock", "mixed", "random"]


def load_policies(technique_labels):
    policies = {}
    for label in technique_labels:
        module_name = ALL_TECHNIQUES[label]
        try:
            module = importlib.import_module(module_name)
            if not hasattr(module, "run_policy"):
                raise AttributeError(f"{module_name}.py has no run_policy()")
            policies[label] = module.run_policy
            print(f"  loaded {label:16s} <- {module_name}.py")
        except Exception as exc:
            print(f"  [skipped] {label:16s} <- {module_name}.py : {exc}")
    return policies


def run_episode(policy, env, seed, scenario_mode):
    """Exactly the evaluator's call path: run_policy -> quantities ->
    quantities_to_action_indices -> env.step(). Never feeds action indices
    to run_policy, never feeds quantities directly to env.step()."""
    obs, info = env.reset(seed=seed, options={"scenario_mode": scenario_mode})

    total_cost = 0.0
    total_unfulfilled = 0
    total_demand = 0

    while True:
        quantities = policy(obs)
        action = env.quantities_to_action_indices(quantities)
        obs, reward, terminated, truncated, info = env.step(action)

        total_cost += info["costs"]["daily_total"]
        total_unfulfilled += int(info["unfulfilled_demand"].sum())
        total_demand += int(info["demand"].sum())

        if terminated or truncated:
            break

    service_level = 1.0 - total_unfulfilled / total_demand if total_demand > 0 else 1.0
    return total_cost, service_level


def evaluate_all(policies, student_config, scenario_families, episodes_per_scenario, seed_start):
    env = IndustrialInventoryEnv(
        student_config=student_config,
        scenario_mode="random",  # overridden per-episode via reset(options=...)
        domain_randomization=True,
    )

    rows = []
    for label, policy in policies.items():
        print(f"\nEvaluating {label} ...")
        for scenario in scenario_families:
            costs = []
            service_levels = []
            for i in range(episodes_per_scenario):
                seed = seed_start + i
                cost, service_level = run_episode(policy, env, seed, scenario)
                costs.append(cost)
                service_levels.append(service_level)
                rows.append({
                    "technique": label,
                    "scenario": scenario,
                    "seed": seed,
                    "total_cost": cost,
                    "service_level": service_level,
                })
            print(
                f"  {scenario:10s} | mean cost {np.mean(costs):10.2f} "
                f"(±{np.std(costs):8.2f}) | service level {np.mean(service_levels):.3f}"
            )

    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    summary = (
        results.groupby("technique")
        .agg(
            mean_cost=("total_cost", "mean"),
            std_cost=("total_cost", "std"),
            mean_service_level=("service_level", "mean"),
            episodes=("total_cost", "count"),
        )
        .sort_values("mean_cost")
        .reset_index()
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--episodes-per-scenario", type=int, default=20,
        help="Episodes per (technique, scenario) pair -- 20 matches the leaderboard's public/private set size.",
    )
    parser.add_argument("--seed-start", type=int, default=5000, help="First seed used (kept distinct from training seeds).")
    parser.add_argument(
        "--scenarios", nargs="+", default=SCENARIO_FAMILIES, choices=SCENARIO_FAMILIES,
        help="Subset of scenario families to test.",
    )
    parser.add_argument(
        "--techniques", nargs="+", default=list(ALL_TECHNIQUES.keys()), choices=list(ALL_TECHNIQUES.keys()),
        help="Subset of techniques to test (default: all).",
    )
    parser.add_argument("--out-prefix", default="evaluation", help="Prefix for the output CSV files.")
    args = parser.parse_args()

    # Make each technique's module importable regardless of the caller's cwd.
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    student_config = generate_student_config(ROLL_NUMBER)
    print(f"Assigned variant: {student_config['variant_id']}  (fingerprint {student_config['config_fingerprint']})")

    print("\nLoading policies...")
    policies = load_policies(args.techniques)
    if not policies:
        print("No policies could be loaded -- nothing to evaluate.")
        return

    results = evaluate_all(
        policies, student_config, args.scenarios, args.episodes_per_scenario, args.seed_start
    )

    results_path = f"{args.out_prefix}_results.csv"
    results.to_csv(results_path, index=False)

    summary = summarize(results)
    summary_path = f"{args.out_prefix}_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 72)
    print("OVERALL SUMMARY (averaged across all evaluated scenarios/seeds)")
    print("=" * 72)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print(f"\nFull per-episode results written to: {results_path}")
    print(f"Per-technique summary written to:    {summary_path}")


if __name__ == "__main__":
    main()
