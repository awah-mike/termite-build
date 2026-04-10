#!/usr/bin/env python3
"""
Termite Construction — Entry Point
===================================
Train termite swarm agents to build a pyramid, then visualise.

Usage:
    python run.py                        # defaults
    python run.py --num_updates 1000 --num_envs 128
    python run.py --eval_only --checkpoint params.pkl
"""

import argparse
import time
import pickle
import sys
import os

import jax
import jax.numpy as jnp
import numpy as np

from env import TermiteEnv, EnvConfig
from networks import ActorCritic, ActorCriticCNN
from train import make_train, run_training, evaluate_episode, TrainConfig
from visualize import render_state, render_trajectory, plot_training_metrics


def parse_args():
    p = argparse.ArgumentParser(description="Termite Pyramid Construction")

    # Environment
    p.add_argument("--grid_w", type=int, default=20)
    p.add_argument("--grid_h", type=int, default=12)
    p.add_argument("--num_agents", type=int, default=8)
    p.add_argument("--pyramid_base", type=int, default=11)
    p.add_argument("--pyramid_height", type=int, default=6)
    p.add_argument("--max_steps", type=int, default=500)

    # Training
    p.add_argument("--num_envs", type=int, default=64)
    p.add_argument("--num_steps", type=int, default=128)
    p.add_argument("--num_updates", type=int, default=500)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy_coef", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use_cnn", action="store_true")
    p.add_argument("--hidden_dim", type=int, default=256)

    # Eval / viz
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--render_gif", action="store_true")
    p.add_argument("--no_train", action="store_true")

    return p.parse_args()


def main():
    args = parse_args()

    env_config = EnvConfig(
        grid_width=args.grid_w,
        grid_height=args.grid_h,
        num_agents=args.num_agents,
        pyramid_base_width=args.pyramid_base,
        pyramid_height=args.pyramid_height,
        max_steps=args.max_steps,
    )
    train_config = TrainConfig(
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        num_updates=args.num_updates,
        lr=args.lr,
        entropy_coef=args.entropy_coef,
        seed=args.seed,
        use_cnn=args.use_cnn,
        hidden_dim=args.hidden_dim,
    )

    env = TermiteEnv(env_config)
    print(f"Termite Construction Environment")
    print(f"  Grid: {env_config.grid_width}x{env_config.grid_height}")
    print(f"  Agents: {env_config.num_agents}")
    print(f"  Pyramid: base={env_config.pyramid_base_width}, height={env_config.pyramid_height}")
    print(f"  Target blocks: {env.total_target_blocks}")
    print(f"  Obs dim: {env_config.obs_dim}")
    print(f"  Action space: {env_config.num_move_actions} moves x {env_config.num_messages} msgs = {env_config.total_actions}")
    print()

    # Build network (for eval)
    if train_config.use_cnn:
        network = ActorCriticCNN(
            num_actions=env_config.num_move_actions,
            num_messages=env_config.num_messages,
            patch_size=env_config.patch_size,
            hidden_dim=train_config.hidden_dim,
        )
    else:
        network = ActorCritic(
            num_actions=env_config.num_move_actions,
            num_messages=env_config.num_messages,
            hidden_dim=train_config.hidden_dim,
        )

    # ---- Training ----
    if not args.eval_only and not args.no_train:
        print(f"Training: {train_config.num_updates} updates, "
              f"{train_config.num_envs} envs, "
              f"{train_config.num_steps} steps/rollout")
        print(f"  Total transitions/update: "
              f"{train_config.num_envs * env_config.num_agents * train_config.num_steps:,}")
        print()

        print("Compiling (first chunk will be slow)...")
        t0 = time.time()
        train_state, metrics_np = run_training(env, train_config)
        t1 = time.time()
        print(f"\nTraining complete in {t1 - t0:.1f}s")
        print()

        # Print summary
        print(f"Final mean reward:  {metrics_np['mean_reward'][-1]:.3f}")
        print(f"Final mean correct: {metrics_np['mean_correct'][-1]:.1f} / {env.total_target_blocks}")
        print(f"Final entropy:      {metrics_np['entropy'][-1]:.3f}")

        # Save
        plot_training_metrics(metrics_np, "training_curves.png")
        with open("params.pkl", "wb") as f:
            pickle.dump(jax.device_get(train_state.params), f)
        print("Saved params.pkl and training_curves.png")
        params = train_state.params

    elif args.checkpoint:
        with open(args.checkpoint, "rb") as f:
            params = pickle.load(f)
        params = jax.device_put(params)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        # Random init for quick test
        rng = jax.random.PRNGKey(0)
        dummy = jnp.zeros((1, env_config.obs_dim))
        params = network.init(rng, dummy)
        print("Using random params (no training)")

    # ---- Evaluation ----
    print("\nRunning evaluation episode...")
    eval_key = jax.random.PRNGKey(123)
    states = evaluate_episode(env, params, network, eval_key)
    final = states[-1]
    print(f"  Episode length: {len(states) - 1}")
    print(f"  Final correct:  {int(final.total_correct)} / {env.total_target_blocks}")
    print(f"  Done: {bool(final.done)}")

    # Render final state
    import matplotlib
    matplotlib.use("Agg")
    fig = render_state(final, env, title="Final State")
    fig.savefig("final_state.png", dpi=150, bbox_inches="tight")
    print("Saved final_state.png")

    # GIF
    if args.render_gif:
        render_trajectory(states, env, "trajectory.gif", interval=150)


if __name__ == "__main__":
    main()
