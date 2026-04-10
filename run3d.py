#!/usr/bin/env python3
"""
3D Termite Construction — Entry Point
======================================
python3 run3d.py                           # defaults
python3 run3d.py --num_updates 2000 --num_envs 64
python3 run3d.py --eval_only --checkpoint params3d.pkl
"""

import argparse, time, pickle
import jax, jax.numpy as jnp, numpy as np

from env3d import TermiteEnv3D, EnvConfig3D
from networks import ActorCritic, ActorCriticCNN
from train import run_training, evaluate_episode, TrainConfig
from visualize3d import render_state_3d, render_layer_slices, plot_training_metrics


def parse_args():
    p = argparse.ArgumentParser(description="3D Termite Pyramid Construction")
    p.add_argument("--grid_x", type=int, default=12)
    p.add_argument("--grid_y", type=int, default=12)
    p.add_argument("--grid_z", type=int, default=8)
    p.add_argument("--num_agents", type=int, default=8)
    p.add_argument("--pyramid_base", type=int, default=5)
    p.add_argument("--pyramid_height", type=int, default=3)
    p.add_argument("--max_steps", type=int, default=750)

    p.add_argument("--num_envs", type=int, default=64)
    p.add_argument("--num_steps", type=int, default=128)
    p.add_argument("--num_updates", type=int, default=1000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy_coef", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden_dim", type=int, default=256)

    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--no_train", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    ec = EnvConfig3D(
        grid_x=args.grid_x, grid_y=args.grid_y, grid_z=args.grid_z,
        num_agents=args.num_agents,
        pyramid_base=args.pyramid_base, pyramid_height=args.pyramid_height,
        max_steps=args.max_steps,
    )
    tc = TrainConfig(
        num_envs=args.num_envs, num_steps=args.num_steps,
        num_updates=args.num_updates, lr=args.lr,
        entropy_coef=args.entropy_coef, seed=args.seed,
        hidden_dim=args.hidden_dim,
    )

    env = TermiteEnv3D(ec)

    print("3D Termite Construction Environment")
    print(f"  Grid: {ec.grid_x}x{ec.grid_y}x{ec.grid_z}")
    print(f"  Agents: {ec.num_agents}")
    print(f"  Pyramid: {ec.pyramid_base}x{ec.pyramid_base} base, {ec.pyramid_height} layers")
    print(f"  Target blocks: {env.total_target_blocks}")
    print(f"  Obs dim: {ec.obs_dim}")
    print(f"  Action space: {ec.num_move_actions} moves x {ec.num_messages} msgs = {ec.total_actions}")
    print()

    network = ActorCritic(
        num_actions=ec.num_move_actions,
        num_messages=ec.num_messages,
        hidden_dim=tc.hidden_dim,
    )

    if not args.eval_only and not args.no_train:
        print(f"Training: {tc.num_updates} updates, {tc.num_envs} envs, "
              f"{tc.num_steps} steps/rollout")
        print(f"  Transitions/update: "
              f"{tc.num_envs * ec.num_agents * tc.num_steps:,}")
        print()

        print("Compiling (first chunk will be slow)...")
        t0 = time.time()
        train_state, metrics_np = run_training(env, tc)
        t1 = time.time()
        print(f"\nTraining complete in {t1 - t0:.1f}s\n")

        print(f"Final mean reward:  {metrics_np['mean_reward'][-1]:.3f}")
        print(f"Final mean correct: {metrics_np['mean_correct'][-1]:.1f} / {env.total_target_blocks}")
        print(f"Final entropy:      {metrics_np['entropy'][-1]:.3f}")

        plot_training_metrics(metrics_np, "training_curves_3d.png",
                              total_target=env.total_target_blocks)
        with open("params3d.pkl", "wb") as f:
            pickle.dump(jax.device_get(train_state.params), f)
        print("Saved params3d.pkl and training_curves_3d.png")
        params = train_state.params

    elif args.checkpoint:
        with open(args.checkpoint, "rb") as f:
            params = pickle.load(f)
        params = jax.device_put(params)
        print(f"Loaded: {args.checkpoint}")
    else:
        rng = jax.random.PRNGKey(0)
        params = network.init(rng, jnp.zeros((1, ec.obs_dim)))
        print("Using random params (no training)")

    # ---- Eval ----
    print("\nRunning evaluation episode...")
    states = evaluate_episode(env, params, network, jax.random.PRNGKey(123))
    final = states[-1]
    print(f"  Episode length: {len(states) - 1}")
    print(f"  Final correct:  {int(final.total_correct)} / {env.total_target_blocks}")

    import matplotlib
    matplotlib.use("Agg")

    fig = render_state_3d(final, env, title="Final State (3D)")
    fig.savefig("final_state_3d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved final_state_3d.png")

    render_layer_slices(final, env, "layers_3d.png")


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    main()
