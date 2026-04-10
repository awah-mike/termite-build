"""
Visualization for Termite Construction
=======================================
Matplotlib-based rendering of environment states.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from env import TermiteEnv, EnvState, EnvConfig
import jax.numpy as jnp


# Colour palette
COL_EMPTY = "#F5F5F5"
COL_TARGET = "#E0E0E0"
COL_BLOCK_CORRECT = "#4CAF50"
COL_BLOCK_WRONG = "#F44336"
COL_SOURCE = "#B3E5FC"
COL_PHEROMONE = "#FFF176"
AGENT_COLORS = [
    "#1E88E5", "#D81B60", "#FFC107", "#004D40",
    "#7B1FA2", "#E65100", "#00ACC1", "#6D4C41",
]
MSG_CMAP = plt.cm.Set3


def render_state(
    state: EnvState,
    env: TermiteEnv,
    ax=None,
    show_pheromones: bool = True,
    show_messages: bool = True,
    title: str = "",
):
    """Render a single environment state."""
    cfg = env.cfg
    H, W = cfg.grid_height, cfg.grid_width
    target = np.array(env.target)
    source_mask = np.array(env.source_mask)

    grid = np.array(state.grid)
    agent_pos = np.array(state.agent_pos)
    carrying = np.array(state.agent_carrying)
    pheromones = np.array(state.pheromones)
    messages = np.array(state.messages)

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    else:
        fig = ax.figure

    # ---- background ----
    img = np.ones((H, W, 3))  # white

    # Target cells (light gray)
    for r in range(H):
        for c in range(W):
            if target[r, c]:
                img[r, c] = np.array([0.88, 0.88, 0.88])

    # Source columns
    for r in range(H):
        for c in range(W):
            if source_mask[r, c]:
                img[r, c] = np.array([0.70, 0.90, 0.99])

    # Pheromone overlay
    if show_pheromones:
        phero_norm = np.clip(pheromones / 5.0, 0, 1)
        for r in range(H):
            for c in range(W):
                if phero_norm[r, c] > 0.01 and not grid[r, c]:
                    alpha = phero_norm[r, c] * 0.4
                    yellow = np.array([1.0, 0.96, 0.46])
                    img[r, c] = img[r, c] * (1 - alpha) + yellow * alpha

    # Blocks
    for r in range(H):
        for c in range(W):
            if grid[r, c]:
                if target[r, c]:
                    img[r, c] = np.array([0.30, 0.69, 0.31])  # green
                else:
                    img[r, c] = np.array([0.96, 0.26, 0.21])  # red

    ax.imshow(img, origin="upper", interpolation="nearest", aspect="equal")

    # Grid lines
    for r in range(H + 1):
        ax.axhline(r - 0.5, color="#BDBDBD", linewidth=0.5)
    for c in range(W + 1):
        ax.axvline(c - 0.5, color="#BDBDBD", linewidth=0.5)

    # Target outline
    for r in range(H):
        for c in range(W):
            if target[r, c]:
                ax.add_patch(plt.Rectangle(
                    (c - 0.5, r - 0.5), 1, 1,
                    fill=False, edgecolor="#9E9E9E", linewidth=1.0, linestyle="--"
                ))

    # ---- agents ----
    for i in range(cfg.num_agents):
        r, c = agent_pos[i]
        color = AGENT_COLORS[i % len(AGENT_COLORS)]

        # Agent dot
        marker = "s" if carrying[i] else "o"
        size = 120 if carrying[i] else 80
        ax.scatter(c, r, s=size, c=color, marker=marker, edgecolors="white",
                   linewidths=1.5, zorder=10)

        # Agent label
        ax.text(c, r - 0.35, str(i), ha="center", va="center",
                fontsize=6, fontweight="bold", color=color, zorder=11)

        # Message indicator
        if show_messages:
            msg = messages[i]
            msg_color = MSG_CMAP(msg / max(cfg.num_messages - 1, 1))
            ax.add_patch(plt.Circle(
                (c + 0.3, r - 0.3), 0.12,
                color=msg_color, zorder=9, ec="gray", linewidth=0.3
            ))

    # ---- annotations ----
    step = int(state.step_count)
    correct = int(state.total_correct)
    total = env.total_target_blocks
    pct = 100 * correct / max(total, 1)

    info_text = f"Step {step}/{cfg.max_steps}  |  {correct}/{total} blocks ({pct:.0f}%)"
    if bool(state.done):
        info_text += "  |  DONE"
    if title:
        info_text = f"{title}\n{info_text}"

    ax.set_title(info_text, fontsize=10, pad=8)
    ax.set_xticks(range(W))
    ax.set_yticks(range(H))
    ax.set_xticklabels(range(W), fontsize=6)
    ax.set_yticklabels(range(H), fontsize=6)

    # Legend
    legend_items = [
        mpatches.Patch(color=COL_TARGET, label="Target"),
        mpatches.Patch(color=COL_BLOCK_CORRECT, label="Correct block"),
        mpatches.Patch(color=COL_BLOCK_WRONG, label="Wrong block"),
        mpatches.Patch(color=COL_SOURCE, label="Source"),
    ]
    ax.legend(handles=legend_items, loc="upper left", fontsize=7,
              framealpha=0.8, ncol=2)

    return fig


def render_trajectory(
    states: list,
    env: TermiteEnv,
    save_path: str = "trajectory.gif",
    interval: int = 200,
    max_frames: int = 200,
):
    """Render a list of states as a GIF animation."""
    from matplotlib.animation import FuncAnimation

    # Subsample if too many frames
    if len(states) > max_frames:
        step = len(states) // max_frames
        states = states[::step]

    fig, ax = plt.subplots(1, 1, figsize=(12, 7))

    def _update(frame_idx):
        ax.clear()
        render_state(states[frame_idx], env, ax=ax, title=f"Frame {frame_idx}")

    anim = FuncAnimation(fig, _update, frames=len(states), interval=interval)
    anim.save(save_path, writer="pillow")
    plt.close(fig)
    print(f"Saved animation to {save_path}")


def plot_training_metrics(metrics: dict, save_path: str = "training_curves.png"):
    """Plot training curves from the metrics dict returned by train()."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    steps = np.arange(len(metrics["mean_reward"]))

    axes[0, 0].plot(steps, metrics["mean_reward"], color="#1E88E5")
    axes[0, 0].set_title("Mean Episode Reward")
    axes[0, 0].set_xlabel("Update")

    axes[0, 1].plot(steps, metrics["mean_correct"], color="#4CAF50")
    axes[0, 1].axhline(36, color="gray", linestyle="--", label="Target (36)")
    axes[0, 1].set_title("Mean Correct Blocks")
    axes[0, 1].set_xlabel("Update")
    axes[0, 1].legend()

    axes[1, 0].plot(steps, metrics["policy_loss"], color="#D81B60", label="Policy")
    axes[1, 0].plot(steps, metrics["value_loss"], color="#FFC107", label="Value")
    axes[1, 0].set_title("Losses")
    axes[1, 0].set_xlabel("Update")
    axes[1, 0].legend()

    axes[1, 1].plot(steps, metrics["entropy"], color="#7B1FA2")
    axes[1, 1].set_title("Policy Entropy")
    axes[1, 1].set_xlabel("Update")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved training curves to {save_path}")
