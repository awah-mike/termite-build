"""
3D Visualization for Termite Construction
==========================================
Voxel rendering using matplotlib Axes3D.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from env3d import TermiteEnv3D, EnvState3D


AGENT_COLORS = [
    "#1E88E5", "#D81B60", "#FFC107", "#004D40",
    "#7B1FA2", "#E65100", "#00ACC1", "#6D4C41",
]


def render_state_3d(state, env, ax=None, title="", elev=25, azim=-50):
    """Render a 3D voxel view of the environment."""
    cfg = env.cfg
    Z, X, Y = cfg.grid_z, cfg.grid_x, cfg.grid_y
    target = np.array(env.target)
    source_mask = np.array(env.source_mask)
    grid = np.array(state.grid)
    agent_pos = np.array(state.agent_pos)
    carrying = np.array(state.agent_carrying)

    if ax is None:
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure

    # Build colour arrays — axes for voxels are (x, y, z) but our grid is (z, x, y)
    # Transpose so we index as voxels[x, y, z]
    grid_t = grid.transpose(1, 2, 0)       # (X, Y, Z)
    target_t = target.transpose(1, 2, 0)

    filled = grid_t.astype(bool)
    colors = np.empty(grid_t.shape, dtype=object)
    alphas = np.zeros(grid_t.shape)

    for xi in range(X):
        for yi in range(Y):
            for zi in range(Z):
                if grid_t[xi, yi, zi]:
                    if target_t[xi, yi, zi]:
                        colors[xi, yi, zi] = "#4CAF50"  # correct
                    else:
                        colors[xi, yi, zi] = "#F44336"  # wrong
                    alphas[xi, yi, zi] = 0.9

    # Draw target outline as translucent voxels
    target_only = target_t.astype(bool) & ~filled
    filled_combined = filled | target_only
    for xi in range(X):
        for yi in range(Y):
            for zi in range(Z):
                if target_only[xi, yi, zi]:
                    colors[xi, yi, zi] = "#BDBDBD"
                    alphas[xi, yi, zi] = 0.15

    # Render voxels
    face_colors = np.zeros((*grid_t.shape, 4))
    for xi in range(X):
        for yi in range(Y):
            for zi in range(Z):
                if filled_combined[xi, yi, zi] and colors[xi, yi, zi] is not None:
                    c = plt.matplotlib.colors.to_rgba(colors[xi, yi, zi])
                    face_colors[xi, yi, zi] = (*c[:3], alphas[xi, yi, zi])

    ax.voxels(filled_combined, facecolors=face_colors, edgecolor="#00000020", linewidth=0.3)

    # Draw agents as scatter points
    for i in range(cfg.num_agents):
        az, axx, ay = agent_pos[i]
        color = AGENT_COLORS[i % len(AGENT_COLORS)]
        marker = "s" if carrying[i] else "o"
        size = 80 if carrying[i] else 50
        # voxel axes: x=grid_x, y=grid_y, z=grid_z
        ax.scatter(axx + 0.5, ay + 0.5, az + 0.5, s=size, c=color,
                   marker=marker, edgecolors="white", linewidths=1, zorder=10,
                   depthshade=True)

    # Labels
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z (height)")
    ax.set_xlim(0, X)
    ax.set_ylim(0, Y)
    ax.set_zlim(0, Z)
    ax.invert_zaxis()  # ground (high z) at bottom
    ax.view_init(elev=elev, azim=azim)

    step = int(state.step_count)
    correct = int(state.total_correct)
    total = env.total_target_blocks
    pct = 100 * correct / max(total, 1)
    info = f"Step {step}/{cfg.max_steps}  |  {correct}/{total} blocks ({pct:.0f}%)"
    if bool(state.done):
        info += "  |  DONE"
    if title:
        info = f"{title}\n{info}"
    ax.set_title(info, fontsize=10)

    return fig


def render_layer_slices(state, env, save_path="layers_3d.png"):
    """Render each z-layer as a 2D grid slice (bird's-eye view)."""
    cfg = env.cfg
    Z, X, Y = cfg.grid_z, cfg.grid_x, cfg.grid_y
    target = np.array(env.target)
    grid = np.array(state.grid)
    agent_pos = np.array(state.agent_pos)

    # Only show layers that have target or blocks
    active = []
    for z in range(Z):
        if np.any(target[z]) or np.any(grid[z]):
            active.append(z)
    if not active:
        active = [Z - 1]

    n = len(active)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if rows * cols == 1:
        axes = np.array([[axes]])
    axes = np.atleast_2d(axes)

    for idx, z in enumerate(active):
        r, c_idx = divmod(idx, cols)
        ax = axes[r, c_idx]

        img = np.ones((X, Y, 3))
        for xi in range(X):
            for yi in range(Y):
                if target[z, xi, yi]:
                    img[xi, yi] = [0.88, 0.88, 0.88]
                if grid[z, xi, yi]:
                    if target[z, xi, yi]:
                        img[xi, yi] = [0.30, 0.69, 0.31]
                    else:
                        img[xi, yi] = [0.96, 0.26, 0.21]

        ax.imshow(img, origin="upper")
        ax.set_title(f"Z={z} ({'ground' if z == Z - 1 else f'layer {Z - 1 - z}'})", fontsize=9)

        # Agents at this z level
        for i in range(cfg.num_agents):
            if agent_pos[i, 0] == z:
                color = AGENT_COLORS[i % len(AGENT_COLORS)]
                ax.scatter(agent_pos[i, 2], agent_pos[i, 1], s=60, c=color,
                           edgecolors="white", linewidths=1, zorder=5)

        ax.set_xticks(range(Y))
        ax.set_yticks(range(X))
        ax.set_xticklabels(range(Y), fontsize=5)
        ax.set_yticklabels(range(X), fontsize=5)

    # Hide unused axes
    for idx in range(len(active), rows * cols):
        r, c_idx = divmod(idx, cols)
        axes[r, c_idx].axis("off")

    correct = int(state.total_correct)
    total = env.total_target_blocks
    fig.suptitle(f"Layer slices  |  {correct}/{total} blocks", fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")


def plot_training_metrics(metrics, save_path="training_curves_3d.png", total_target=35):
    """Plot training curves."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    steps = np.arange(len(metrics["mean_reward"]))

    axes[0, 0].plot(steps, metrics["mean_reward"], color="#1E88E5")
    axes[0, 0].set_title("Mean Episode Reward")
    axes[0, 0].set_xlabel("Update")

    axes[0, 1].plot(steps, metrics["mean_correct"], color="#4CAF50")
    axes[0, 1].axhline(total_target, color="gray", ls="--", label=f"Target ({total_target})")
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
    print(f"Saved {save_path}")
