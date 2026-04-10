# Termite Build

Multi-agent reinforcement learning system where termite robots learn cooperative 3D pyramid construction using JAX/Flax and PPO (IPPO with parameter sharing).

## Architecture

- `env3d.py` — 3D voxel environment (JAX-pure, vmappable). Grid axes: `grid[z, x, y]`, z=0 is ceiling, gravity pulls toward high z. Agents pick up blocks from source walls (x=0, x=grid_x-1) and place them on a target pyramid.
- `networks.py` — Actor-critic network with separate action head (9 moves) and message head (16 messages). MLP (`ActorCritic`) or CNN (`ActorCriticCNN`) variants.
- `train.py` — PureJaxRL-style PPO loop. Entire rollout + update compiles to a single XLA program via `jax.jit` + `lax.scan`. Runs chunked updates for live progress logging.
- `run3d.py` — Entry point with CLI args for grid size, pyramid params, training hyperparams.
- `visualize3d.py` — 3D matplotlib rendering and layer slice visualization.
- `env.py` / `run.py` / `visualize.py` — Original 2D environment (kept for reference).

## Environment Setup

JAX GPU requires Linux. On Windows, use WSL2 with GPU passthrough:

```bash
# From Windows PowerShell (one-time):
wsl -d Ubuntu

# Inside WSL:
pip3 install --break-system-packages jax[cuda12] flax optax matplotlib numpy
```

Do NOT install NVIDIA drivers inside WSL — GPU access comes from the host driver automatically.

## Running Training

```bash
# Inside WSL Ubuntu:
cd ~/termite-build

# Small run (3 min, 10 blocks):
python3 run3d.py --grid_x 10 --grid_y 10 --grid_z 6 --pyramid_base 3 --pyramid_height 2 --max_steps 500 --num_envs 128 --num_updates 3000 --entropy_coef 0.03

# Large run (60 min, 84 blocks):
python3 run3d.py --grid_x 20 --grid_y 20 --grid_z 12 --pyramid_base 7 --pyramid_height 4 --num_agents 16 --max_steps 2000 --num_envs 256 --num_updates 10000 --hidden_dim 512 --entropy_coef 0.03

# Eval only from checkpoint:
python3 run3d.py --eval_only --checkpoint params3d.pkl
```

## Key Hyperparameters

- `num_envs` — parallel environments (256 fits RTX 5070 Ti 16GB easily)
- `num_updates` — PPO update iterations
- `hidden_dim` — network width (256 for small, 512 for large pyramids)
- `entropy_coef` — exploration coefficient (0.03 works well)
- `max_steps` — episode length (scale with pyramid complexity)
- Pyramid blocks = sum of squares: base 7, height 4 = 7x7 + 5x5 + 3x3 + 1x1 = 84

## Latest Results (2026-04-09)

Large pyramid (7-base, 4-layer, 84 blocks):
- 10,000 updates, 256 envs, 16 agents, hidden_dim=512
- Training: ~40/84 correct blocks on average across envs
- Eval: **84/84 (100%) in 856 steps**
- GPU: RTX 5070 Ti, ~2.8 upd/s, 60 min total

## Output Files

- `params3d.pkl` — trained model weights
- `training_curves_3d.png` — reward/loss/entropy plots
- `final_state_3d.png` — 3D render of eval result
- `layers_3d.png` — layer-by-layer slice view
