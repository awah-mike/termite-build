# Termite Build — GPU Setup Context

## What This Project Is

A multi-agent reinforcement learning project where termite-like robots learn to collaboratively build a 3D pyramid in a voxel grid. Built with JAX/Flax, uses Independent PPO with parameter sharing across all agents. Key features:
- Local-only observations (5x5x5 patches, no global view)
- Learned discrete messages between agents (16-word vocabulary)
- Pheromone trails for stigmergic communication
- Block foraging from source walls
- Gravity physics
- Reward shaping by pyramid layer height

## What Needs To Happen

I need to run GPU-accelerated training on this Windows machine (RTX 5070 Ti, CUDA 13.2). JAX GPU only works on Linux, so we need WSL2 with GPU passthrough.

## Current State of This Machine

- Windows with an NVIDIA RTX 5070 Ti (confirmed via `nvidia-smi`, CUDA 13.2)
- Python 3.12 and 3.14 are installed on the Windows side but JAX CUDA doesn't work on native Windows
- WSL may or may not be installed — check with `wsl --status`
- The repo has been cloned to `C:\Users\che\termite-build` on the Windows side
- The Windows Python packages are in a broken state (jax/jaxlib version mismatch) — ignore them, we'll work in WSL

## The GitHub Repo

```
https://github.com/awah-mike/termite-build.git
```

Contains: env.py (2D), env3d.py (3D), networks.py, train.py, visualize.py, visualize3d.py, run.py (2D), run3d.py (3D), requirements.txt

## Setup Steps Needed

1. **Get WSL2 working with GPU access:**
   - Install WSL if not present: `wsl --install` (from PowerShell as admin)
   - After WSL is set up, verify GPU: `nvidia-smi` from inside WSL
   - WSL2 on recent Windows + NVIDIA drivers should have GPU passthrough automatically

2. **Install dependencies in WSL:**
   ```bash
   sudo apt update && sudo apt install -y python3 python3-pip git
   git clone https://github.com/awah-mike/termite-build.git
   cd termite-build
   pip3 install --break-system-packages jax[cuda12] flax optax matplotlib numpy
   ```

3. **Verify GPU is visible to JAX:**
   ```bash
   python3 -c "import jax; print(jax.devices())"
   ```
   Should show `[CudaDevice(id=0)]` not `[CpuDevice(id=0)]`

4. **Run the training:**
   ```bash
   python3 run3d.py --grid_x 10 --grid_y 10 --grid_z 6 --pyramid_base 3 --pyramid_height 2 --max_steps 500 --num_envs 128 --num_updates 3000 --entropy_coef 0.03
   ```

5. **If CUDA version issues arise:** The machine has CUDA 13.2 which is very new. If `jax[cuda12]` doesn't work, try:
   - `pip3 install jax[cuda12_local]` (uses local CUDA instead of bundled)
   - Or install the CUDA toolkit in WSL: `sudo apt install -y nvidia-cuda-toolkit`
   - Check CUDA version in WSL: `nvcc --version`

## What Success Looks Like

Training output with GPU should show:
- No "Falling back to cpu" message
- Speed of 5-50+ upd/s (vs 0.3 upd/s on CPU)
- `correct` metric climbing toward 10/10 over 3000 updates
- Saves `params3d.pkl`, `training_curves_3d.png`, `final_state_3d.png`, `layers_3d.png`

## Troubleshooting

- **jax/jaxlib version mismatch**: `pip3 install --upgrade jax[cuda12] jaxlib flax optax`
- **CUDA not found in WSL**: Make sure Windows NVIDIA driver is recent (595+), WSL2 gets CUDA automatically from the host driver — do NOT install NVIDIA drivers inside WSL
- **`nvidia-smi` not found in WSL**: The driver might need a WSL restart: `wsl --shutdown` from PowerShell, then reopen WSL
- **Python not found**: Use `python3` not `python` on Ubuntu WSL
