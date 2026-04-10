"""
Termite Construction Environment
================================
2D grid-based multi-agent environment where termite-like robots
learn to collaboratively build a pyramid through:
  - Local observations only (no global view)
  - Learned discrete messages between nearby agents
  - Block foraging from source locations
  - Pheromone trails (stigmergy) for indirect communication
  - Gravity and structural constraints
  - Reward shaping by pyramid layer height
"""

import jax
import jax.numpy as jnp
from jax import lax
from typing import NamedTuple, Tuple
from functools import partial
from dataclasses import dataclass
import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EnvConfig:
    # Grid
    grid_width: int = 20
    grid_height: int = 12

    # Agents
    num_agents: int = 8

    # Observation
    obs_radius: int = 3  # -> (2*3+1)=7x7 local patch

    # Pyramid
    pyramid_base_width: int = 11   # odd, centred
    pyramid_height: int = 6

    # Source columns (infinite block supply)
    source_cols: tuple = (0, 1, 18, 19)

    # Communication
    num_messages: int = 16  # discrete message vocabulary

    # Actions: noop / up / down / left / right / pickup / place
    num_move_actions: int = 7

    # Pheromones
    pheromone_decay: float = 0.95
    pheromone_deposit: float = 1.0

    # Rewards
    correct_place_reward: float = 5.0
    wrong_place_penalty: float = -0.01   # ongoing per wrong block (mild)
    layer_bonus: float = 10.0
    completion_bonus: float = 100.0
    step_penalty: float = -0.002
    # Shaping rewards (guide agents toward useful behavior)
    pickup_reward: float = 0.2          # reward for picking up a block
    approach_reward: float = 0.02       # per-step reward for moving toward goal
    place_any_reward: float = 0.05      # small reward for placing anywhere (encourages trying)

    # Episode length
    max_steps: int = 500

    # Derived ---
    @property
    def patch_size(self) -> int:
        return 2 * self.obs_radius + 1

    @property
    def obs_dim(self) -> int:
        p = self.patch_size ** 2
        return 4 * p + 3  # 4 channels + carrying + norm_row + norm_col

    @property
    def total_actions(self) -> int:
        return self.num_move_actions * self.num_messages


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class EnvState(NamedTuple):
    grid: jnp.ndarray            # (H, W) int32   block occupancy
    agent_pos: jnp.ndarray       # (N, 2) int32   (row, col)
    agent_carrying: jnp.ndarray  # (N,)   bool
    pheromones: jnp.ndarray      # (H, W) float32
    messages: jnp.ndarray        # (N,)   int32   last emitted message
    step_count: jnp.ndarray      # ()     int32
    completed_layers: jnp.ndarray  # (pyramid_height,) bool
    total_correct: jnp.ndarray   # ()     int32
    done: jnp.ndarray            # ()     bool


# ---------------------------------------------------------------------------
# Pure helper functions (module-level, no `self`)
# ---------------------------------------------------------------------------

def _apply_gravity(grid: jnp.ndarray) -> jnp.ndarray:
    """Settle all blocks to the bottom of each column."""
    H = grid.shape[0]

    def _settle_col(col):
        n = jnp.sum(col)
        return jnp.where(jnp.arange(H) >= H - n, 1, 0).astype(col.dtype)

    return jax.vmap(_settle_col)(grid.T).T  # vmap over columns


def _apply_single_action(
    state: EnvState,
    agent_idx: jnp.ndarray,
    move_actions: jnp.ndarray,
    source_col_set: jnp.ndarray,
    H: int,
    W: int,
) -> EnvState:
    """Apply one agent's movement / pickup / place action."""
    action = move_actions[agent_idx]
    r = state.agent_pos[agent_idx, 0]
    c = state.agent_pos[agent_idx, 1]
    carrying = state.agent_carrying[agent_idx]

    # ---- movement (actions 0-4) ----
    dr = jnp.array([0, -1, 1, 0, 0, 0, 0], dtype=jnp.int32)
    dc = jnp.array([0, 0, 0, -1, 1, 0, 0], dtype=jnp.int32)
    new_r = jnp.clip(r + dr[action], 0, H - 1)
    new_c = jnp.clip(c + dc[action], 0, W - 1)
    is_move = action <= 4
    final_r = jnp.where(is_move, new_r, r)
    final_c = jnp.where(is_move, new_c, c)
    new_pos = state.agent_pos.at[agent_idx].set(jnp.array([final_r, final_c]))
    state = state._replace(agent_pos=new_pos)

    # Re-read position after move
    r = state.agent_pos[agent_idx, 0]
    c = state.agent_pos[agent_idx, 1]

    # ---- pick up (action 5) ----
    is_pickup = action == 5
    col_data = state.grid[:, c]
    col_height = jnp.sum(col_data)
    has_blocks = col_height > 0
    top_row = jnp.clip(H - col_height, 0, H - 1)  # row of topmost block

    is_source = jnp.any(source_col_set == c)
    can_pickup = is_pickup & ~carrying & (has_blocks | is_source)

    # Remove the top block (not from source – source is infinite)
    remove = can_pickup & has_blocks & ~is_source
    new_grid = state.grid.at[top_row, c].set(
        jnp.where(remove, 0, state.grid[top_row, c])
    )
    new_carrying = state.agent_carrying.at[agent_idx].set(
        jnp.where(can_pickup, True, carrying)
    )
    state = state._replace(grid=new_grid, agent_carrying=new_carrying)

    # Gravity after pickup
    state = state._replace(grid=_apply_gravity(state.grid))

    # ---- place (action 6) ----
    is_place = action == 6
    carrying = state.agent_carrying[agent_idx]  # re-read
    col_data = state.grid[:, c]
    col_height = jnp.sum(col_data)
    place_row = jnp.clip(H - 1 - col_height, 0, H - 1)
    not_source = ~jnp.any(source_col_set == c)
    can_place = is_place & carrying & (col_height < H) & not_source

    new_grid = state.grid.at[place_row, c].set(
        jnp.where(can_place, 1, state.grid[place_row, c])
    )
    new_carrying = state.agent_carrying.at[agent_idx].set(
        jnp.where(can_place, False, state.agent_carrying[agent_idx])
    )
    state = state._replace(grid=new_grid, agent_carrying=new_carrying)

    return state


# ---------------------------------------------------------------------------
# Environment class
# ---------------------------------------------------------------------------

class TermiteEnv:
    """Termite pyramid-construction environment (fully JAX-compatible)."""

    def __init__(self, config: EnvConfig | None = None):
        self.cfg = config or EnvConfig()
        c = self.cfg

        # Pre-compute numpy masks (converted to jax inside traced fns)
        self.target = self._make_target()
        self.source_mask = self._make_source_mask()
        self.target_layer_masks = self._make_layer_masks()
        self.layer_sizes = np.sum(self.target_layer_masks, axis=(1, 2)).astype(np.float32)
        self.total_target_blocks = int(np.sum(self.target))
        self.source_col_arr = np.array(c.source_cols, dtype=np.int32)

    # -- hash / eq so jit can cache on identity ---------
    def __hash__(self):
        return hash(id(self))

    def __eq__(self, other):
        return self is other

    # -- target / mask builders --------------------------
    def _make_target(self) -> np.ndarray:
        c = self.cfg
        t = np.zeros((c.grid_height, c.grid_width), dtype=np.int32)
        centre = c.grid_width // 2
        for layer in range(c.pyramid_height):
            w = c.pyramid_base_width - 2 * layer
            if w <= 0:
                break
            row = c.grid_height - 1 - layer
            start = centre - w // 2
            t[row, start:start + w] = 1
        return t

    def _make_source_mask(self) -> np.ndarray:
        c = self.cfg
        m = np.zeros((c.grid_height, c.grid_width), dtype=np.int32)
        for col in c.source_cols:
            m[:, col] = 1
        return m

    def _make_layer_masks(self) -> np.ndarray:
        c = self.cfg
        masks = np.zeros((c.pyramid_height, c.grid_height, c.grid_width), dtype=np.int32)
        centre = c.grid_width // 2
        for layer in range(c.pyramid_height):
            w = c.pyramid_base_width - 2 * layer
            if w <= 0:
                break
            row = c.grid_height - 1 - layer
            start = centre - w // 2
            masks[layer, row, start:start + w] = 1
        return masks

    # ------------------------------------------------------------------
    # reset
    # ------------------------------------------------------------------
    def reset(self, key: jnp.ndarray) -> EnvState:
        c = self.cfg
        H, W, N = c.grid_height, c.grid_width, c.num_agents

        key, pos_key = jax.random.split(key)
        cols = jax.random.randint(pos_key, (N,), 2, W - 2)
        rows = jnp.full((N,), H - 1, dtype=jnp.int32)
        agent_pos = jnp.stack([rows, cols], axis=-1)

        return EnvState(
            grid=jnp.zeros((H, W), dtype=jnp.int32),
            agent_pos=agent_pos,
            agent_carrying=jnp.zeros(N, dtype=jnp.bool_),
            pheromones=jnp.zeros((H, W), dtype=jnp.float32),
            messages=jnp.zeros(N, dtype=jnp.int32),
            step_count=jnp.int32(0),
            completed_layers=jnp.zeros(c.pyramid_height, dtype=jnp.bool_),
            total_correct=jnp.int32(0),
            done=jnp.bool_(False),
        )

    # ------------------------------------------------------------------
    # step
    # ------------------------------------------------------------------
    def step(
        self,
        state: EnvState,
        actions: jnp.ndarray,
        key: jnp.ndarray,
    ) -> Tuple[EnvState, jnp.ndarray, jnp.ndarray, jnp.ndarray, dict]:
        c = self.cfg
        H, W, N = c.grid_height, c.grid_width, c.num_agents

        # Convert pre-computed masks
        target = jnp.array(self.target)
        source_mask = jnp.array(self.source_mask)
        target_layer_masks = jnp.array(self.target_layer_masks)
        layer_sizes = jnp.array(self.layer_sizes)
        source_col_set = jnp.array(self.source_col_arr)

        # Decode combined action -> movement + message
        move_actions = actions // c.num_messages
        msg_actions = actions % c.num_messages
        state = state._replace(messages=msg_actions)

        # Snapshot pre-step state for shaping rewards
        prev_carrying = state.agent_carrying        # (N,)
        prev_pos = state.agent_pos                  # (N, 2)
        prev_grid_blocks = jnp.sum(state.grid)      # total blocks on grid

        # Process each agent sequentially (scan)
        def _process(carry, idx):
            s = _apply_single_action(carry, idx, move_actions, source_col_set, H, W)
            return s, None

        state, _ = lax.scan(_process, state, jnp.arange(N))

        # Final gravity pass (belt-and-suspenders)
        state = state._replace(grid=_apply_gravity(state.grid))

        # ---- pheromones ----
        deposit = jnp.zeros((H, W), dtype=jnp.float32)
        deposit = deposit.at[
            state.agent_pos[:, 0], state.agent_pos[:, 1]
        ].add(c.pheromone_deposit)
        new_phero = state.pheromones * c.pheromone_decay + deposit
        state = state._replace(pheromones=new_phero)

        # ---- shared rewards (construction progress) ----
        correct_now = jnp.sum(state.grid * target)
        delta_correct = correct_now - state.total_correct

        shared_reward = delta_correct.astype(jnp.float32) * c.correct_place_reward

        # Mild ongoing wrong-block penalty
        non_target_non_source = (1 - target) * (1 - source_mask)
        wrong_count = jnp.sum(state.grid * non_target_non_source)
        shared_reward = shared_reward + wrong_count.astype(jnp.float32) * c.wrong_place_penalty

        # Layer completion bonus
        layer_filled = jnp.sum(
            state.grid[None, :, :] * target_layer_masks, axis=(1, 2)
        ).astype(jnp.float32)
        layers_complete = layer_filled >= layer_sizes
        newly_complete = layers_complete & ~state.completed_layers
        layer_weights = jnp.arange(1, c.pyramid_height + 1, dtype=jnp.float32)
        shared_reward = shared_reward + jnp.sum(
            newly_complete.astype(jnp.float32) * c.layer_bonus * layer_weights
        )

        # Completion bonus
        pyramid_done = correct_now >= self.total_target_blocks
        shared_reward = shared_reward + jnp.where(
            pyramid_done & ~state.done, c.completion_bonus, 0.0
        )

        # Step penalty
        shared_reward = shared_reward + c.step_penalty

        # ---- per-agent shaping rewards ----
        # Pyramid centre column
        pyramid_centre = jnp.float32(W // 2)

        # Source centre (average of source columns)
        source_centre = jnp.float32(
            (self.source_col_arr[0] + self.source_col_arr[-1]) / 2.0
        )

        def _agent_shaping(i):
            cur_c = state.agent_pos[i, 1].astype(jnp.float32)
            prev_c = prev_pos[i, 1].astype(jnp.float32)
            was_carrying = prev_carrying[i]
            now_carrying = state.agent_carrying[i]

            # Reward for picking up a block (transition: not carrying -> carrying)
            picked_up = ~was_carrying & now_carrying
            pickup_r = jnp.where(picked_up, c.pickup_reward, 0.0)

            # Reward for placing any block (transition: carrying -> not carrying)
            placed = was_carrying & ~now_carrying
            place_r = jnp.where(placed, c.place_any_reward, 0.0)

            # Approach reward: move toward goal
            # If carrying → goal is pyramid centre
            # If not carrying → goal is nearest source (col 1 or col 18)
            dist_to_left_src = jnp.abs(cur_c - 1.0)
            dist_to_right_src = jnp.abs(cur_c - (W - 2.0))
            nearest_src_dist = jnp.minimum(dist_to_left_src, dist_to_right_src)

            prev_dist_left = jnp.abs(prev_c - 1.0)
            prev_dist_right = jnp.abs(prev_c - (W - 2.0))
            prev_nearest_src = jnp.minimum(prev_dist_left, prev_dist_right)

            dist_to_pyramid = jnp.abs(cur_c - pyramid_centre)
            prev_dist_pyramid = jnp.abs(prev_c - pyramid_centre)

            # When carrying: reward getting closer to pyramid
            approach_carrying = (prev_dist_pyramid - dist_to_pyramid) * c.approach_reward
            # When not carrying: reward getting closer to source
            approach_empty = (prev_nearest_src - nearest_src_dist) * c.approach_reward

            approach_r = jnp.where(was_carrying, approach_carrying, approach_empty)

            return pickup_r + place_r + approach_r

        agent_shaping = jax.vmap(_agent_shaping)(jnp.arange(N))  # (N,)

        # ---- combine ----
        rewards = jnp.full(N, shared_reward, dtype=jnp.float32) + agent_shaping

        # Update bookkeeping
        new_step = state.step_count + 1
        done = (new_step >= c.max_steps) | pyramid_done
        state = state._replace(
            total_correct=correct_now,
            completed_layers=state.completed_layers | layers_complete,
            step_count=new_step,
            done=done,
        )

        # Observations
        obs = self.get_obs(state)

        dones = jnp.full(N, done)

        info = {
            "total_correct": correct_now,
            "wrong_blocks": wrong_count,
            "pyramid_complete": pyramid_done,
            "step": new_step,
        }
        return state, obs, rewards, dones, info

    # ------------------------------------------------------------------
    # observations
    # ------------------------------------------------------------------
    def get_obs(self, state: EnvState) -> jnp.ndarray:
        """Return (N, obs_dim) float32 observations."""
        c = self.cfg
        H, W, N, R = c.grid_height, c.grid_width, c.num_agents, c.obs_radius
        ps = c.patch_size
        target = jnp.array(self.target)

        # Build multi-channel grid: (4, H, W)
        grid_f = state.grid.astype(jnp.float32)
        target_f = target.astype(jnp.float32)
        phero_f = jnp.clip(state.pheromones / 5.0, 0.0, 1.0)

        # Agent + message channel
        msg_vals = (state.messages + 1).astype(jnp.float32) / (c.num_messages + 1)
        amg = jnp.zeros((H, W), dtype=jnp.float32)
        amg = amg.at[state.agent_pos[:, 0], state.agent_pos[:, 1]].add(msg_vals)

        channels = jnp.stack([grid_f, target_f, phero_f, amg], axis=0)  # (4,H,W)
        channels_pad = jnp.pad(channels, ((0, 0), (R, R), (R, R)))  # (4,H+2R,W+2R)

        def _obs_one(agent_idx):
            r = state.agent_pos[agent_idx, 0]
            col = state.agent_pos[agent_idx, 1]

            patch = lax.dynamic_slice(channels_pad, (0, r, col), (4, ps, ps))  # (4,ps,ps)

            # Remove self from agent-message channel (channel 3, centre cell)
            self_val = msg_vals[agent_idx]
            patch = patch.at[3, R, R].add(-self_val)

            flat = patch.reshape(-1)  # (4*ps*ps,)
            carrying = state.agent_carrying[agent_idx].astype(jnp.float32)
            norm_r = r.astype(jnp.float32) / H
            norm_c = col.astype(jnp.float32) / W
            return jnp.concatenate([flat, jnp.array([carrying, norm_r, norm_c])])

        return jax.vmap(_obs_one)(jnp.arange(N))  # (N, obs_dim)

    # ------------------------------------------------------------------
    # auto-reset wrapper (returns fresh state when done)
    # ------------------------------------------------------------------
    def auto_reset(self, state: EnvState, key: jnp.ndarray) -> EnvState:
        """If state.done, return a fresh reset state; else pass through."""
        fresh = self.reset(key)
        return jax.tree.map(
            lambda f, s: jnp.where(state.done, f, s), fresh, state
        )
