"""
3D Termite Construction Environment
====================================
Voxel-based multi-agent environment where termite robots
build a stepped 3D pyramid.

Grid axes: grid[z, x, y]
  z=0 is ceiling, z=Z-1 is ground.  Gravity pulls toward high z.
  x and y are horizontal.
"""

import jax
import jax.numpy as jnp
from jax import lax
from typing import NamedTuple, Tuple
from dataclasses import dataclass
import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EnvConfig3D:
    # Grid  (z=vertical, x/y=horizontal)
    grid_x: int = 12
    grid_y: int = 12
    grid_z: int = 8

    # Agents
    num_agents: int = 8

    # Observation
    obs_radius: int = 2  # -> 5x5x5 local patch

    # Pyramid (stepped, centred)
    pyramid_base: int = 5   # base is pyramid_base x pyramid_base
    pyramid_height: int = 3  # layers (base=5: 5x5 + 3x3 + 1x1 = 35 blocks)

    # Sources — walls at x=0 and x=grid_x-1
    source_x: tuple = (0,)  # will also add grid_x-1 at runtime

    # Communication
    num_messages: int = 16

    # Actions: noop / ±z / ±x / ±y / pickup / place
    num_move_actions: int = 9

    # Pheromones
    pheromone_decay: float = 0.95
    pheromone_deposit: float = 1.0

    # Rewards (scaled down to reduce variance)
    correct_place_reward: float = 2.0
    wrong_place_penalty: float = -0.005
    layer_bonus: float = 5.0
    completion_bonus: float = 20.0
    step_penalty: float = -0.001
    pickup_reward: float = 0.15
    approach_reward: float = 0.02
    place_any_reward: float = 0.05

    # Episode
    max_steps: int = 750

    # Derived ---
    @property
    def patch_size(self) -> int:
        return 2 * self.obs_radius + 1

    @property
    def obs_dim(self) -> int:
        p = self.patch_size ** 3          # 5^3 = 125 per channel
        return 4 * p + 4                  # 4 channels + carrying + norm xyz

    @property
    def total_actions(self) -> int:
        return self.num_move_actions * self.num_messages

    @property
    def source_walls(self) -> tuple:
        """Both source-wall x coordinates."""
        return (0, self.grid_x - 1)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class EnvState3D(NamedTuple):
    grid: jnp.ndarray            # (Z, X, Y) int32
    agent_pos: jnp.ndarray       # (N, 3) int32  [z, x, y]
    agent_carrying: jnp.ndarray  # (N,)   bool
    pheromones: jnp.ndarray      # (Z, X, Y) float32
    messages: jnp.ndarray        # (N,)   int32
    step_count: jnp.ndarray
    completed_layers: jnp.ndarray
    total_correct: jnp.ndarray
    done: jnp.ndarray


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _apply_gravity_3d(grid: jnp.ndarray) -> jnp.ndarray:
    """Settle blocks to the bottom of each (x, y) column."""
    Z, X, Y = grid.shape

    def _settle(col):                    # col: (Z,)
        n = jnp.sum(col)
        return jnp.where(jnp.arange(Z) >= Z - n, 1, 0).astype(col.dtype)

    # (X*Y, Z), settle, reshape back
    flat = grid.transpose(1, 2, 0).reshape(-1, Z)
    settled = jax.vmap(_settle)(flat)
    return settled.reshape(X, Y, Z).transpose(2, 0, 1)


def _apply_single_action_3d(
    state: EnvState3D,
    agent_idx,
    move_actions,
    source_walls,
    Z: int, X: int, Y: int,
) -> EnvState3D:
    action = move_actions[agent_idx]
    z, x, y = state.agent_pos[agent_idx, 0], state.agent_pos[agent_idx, 1], state.agent_pos[agent_idx, 2]
    carrying = state.agent_carrying[agent_idx]

    # Movement deltas: noop, z-1(up), z+1(down), x+1, x-1, y+1, y-1, pickup, place
    dz = jnp.array([0, -1, 1, 0, 0, 0, 0, 0, 0], dtype=jnp.int32)
    dx = jnp.array([0, 0, 0, 1, -1, 0, 0, 0, 0], dtype=jnp.int32)
    dy = jnp.array([0, 0, 0, 0, 0, 1, -1, 0, 0], dtype=jnp.int32)

    nz = jnp.clip(z + dz[action], 0, Z - 1)
    nx = jnp.clip(x + dx[action], 0, X - 1)
    ny = jnp.clip(y + dy[action], 0, Y - 1)

    is_move = action <= 6
    fz = jnp.where(is_move, nz, z)
    fx = jnp.where(is_move, nx, x)
    fy = jnp.where(is_move, ny, y)
    new_pos = state.agent_pos.at[agent_idx].set(jnp.array([fz, fx, fy]))
    state = state._replace(agent_pos=new_pos)

    # Re-read position
    z = state.agent_pos[agent_idx, 0]
    x = state.agent_pos[agent_idx, 1]
    y = state.agent_pos[agent_idx, 2]

    # ---- pickup (action 7) ----
    is_pickup = action == 7
    col = state.grid[:, x, y]
    col_h = jnp.sum(col)
    has_blocks = col_h > 0
    top_z = jnp.clip(Z - col_h, 0, Z - 1)

    is_source = jnp.any(source_walls == x)
    can_pickup = is_pickup & ~carrying & (has_blocks | is_source)

    remove = can_pickup & has_blocks & ~is_source
    new_grid = state.grid.at[top_z, x, y].set(
        jnp.where(remove, 0, state.grid[top_z, x, y])
    )
    new_carry = state.agent_carrying.at[agent_idx].set(
        jnp.where(can_pickup, True, carrying)
    )
    state = state._replace(grid=new_grid, agent_carrying=new_carry)
    state = state._replace(grid=_apply_gravity_3d(state.grid))

    # ---- place (action 8) ----
    is_place = action == 8
    carrying = state.agent_carrying[agent_idx]
    col = state.grid[:, x, y]
    col_h = jnp.sum(col)
    place_z = jnp.clip(Z - 1 - col_h, 0, Z - 1)
    not_source = ~jnp.any(source_walls == x)
    can_place = is_place & carrying & (col_h < Z) & not_source

    new_grid = state.grid.at[place_z, x, y].set(
        jnp.where(can_place, 1, state.grid[place_z, x, y])
    )
    new_carry = state.agent_carrying.at[agent_idx].set(
        jnp.where(can_place, False, state.agent_carrying[agent_idx])
    )
    state = state._replace(grid=new_grid, agent_carrying=new_carry)

    return state


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class TermiteEnv3D:

    def __init__(self, config: EnvConfig3D | None = None):
        self.cfg = config or EnvConfig3D()
        c = self.cfg
        self.target = self._make_target()
        self.source_mask = self._make_source_mask()
        self.target_layer_masks = self._make_layer_masks()
        self.layer_sizes = np.sum(self.target_layer_masks, axis=(1, 2, 3)).astype(np.float32)
        self.total_target_blocks = int(np.sum(self.target))
        self.source_wall_arr = np.array(c.source_walls, dtype=np.int32)

    def __hash__(self):
        return hash(id(self))
    def __eq__(self, other):
        return self is other

    # -- builders --------------------------------------------------------
    def _make_target(self) -> np.ndarray:
        c = self.cfg
        t = np.zeros((c.grid_z, c.grid_x, c.grid_y), dtype=np.int32)
        cx, cy = c.grid_x // 2, c.grid_y // 2
        for layer in range(c.pyramid_height):
            w = c.pyramid_base - 2 * layer
            if w <= 0:
                break
            z = c.grid_z - 1 - layer
            sx, sy = cx - w // 2, cy - w // 2
            t[z, sx:sx + w, sy:sy + w] = 1
        return t

    def _make_source_mask(self) -> np.ndarray:
        c = self.cfg
        m = np.zeros((c.grid_z, c.grid_x, c.grid_y), dtype=np.int32)
        for sx in c.source_walls:
            m[:, sx, :] = 1
        return m

    def _make_layer_masks(self) -> np.ndarray:
        c = self.cfg
        masks = np.zeros((c.pyramid_height, c.grid_z, c.grid_x, c.grid_y), dtype=np.int32)
        cx, cy = c.grid_x // 2, c.grid_y // 2
        for layer in range(c.pyramid_height):
            w = c.pyramid_base - 2 * layer
            if w <= 0:
                break
            z = c.grid_z - 1 - layer
            sx, sy = cx - w // 2, cy - w // 2
            masks[layer, z, sx:sx + w, sy:sy + w] = 1
        return masks

    # -- reset -----------------------------------------------------------
    def reset(self, key) -> EnvState3D:
        c = self.cfg
        Z, X, Y, N = c.grid_z, c.grid_x, c.grid_y, c.num_agents

        key, k1, k2 = jax.random.split(key, 3)
        xs = jax.random.randint(k1, (N,), 1, X - 1)
        ys = jax.random.randint(k2, (N,), 0, Y)
        zs = jnp.full((N,), Z - 1, dtype=jnp.int32)
        agent_pos = jnp.stack([zs, xs, ys], axis=-1)

        return EnvState3D(
            grid=jnp.zeros((Z, X, Y), dtype=jnp.int32),
            agent_pos=agent_pos,
            agent_carrying=jnp.zeros(N, dtype=jnp.bool_),
            pheromones=jnp.zeros((Z, X, Y), dtype=jnp.float32),
            messages=jnp.zeros(N, dtype=jnp.int32),
            step_count=jnp.int32(0),
            completed_layers=jnp.zeros(c.pyramid_height, dtype=jnp.bool_),
            total_correct=jnp.int32(0),
            done=jnp.bool_(False),
        )

    # -- step ------------------------------------------------------------
    def step(self, state, actions, key):
        c = self.cfg
        Z, X, Y, N = c.grid_z, c.grid_x, c.grid_y, c.num_agents

        target = jnp.array(self.target)
        source_mask = jnp.array(self.source_mask)
        target_layer_masks = jnp.array(self.target_layer_masks)
        layer_sizes = jnp.array(self.layer_sizes)
        source_walls = jnp.array(self.source_wall_arr)

        move_actions = actions // c.num_messages
        msg_actions = actions % c.num_messages
        state = state._replace(messages=msg_actions)

        prev_carrying = state.agent_carrying
        prev_pos = state.agent_pos

        # Sequential agent processing
        def _process(carry, idx):
            s = _apply_single_action_3d(carry, idx, move_actions, source_walls, Z, X, Y)
            return s, None

        state, _ = lax.scan(_process, state, jnp.arange(N))
        state = state._replace(grid=_apply_gravity_3d(state.grid))

        # Pheromones
        dep = jnp.zeros((Z, X, Y), dtype=jnp.float32)
        dep = dep.at[
            state.agent_pos[:, 0], state.agent_pos[:, 1], state.agent_pos[:, 2]
        ].add(c.pheromone_deposit)
        state = state._replace(pheromones=state.pheromones * c.pheromone_decay + dep)

        # ---- shared reward (construction) ----
        correct_now = jnp.sum(state.grid * target)
        delta = correct_now - state.total_correct
        shared = delta.astype(jnp.float32) * c.correct_place_reward

        nts = (1 - target) * (1 - source_mask)
        wrong = jnp.sum(state.grid * nts)
        shared = shared + wrong.astype(jnp.float32) * c.wrong_place_penalty

        layer_filled = jnp.sum(state.grid[None] * target_layer_masks, axis=(1, 2, 3)).astype(jnp.float32)
        layers_complete = layer_filled >= layer_sizes
        newly = layers_complete & ~state.completed_layers
        lw = jnp.arange(1, c.pyramid_height + 1, dtype=jnp.float32)
        shared = shared + jnp.sum(newly.astype(jnp.float32) * c.layer_bonus * lw)

        pyramid_done = correct_now >= self.total_target_blocks
        shared = shared + jnp.where(pyramid_done & ~state.done, c.completion_bonus, 0.0)
        shared = shared + c.step_penalty

        # ---- per-agent shaping ----
        cx = jnp.float32(X // 2)
        cy = jnp.float32(Y // 2)

        def _shaping(i):
            cur_x = state.agent_pos[i, 1].astype(jnp.float32)
            cur_y = state.agent_pos[i, 2].astype(jnp.float32)
            prev_x = prev_pos[i, 1].astype(jnp.float32)
            prev_y = prev_pos[i, 2].astype(jnp.float32)
            was_c = prev_carrying[i]
            now_c = state.agent_carrying[i]

            pickup_r = jnp.where(~was_c & now_c, c.pickup_reward, 0.0)
            place_r = jnp.where(was_c & ~now_c, c.place_any_reward, 0.0)

            # Approach: carrying → toward pyramid centre; empty → toward nearest source wall
            dist_pyr = jnp.abs(cur_x - cx) + jnp.abs(cur_y - cy)
            prev_pyr = jnp.abs(prev_x - cx) + jnp.abs(prev_y - cy)

            dist_src = jnp.minimum(cur_x, (X - 1) - cur_x)
            prev_src = jnp.minimum(prev_x, (X - 1) - prev_x)

            app = jnp.where(was_c,
                            (prev_pyr - dist_pyr) * c.approach_reward,
                            (prev_src - dist_src) * c.approach_reward)

            return pickup_r + place_r + app

        shaping = jax.vmap(_shaping)(jnp.arange(N))

        rewards = jnp.full(N, shared, dtype=jnp.float32) + shaping

        new_step = state.step_count + 1
        done = (new_step >= c.max_steps) | pyramid_done
        state = state._replace(
            total_correct=correct_now,
            completed_layers=state.completed_layers | layers_complete,
            step_count=new_step,
            done=done,
        )

        obs = self.get_obs(state)
        dones = jnp.full(N, done)

        info = {
            "total_correct": correct_now,
            "wrong_blocks": wrong,
            "pyramid_complete": pyramid_done,
            "step": new_step,
        }
        return state, obs, rewards, dones, info

    # -- observations ----------------------------------------------------
    def get_obs(self, state) -> jnp.ndarray:
        c = self.cfg
        Z, X, Y, N, R = c.grid_z, c.grid_x, c.grid_y, c.num_agents, c.obs_radius
        ps = c.patch_size
        target = jnp.array(self.target)

        grid_f = state.grid.astype(jnp.float32)
        target_f = target.astype(jnp.float32)
        phero_f = jnp.clip(state.pheromones / 5.0, 0.0, 1.0)

        msg_vals = (state.messages + 1).astype(jnp.float32) / (c.num_messages + 1)
        amg = jnp.zeros((Z, X, Y), dtype=jnp.float32)
        amg = amg.at[
            state.agent_pos[:, 0], state.agent_pos[:, 1], state.agent_pos[:, 2]
        ].add(msg_vals)

        channels = jnp.stack([grid_f, target_f, phero_f, amg], axis=0)  # (4,Z,X,Y)
        pad = ((0, 0), (R, R), (R, R), (R, R))
        channels_pad = jnp.pad(channels, pad)

        def _obs_one(i):
            z = state.agent_pos[i, 0]
            x = state.agent_pos[i, 1]
            y = state.agent_pos[i, 2]
            patch = lax.dynamic_slice(channels_pad, (0, z, x, y), (4, ps, ps, ps))
            # Remove self from agent channel
            self_v = msg_vals[i]
            patch = patch.at[3, R, R, R].add(-self_v)

            flat = patch.reshape(-1)
            carry = state.agent_carrying[i].astype(jnp.float32)
            nz = z.astype(jnp.float32) / Z
            nx = x.astype(jnp.float32) / X
            ny = y.astype(jnp.float32) / Y
            return jnp.concatenate([flat, jnp.array([carry, nz, nx, ny])])

        return jax.vmap(_obs_one)(jnp.arange(N))

    # -- auto reset ------------------------------------------------------
    def auto_reset(self, state, key):
        fresh = self.reset(key)
        return jax.tree.map(lambda f, s: jnp.where(state.done, f, s), fresh, state)
