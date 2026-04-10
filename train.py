"""
PPO Training Loop for Termite Construction
===========================================
PureJaxRL-style: the entire rollout + update loop compiles into
a single XLA program via jax.jit + lax.scan.

Uses Independent PPO (IPPO) with parameter sharing across all
homogeneous termite agents.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
import optax
import flax.linen as nn
from flax.training.train_state import TrainState
from typing import NamedTuple
from dataclasses import dataclass
from functools import partial

from networks import ActorCritic, ActorCriticCNN


# ---------------------------------------------------------------------------
# Training config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainConfig:
    # Vectorisation
    num_envs: int = 64
    num_steps: int = 128        # rollout length

    # PPO
    num_epochs: int = 4
    num_minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.02    # higher → more exploration
    value_coef: float = 0.5
    max_grad_norm: float = 0.5

    # Optimiser
    lr: float = 3e-4
    lr_schedule: bool = True      # linear decay

    # Outer loop
    num_updates: int = 500        # total PPO updates
    log_interval: int = 10        # print every N updates

    # Network
    use_cnn: bool = False
    hidden_dim: int = 256

    # Seed
    seed: int = 42


# ---------------------------------------------------------------------------
# Transition tuple stored per-step
# ---------------------------------------------------------------------------

class Transition(NamedTuple):
    obs: jnp.ndarray        # (num_envs, N, obs_dim)
    action: jnp.ndarray     # (num_envs, N)  combined int
    move_action: jnp.ndarray  # (num_envs, N)
    msg_action: jnp.ndarray   # (num_envs, N)
    reward: jnp.ndarray     # (num_envs, N)
    done: jnp.ndarray       # (num_envs, N)
    log_prob: jnp.ndarray   # (num_envs, N)
    value: jnp.ndarray      # (num_envs, N)


# ---------------------------------------------------------------------------
# GAE computation
# ---------------------------------------------------------------------------

def compute_gae(
    rewards: jnp.ndarray,
    values: jnp.ndarray,
    dones: jnp.ndarray,
    last_value: jnp.ndarray,
    gamma: float,
    gae_lambda: float,
):
    """Compute Generalized Advantage Estimation.

    All inputs shaped (T, ...) where T = rollout length.
    Returns advantages (T, ...) and returns (T, ...).
    """
    T = rewards.shape[0]

    def _scan_fn(carry, t_rev):
        gae_acc = carry
        t = T - 1 - t_rev
        r = rewards[t]
        v = values[t]
        d = dones[t]
        next_v = jnp.where(t == T - 1, last_value, values[t + 1])
        next_d = jnp.where(t == T - 1, jnp.zeros_like(d), dones[t + 1])

        delta = r + gamma * next_v * (1 - next_d) - v
        gae_acc = delta + gamma * gae_lambda * (1 - d) * gae_acc
        return gae_acc, gae_acc

    _, advantages_rev = lax.scan(
        _scan_fn, jnp.zeros_like(last_value), jnp.arange(T)
    )
    advantages = advantages_rev[::-1]
    returns = advantages + values
    return advantages, returns


# ---------------------------------------------------------------------------
# PPO loss (single minibatch)
# ---------------------------------------------------------------------------

def ppo_loss(
    params,
    apply_fn,
    obs_batch,
    move_batch,
    msg_batch,
    old_log_prob_batch,
    advantage_batch,
    return_batch,
    old_value_batch,
    clip_eps,
    entropy_coef,
    value_coef,
):
    action_logits, msg_logits, values = apply_fn(params, obs_batch)

    # Log-probs under current policy
    act_log_probs = jax.nn.log_softmax(action_logits)
    msg_log_probs = jax.nn.log_softmax(msg_logits)
    new_log_prob = (
        act_log_probs[jnp.arange(obs_batch.shape[0]), move_batch]
        + msg_log_probs[jnp.arange(obs_batch.shape[0]), msg_batch]
    )

    # Entropy (sum of both heads)
    act_entropy = -jnp.sum(jax.nn.softmax(action_logits) * act_log_probs, axis=-1)
    msg_entropy = -jnp.sum(jax.nn.softmax(msg_logits) * msg_log_probs, axis=-1)
    entropy = (act_entropy + msg_entropy).mean()

    # Policy loss (clipped)
    ratio = jnp.exp(new_log_prob - old_log_prob_batch)
    clipped = jnp.clip(ratio, 1 - clip_eps, 1 + clip_eps)
    policy_loss = -jnp.minimum(ratio * advantage_batch, clipped * advantage_batch).mean()

    # Value loss with clipping (prevents value function from changing too fast)
    value_clipped = old_value_batch + jnp.clip(
        values - old_value_batch, -clip_eps, clip_eps
    )
    vl_unclipped = (values - return_batch) ** 2
    vl_clipped = (value_clipped - return_batch) ** 2
    value_loss = 0.5 * jnp.mean(jnp.maximum(vl_unclipped, vl_clipped))

    total = policy_loss + value_coef * value_loss - entropy_coef * entropy

    return total, {
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy,
        "total_loss": total,
    }


# ---------------------------------------------------------------------------
# Build the training function
# ---------------------------------------------------------------------------

def make_train(env, train_config: TrainConfig):
    """Return init function that sets up training state.

    Args:
        env: Environment object with .cfg, .reset(), .step(), .get_obs(), .auto_reset()
        train_config: PPO / vectorisation hyperparams
    """

    ec = env.cfg
    tc = train_config

    # Build network
    if tc.use_cnn:
        network = ActorCriticCNN(
            num_actions=ec.num_move_actions,
            num_messages=ec.num_messages,
            patch_size=ec.patch_size,
            hidden_dim=tc.hidden_dim,
        )
    else:
        network = ActorCritic(
            num_actions=ec.num_move_actions,
            num_messages=ec.num_messages,
            hidden_dim=tc.hidden_dim,
        )

    def _lr_schedule(count):
        frac = 1.0 - count / (tc.num_updates * tc.num_epochs * tc.num_minibatches)
        return tc.lr * jnp.maximum(frac, 0.0)

    def train(rng):
        # ---- init network ----
        rng, init_rng = jax.random.split(rng)
        dummy_obs = jnp.zeros((1, ec.obs_dim))
        params = network.init(init_rng, dummy_obs)

        if tc.lr_schedule:
            tx = optax.chain(
                optax.clip_by_global_norm(tc.max_grad_norm),
                optax.adam(learning_rate=_lr_schedule),
            )
        else:
            tx = optax.chain(
                optax.clip_by_global_norm(tc.max_grad_norm),
                optax.adam(learning_rate=tc.lr),
            )

        train_state = TrainState.create(
            apply_fn=network.apply, params=params, tx=tx
        )

        # ---- init envs ----
        rng, env_rng = jax.random.split(rng)
        env_keys = jax.random.split(env_rng, tc.num_envs)
        env_states = jax.vmap(env.reset)(env_keys)

        # ---- outer loop: one PPO update per iteration ----
        def _update_step(runner, update_idx):
            train_state, env_states, rng = runner

            # ---- collect rollout ----
            def _env_step(carry, _):
                ts, es, rng = carry
                rng, act_key, step_key, reset_key = jax.random.split(rng, 4)

                # Observations: (num_envs, N, obs_dim)
                obs = jax.vmap(env.get_obs)(es)

                # Flatten agents for network: (num_envs*N, obs_dim)
                flat_obs = obs.reshape(-1, ec.obs_dim)
                act_logits, msg_logits, values = network.apply(ts.params, flat_obs)

                # Sample actions
                act_keys = jax.random.split(act_key, flat_obs.shape[0])
                move_actions = jax.vmap(jax.random.categorical)(act_keys, act_logits)

                msg_key = jax.random.fold_in(act_key, 1)
                msg_keys = jax.random.split(msg_key, flat_obs.shape[0])
                msg_actions = jax.vmap(jax.random.categorical)(msg_keys, msg_logits)

                # Log probs
                act_lp = jax.nn.log_softmax(act_logits)[jnp.arange(flat_obs.shape[0]), move_actions]
                msg_lp = jax.nn.log_softmax(msg_logits)[jnp.arange(flat_obs.shape[0]), msg_actions]
                log_probs = act_lp + msg_lp

                # Reshape back: (num_envs, N)
                N = ec.num_agents
                move_a = move_actions.reshape(tc.num_envs, N)
                msg_a = msg_actions.reshape(tc.num_envs, N)
                combined = move_a * ec.num_messages + msg_a
                vals = values.reshape(tc.num_envs, N)
                lps = log_probs.reshape(tc.num_envs, N)

                # Step envs
                step_keys = jax.random.split(step_key, tc.num_envs)
                es, _, rewards, dones, info = jax.vmap(env.step)(es, combined, step_keys)

                # Auto-reset done envs
                reset_keys = jax.random.split(reset_key, tc.num_envs)
                es = jax.vmap(env.auto_reset)(es, reset_keys)

                transition = Transition(
                    obs=obs,
                    action=combined,
                    move_action=move_a,
                    msg_action=msg_a,
                    reward=rewards,
                    done=dones,
                    log_prob=lps,
                    value=vals,
                )
                return (ts, es, rng), transition

            (train_state, env_states, rng), trajectory = lax.scan(
                _env_step, (train_state, env_states, rng), None, length=tc.num_steps
            )
            # trajectory fields: (num_steps, num_envs, N, ...)

            # ---- compute last values for GAE ----
            last_obs = jax.vmap(env.get_obs)(env_states)  # (num_envs, N, obs_dim)
            flat_last = last_obs.reshape(-1, ec.obs_dim)
            _, _, last_vals = network.apply(train_state.params, flat_last)
            last_vals = last_vals.reshape(tc.num_envs, ec.num_agents)

            # GAE over (T, num_envs*N)
            T = tc.num_steps
            E = tc.num_envs
            N = ec.num_agents
            r_flat = trajectory.reward.reshape(T, E * N)
            v_flat = trajectory.value.reshape(T, E * N)
            d_flat = trajectory.done.reshape(T, E * N).astype(jnp.float32)
            lv_flat = last_vals.reshape(E * N)

            advantages, returns = compute_gae(
                r_flat, v_flat, d_flat, lv_flat, tc.gamma, tc.gae_lambda
            )
            # Normalise advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # ---- PPO update epochs ----
            # Flatten everything: (T*E*N, ...)
            total = T * E * N
            flat_obs = trajectory.obs.reshape(total, ec.obs_dim)
            flat_move = trajectory.move_action.reshape(total)
            flat_msg = trajectory.msg_action.reshape(total)
            flat_lp = trajectory.log_prob.reshape(total)
            flat_val = trajectory.value.reshape(total)
            flat_adv = advantages.reshape(total)
            flat_ret = returns.reshape(total)

            batch_size = total // tc.num_minibatches

            def _epoch(carry, _epoch_idx):
                ts, rng = carry
                rng, perm_key = jax.random.split(rng)
                perm = jax.random.permutation(perm_key, total)

                def _minibatch(ts, mb_idx):
                    start = mb_idx * batch_size
                    idx = lax.dynamic_slice(perm, (start,), (batch_size,))

                    mb_obs = flat_obs[idx]
                    mb_move = flat_move[idx]
                    mb_msg = flat_msg[idx]
                    mb_lp = flat_lp[idx]
                    mb_val = flat_val[idx]
                    mb_adv = flat_adv[idx]
                    mb_ret = flat_ret[idx]

                    grad_fn = jax.grad(ppo_loss, has_aux=True)
                    grads, loss_info = grad_fn(
                        ts.params, network.apply,
                        mb_obs, mb_move, mb_msg, mb_lp, mb_adv, mb_ret,
                        mb_val,
                        tc.clip_eps, tc.entropy_coef, tc.value_coef,
                    )
                    ts = ts.apply_gradients(grads=grads)
                    return ts, loss_info

                ts, loss_info = lax.scan(_minibatch, ts, jnp.arange(tc.num_minibatches))
                return (ts, rng), loss_info

            (train_state, rng), epoch_losses = lax.scan(
                _epoch, (train_state, rng), jnp.arange(tc.num_epochs)
            )

            # Metrics for logging
            mean_reward = trajectory.reward.mean()
            mean_correct = jax.vmap(lambda s: s.total_correct)(env_states).mean()
            metrics = {
                "mean_reward": mean_reward,
                "mean_correct": mean_correct,
                "policy_loss": epoch_losses["policy_loss"].mean(),
                "value_loss": epoch_losses["value_loss"].mean(),
                "entropy": epoch_losses["entropy"].mean(),
            }

            return (train_state, env_states, rng), metrics

        return _update_step, train_state, env_states, rng

    return train


def run_training(env, train_config: TrainConfig):
    """Run training with live progress logging.

    Instead of one giant lax.scan, runs jitted chunks of updates
    in a Python loop so we can print metrics between chunks.
    """
    tc = train_config
    total_target = getattr(env, 'total_target_blocks', '?')

    build = make_train(env, train_config)
    rng = jax.random.PRNGKey(tc.seed)
    _update_step, train_state, env_states, rng = build(rng)

    chunk = max(1, min(tc.log_interval, tc.num_updates))

    # jit a wrapper for exactly `chunk` steps (static size)
    @jax.jit
    def _do_chunk(runner):
        return lax.scan(_update_step, runner, jnp.arange(chunk))

    all_metrics = []

    import time
    remaining = tc.num_updates
    step = 0
    t0 = time.time()

    while remaining > 0:
        n = min(chunk, remaining)
        runner = (train_state, env_states, rng)
        if n == chunk:
            (train_state, env_states, rng), metrics = _do_chunk(runner)
        else:
            # Final partial chunk — jit with different size
            @jax.jit
            def _do_tail(runner):
                return lax.scan(_update_step, runner, jnp.arange(n))
            (train_state, env_states, rng), metrics = _do_tail(runner)
        jax.block_until_ready(metrics)

        step += n
        remaining -= n
        elapsed = time.time() - t0
        rate = step / elapsed if elapsed > 0 else 0

        # Last values of this chunk
        mr = float(metrics["mean_reward"][-1])
        mc = float(metrics["mean_correct"][-1])
        ent = float(metrics["entropy"][-1])
        eta = (remaining / rate) if rate > 0 else 0

        print(f"[{step:>5}/{tc.num_updates}]  "
              f"reward={mr:+.3f}  correct={mc:.1f}/{total_target}  "
              f"entropy={ent:.2f}  "
              f"({rate:.1f} upd/s, ETA {eta:.0f}s)")

        all_metrics.append({k: np.array(v) for k, v in metrics.items()})

    # Concatenate all chunks
    combined = {}
    for k in all_metrics[0]:
        combined[k] = np.concatenate([m[k] for m in all_metrics])

    return train_state, combined


# ---------------------------------------------------------------------------
# Evaluation helper (not jitted – for visualisation)
# ---------------------------------------------------------------------------

def evaluate_episode(env, params, network, key, max_steps=None):
    """Run one episode and return list of states for visualisation."""
    max_steps = max_steps or env.cfg.max_steps

    key, reset_key = jax.random.split(key)
    state = env.reset(reset_key)
    states = [state]

    for t in range(max_steps):
        obs = env.get_obs(state)                       # (N, obs_dim)
        act_logits, msg_logits, _ = network.apply(params, obs)

        key, ak, mk = jax.random.split(key, 3)
        move = jax.random.categorical(ak, act_logits)  # (N,)
        msg = jax.random.categorical(mk, msg_logits)   # (N,)
        actions = move * env.cfg.num_messages + msg

        key, sk = jax.random.split(key)
        state, _, _, dones, _ = env.step(state, actions, sk)
        states.append(state)

        if bool(state.done):
            break

    return states
