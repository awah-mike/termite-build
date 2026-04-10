"""
Actor-Critic Networks for Termite Construction
===============================================
Shared-parameter policy used by all agents (homogeneous swarm).
Separate heads for movement action, message, and value.
"""

import jax.numpy as jnp
import flax.linen as nn
from typing import Tuple


class ActorCritic(nn.Module):
    """MLP actor-critic with separate action + message heads.

    Observation is a flat vector (local grid patches + scalars).
    """
    num_actions: int = 7    # movement actions
    num_messages: int = 16  # discrete message vocabulary
    hidden_dim: int = 256

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Args:
            x: (batch, obs_dim) or (obs_dim,)
        Returns:
            action_logits:  (..., num_actions)
            message_logits: (..., num_messages)
            value:          (...,)
        """
        # Shared trunk
        h = nn.Dense(self.hidden_dim)(x)
        h = nn.relu(h)
        h = nn.Dense(self.hidden_dim)(h)
        h = nn.relu(h)
        h = nn.Dense(self.hidden_dim // 2)(h)
        h = nn.relu(h)

        # Action head (movement)
        action_logits = nn.Dense(self.num_actions)(h)

        # Message head
        msg_logits = nn.Dense(self.num_messages)(h)

        # Value head
        value = nn.Dense(1)(h)
        value = jnp.squeeze(value, axis=-1)

        return action_logits, msg_logits, value


class ActorCriticCNN(nn.Module):
    """CNN variant — processes the 4-channel spatial patch with convolutions.

    Expects the observation to have the spatial channels first:
        obs[:4*ps*ps]  -> reshape to (4, ps, ps)
        obs[4*ps*ps:]  -> scalar features
    """
    num_actions: int = 7
    num_messages: int = 16
    patch_size: int = 7
    hidden_dim: int = 128

    @nn.compact
    def __call__(self, x: jnp.ndarray):
        ps = self.patch_size
        spatial_len = 4 * ps * ps

        # Split spatial and scalar parts
        # Handle both batched and unbatched inputs
        spatial = x[..., :spatial_len].reshape(*x.shape[:-1], 4, ps, ps)
        scalars = x[..., spatial_len:]

        # Transpose to channels-last for Flax Conv: (..., ps, ps, 4)
        spatial = jnp.moveaxis(spatial, -3, -1)

        h = nn.Conv(32, (3, 3), padding="VALID")(spatial)   # (..., ps-2, ps-2, 32)
        h = nn.relu(h)
        h = nn.Conv(64, (3, 3), padding="VALID")(h)         # (..., ps-4, ps-4, 64)
        h = nn.relu(h)

        # Flatten spatial dims
        h = h.reshape(*x.shape[:-1], -1)

        # Concat scalar features
        h = jnp.concatenate([h, scalars], axis=-1)

        h = nn.Dense(self.hidden_dim)(h)
        h = nn.relu(h)

        action_logits = nn.Dense(self.num_actions)(h)
        msg_logits = nn.Dense(self.num_messages)(h)
        value = jnp.squeeze(nn.Dense(1)(h), axis=-1)

        return action_logits, msg_logits, value
