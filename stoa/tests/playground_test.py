import jax
import jax.numpy as jnp
import pytest

mujoco_playground = pytest.importorskip("mujoco_playground")


class _TerminalPlaygroundEnv:
    action_size = 1
    observation_size = 1

    def __init__(self) -> None:
        self.unwrapped = self
        self.mjx_model = jnp.array(0)

    def reset(self, rng_key: jax.Array) -> mujoco_playground.State:
        return mujoco_playground.State(
            data=jnp.array(0),
            obs=jax.random.uniform(rng_key, (1,)),
            reward=jnp.array(0.0),
            done=jnp.array(False),
            metrics={},
            info={},
        )

    def step(self, state: mujoco_playground.State, action: jax.Array) -> mujoco_playground.State:
        del action
        return state.replace(
            obs=jnp.array([42.0]),
            reward=jnp.array(1.0),
            done=jnp.array(True),
        )


def test_auto_reset_preserves_rng_key_and_resets_jitted_playground_env() -> None:
    from stoa import AutoResetWrapper
    from stoa.env_adapters.playground import MuJoCoPlaygroundToStoa, PlaygroundState

    env = AutoResetWrapper(
        MuJoCoPlaygroundToStoa(_TerminalPlaygroundEnv()),
        next_obs_in_extras=True,
    )
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)

    state, _ = reset(jax.random.PRNGKey(0))
    next_state, timestep = step(state, jnp.array([0.0]))

    assert isinstance(state, PlaygroundState)
    assert isinstance(next_state, PlaygroundState)
    assert state.rng_key.shape == (2,)
    assert next_state.rng_key.shape == (2,)
    assert not jnp.array_equal(state.rng_key, next_state.rng_key)
    assert timestep.last()
    assert jnp.array_equal(timestep.extras["next_obs"], jnp.array([42.0]))
    assert not jnp.array_equal(timestep.observation, timestep.extras["next_obs"])
