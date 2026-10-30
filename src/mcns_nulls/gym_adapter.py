"""Generic adapter: any Gymnasium-API environment <-> the JAX connectome core (conncore_jax).

Three suites plug in through the exact same path because they're all Gymnasium-compatible underneath:
    "neurogym:<id>"  -> neurogym.make(id)            (e.g. PerceptualDecisionMaking-v0)
    "gym:<id>"       -> gymnasium.make(id)            (e.g. CartPole-v1)
    "vizdoom:<id>"   -> vizdoom.gymnasium_wrapper + gymnasium.make(id)   (e.g. VizdoomBasic-v0)

Policy: obs -> fixed linear projection -> external drive on a chosen set of "input" neurons ->
K-step connectome unroll (K=10-20 per env step, per docs/PLAN_connectome_rl.md's policy architecture) ->
readout neurons' final rate -> fixed linear projection -> action distribution. The connectome's own
per-neuron gain vector `g` (conncore_jax's `w_eff_ij = w_ij * g_i`) is the ONLY trainable parameter
here, matching the project's Phase 1 design; the input/output linear maps are fixed random projections,
not learned, keeping the whole eval-adapter layer suite-agnostic and simple.

Deliberately NOT backprop-through-time across env steps: the incoming recurrent state is treated as a
constant each step (`jax.lax.stop_gradient`), and `jax.grad` differentiates only the current step's own
short inner unroll. That is the real-time, forward-eligibility-trace design this project chose over
BPTT (see docs/PLAN_connectome_rl.md's R5/e-prop and the Stage-1 benchmark that made BPTT's cost
explicit) -- it's what makes the online training loop in online_rl.py cheap instead of O(episode length).
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np

from mcns_nulls import conncore_jax as cc


def make_env(name: str) -> gym.Env:
    """`name` is "<suite>:<env_id>", suite in {"neurogym", "gym", "vizdoom"}."""
    suite, _, env_id = name.partition(":")
    if not env_id:
        raise ValueError(f"expected 'suite:env_id', got {name!r}")
    if suite == "neurogym":
        import neurogym as ngym
        return ngym.make(env_id)
    if suite == "gym":
        return gym.make(env_id)
    if suite == "vizdoom":
        import vizdoom.gymnasium_wrapper  # noqa: F401  (import registers the Vizdoom* env ids)
        return gym.make(env_id)
    raise ValueError(f"unknown suite {suite!r} (expected neurogym, gym, or vizdoom)")


def _downsample_hw(x: np.ndarray, target: int = 24) -> np.ndarray:
    """Block-mean downsample the first two axes of an (H, W[, ...]) array to roughly `target` bins each.
    Normalization alone isn't enough for image observations: even scaled to [0,1], VizDoom's 240x320x3
    screen is a 230,400-dim feature vector, and a plain linear TD critic with alpha tuned for small envs
    (3-4 dims for NeuroGym/CartPole) diverges to NaN within a handful of steps at that dimensionality --
    confirmed empirically (overflow within 2-3 episodes). Crops a few trailing rows/cols first so the
    bin counts always divide evenly (e.g. 320 // (320 // 24) = 312, not 320 -- cropping 8 pixels is
    harmless here, there's no scientific precision need)."""
    h, w = x.shape[0], x.shape[1]
    bh, bw = max(1, h // target), max(1, w // target)
    if bh <= 1 and bw <= 1:
        return x
    h2, w2 = (h // bh) * bh, (w // bw) * bw
    reshaped = x[:h2, :w2].reshape(h2 // bh, bh, w2 // bw, bw, *x.shape[2:])
    return reshaped.mean(axis=(1, 3))


def _flatten_obs(obs, space: gym.Space | None = None) -> np.ndarray:
    """Flattens to float32, min-max normalized to [0, 1] against the space's own finite bounds (e.g.
    VizDoom's screen is uint8 0-255 -- fed in raw, it overflows the linear critic's weights within a few
    episodes: w += alpha * delta * trace accumulates a trace on the order of sqrt(230400)*255, and that
    blows up float32 in a handful of steps, confirmed empirically). Dims with no usefully small bound are
    left raw (common for unbounded velocity/angle components, e.g. CartPole -- and confirmed the hard
    way for VizDoom's 'gamevariables': gymnasium's convention for "unbounded" is a *finite* sentinel,
    +-3.4028235e+38 (float32's own max), not actual inf, so a plain np.isfinite check doesn't catch it --
    hi - lo for a dim with both sentinels then overflows float32 by itself, confirmed empirically. BOUND
    = 1e6 catches both the real-inf and the sentinel-finite-inf cases with one threshold.

    Large image-like observations (ndim >= 2, e.g. VizDoom's (240,320,3) screen) are block-mean
    downsampled (_downsample_hw) AFTER normalization, not before: normalization is an affine map with a
    uniform bound across an image's pixels, so it commutes with averaging -- normalize-then-pool and
    pool-then-normalize give the same result, and normalizing first lets the bound arrays (lo/hi) match
    the original observation's shape exactly, which they wouldn't after pooling."""
    x = np.asarray(obs, dtype=np.float32)
    orig_shape = x.shape
    flat = x.reshape(-1)
    if space is not None and isinstance(space, gym.spaces.Box):
        BOUND = 1e6
        lo, hi = np.asarray(space.low, np.float32).reshape(-1), np.asarray(space.high, np.float32).reshape(-1)
        boundable = (np.abs(lo) < BOUND) & (np.abs(hi) < BOUND) & (hi > lo)
        # the unboundable branch's own (flat - lo) / (hi - lo) is computed (and discarded) by np.where
        # regardless of the mask -- for the float32-max sentinel case that's a deliberate, harmless
        # overflow to inf on values np.where then throws away; errstate just silences the resulting
        # warning rather than letting it spam every single training step.
        with np.errstate(over="ignore", invalid="ignore"):
            flat = np.where(boundable, (flat - lo) / np.where(boundable, hi - lo, 1.0), flat)
    if flat.size > 4096 and len(orig_shape) >= 2:
        flat = _downsample_hw(flat.reshape(orig_shape)).reshape(-1)
    return flat


def obs_dim(space: gym.Space) -> int:
    """The actual length of encode_obs(obs, space)'s output -- computed by encoding a dummy zero
    observation rather than recomputing the size math separately, so this can never drift out of sync
    with encode_obs's own downsampling (_downsample_hw) for large image observations. This is only
    called once, at actor-construction time, so the extra work is immaterial."""
    return len(encode_obs(space.sample() if isinstance(space, gym.spaces.Discrete) else _zeros_like_space(space), space))


def _zeros_like_space(space: gym.Space):
    if isinstance(space, gym.spaces.Dict):
        return {k: _zeros_like_space(s) for k, s in space.spaces.items()}
    return np.zeros(space.shape, dtype=space.dtype)


def encode_obs(obs, space: gym.Space) -> np.ndarray:
    """Flattens any Discrete/Box/Dict-of-those observation (e.g. VizDoom's {'screen': image,
    'gamevariables': ...}) into one float vector, in the space's own key order for Dict."""
    if isinstance(space, gym.spaces.Discrete):
        v = np.zeros(space.n, np.float32)
        v[int(obs)] = 1.0
        return v
    if isinstance(space, gym.spaces.Dict):
        return np.concatenate([encode_obs(obs[k], s) for k, s in space.spaces.items()])
    return _flatten_obs(obs, space)


@dataclass
class GymnasiumActor:
    edges: cc.Edges
    params: cc.Params
    input_neurons: np.ndarray    # indices into 0..n_nodes-1 that receive external drive
    output_neurons: np.ndarray   # indices read out for the action
    obs_space: gym.Space
    action_space: gym.Space
    k_steps: int = 10
    seed: int = 0
    action_std: float = 0.3      # fixed std for continuous (Box) actions
    # Checkpoint restore hook: if given, used verbatim instead of a fresh random projection. Must be
    # set here, in the constructor -- __post_init__ JIT-compiles self._rollout/self._logp_grad as
    # closures over self.w_in/self.w_out, and JAX bakes closed-over array VALUES in as compile-time
    # constants on first trace. Mutating .w_in/.w_out on an already-constructed (and therefore already
    # traced) actor would silently keep using the stale pre-mutation value forever -- there is no safe
    # way to "load a checkpoint into" a live actor, only to construct a new one with the loaded arrays.
    w_in: jnp.ndarray | None = None
    w_out: jnp.ndarray | None = None

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        n_obs = obs_dim(self.obs_space)
        if self.w_in is None:
            self.w_in = jnp.asarray(rng.normal(0, 1.0 / max(n_obs, 1) ** 0.5,
                                                (len(self.input_neurons), n_obs)).astype(np.float32))
        if isinstance(self.action_space, gym.spaces.Discrete):
            act_dim = int(self.action_space.n)
        else:
            act_dim = int(np.prod(self.action_space.shape))
        if self.w_out is None:
            self.w_out = jnp.asarray(rng.normal(0, 1.0 / max(len(self.output_neurons), 1) ** 0.5,
                                                 (act_dim, len(self.output_neurons))).astype(np.float32))
        self.n_nodes = self.edges.n_nodes
        self.rng = rng
        self.discrete = isinstance(self.action_space, gym.spaces.Discrete)

        # Compiled ONCE per actor (shapes are fixed for its lifetime: same edges/params/w_out closed
        # over, same gains/state0/ext shapes every call) and reused on every subsequent act() call --
        # without this, every call would pay a fresh XLA compile (confirmed empirically: ~1s/env-step
        # on a 40-neuron toy net before this fix, vs. sub-ms after). `action` is passed as a traced
        # argument (not baked into a fresh Python closure) so varying its value never triggers a
        # recompile either.
        self._rollout = jax.jit(self._rollout_fn)
        if self.discrete:
            self._logp_grad = jax.jit(jax.grad(self._discrete_logp, argnums=0))
        else:
            self._logp_grad = jax.jit(jax.grad(self._continuous_logp, argnums=0))

    def init_state(self):
        return cc.init_state(self.n_nodes)

    def _ext(self, obs) -> jnp.ndarray:
        obs_vec = jnp.asarray(encode_obs(obs, self.obs_space))
        drive = self.w_in @ obs_vec
        ext = jnp.zeros(self.n_nodes).at[self.input_neurons].set(drive)
        return jnp.tile(ext, (self.k_steps, 1))

    def _rollout_fn(self, gains, state0, ext_schedule):
        """One K-step unroll from a FIXED (non-differentiated) starting state -- see module docstring:
        this is the forward, no-BPTT-across-steps design. Returns (logits_or_mean, final_carry)."""
        state0 = jax.tree_util.tree_map(jax.lax.stop_gradient, state0)
        carry, r_trace = cc.unroll(state0, ext_schedule, self.edges, self.params, gains)
        readout = r_trace[-1][self.output_neurons]
        return self.w_out @ readout, carry

    def _discrete_logp(self, gains, state0, ext, action):
        logits, _ = self._rollout_fn(gains, state0, ext)
        return jax.nn.log_softmax(logits)[action]

    def _continuous_logp(self, gains, state0, ext, action):
        mean, _ = self._rollout_fn(gains, state0, ext)
        mean = jnp.tanh(mean)
        return -0.5 * jnp.sum(((action - mean) / self.action_std) ** 2)

    def act(self, obs, state0, gains: jnp.ndarray):
        """Returns (action, grad_log_pi_wrt_gains [numpy], new_state). `gains` is a plain numpy or JAX
        array of shape [n_nodes]."""
        ext = self._ext(obs)
        gains_j = jnp.asarray(gains)
        out, carry = self._rollout(gains_j, state0, ext)

        if self.discrete:
            probs = np.asarray(jax.nn.softmax(out))
            action = int(self.rng.choice(len(probs), p=probs / probs.sum()))
            grad_log_pi = np.asarray(self._logp_grad(gains_j, state0, ext, action))
            return action, grad_log_pi, carry

        mean = np.asarray(jnp.tanh(out))
        action = mean + self.rng.normal(0, self.action_std, mean.shape)
        action = np.clip(action, self.action_space.low, self.action_space.high).astype(self.action_space.dtype)
        grad_log_pi = np.asarray(self._logp_grad(gains_j, state0, ext, jnp.asarray(action)))
        return action, grad_log_pi, carry


def default_input_output_neurons(n_nodes: int, rng: np.random.Generator,
                                  n_in: int = 8, n_out: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Fallback for graphs with no sensory/DN annotations to key off (e.g. a tiny synthetic test net):
    pick disjoint random input/output neuron sets."""
    idx = rng.permutation(n_nodes)
    return idx[:n_in], idx[n_in:n_in + n_out]
