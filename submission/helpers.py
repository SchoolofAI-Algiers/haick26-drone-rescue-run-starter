"""Pure-NumPy actor-critic MLP (shared trunk) used for training AND submission inference."""
import numpy as np

OBS_DIM, N_TASKS, N_CMD = 112, 6, 3
PEND_IDX = np.array([32 + 10 + 1 + s * 11 + 6 for s in range(N_TASKS)])  # pending flag per slot

def init_params(hidden=(256, 256), seed=0):
    r = np.random.default_rng(seed)
    h1, h2 = hidden
    def lin(i, o, s=1.0):
        return (r.standard_normal((i, o)) * s / np.sqrt(i)).astype(np.float32), np.zeros(o, np.float32)
    p = {}
    p["W1"], p["b1"] = lin(OBS_DIM, h1, np.sqrt(2))
    p["W2"], p["b2"] = lin(h1, h2, np.sqrt(2))
    p["Wp"], p["bp"] = lin(h2, N_TASKS + 1, 0.01)
    p["Wm"], p["bm"] = lin(h2, N_CMD, 0.01)
    p["bm"][0] = 0.3                                   # start with a gentle forward speed
    p["Wv"], p["bv"] = lin(h2, 1, 1.0)
    p["logstd"] = np.full(N_CMD, np.log(0.5), np.float32)
    return p

def mask_from_obs(x):
    m = np.ones((x.shape[0], N_TASKS + 1), bool)       # HOLD (last) always allowed
    m[:, :N_TASKS] = x[:, PEND_IDX] > 0.5
    return m

def forward(p, x):
    h1 = np.tanh(x @ p["W1"] + p["b1"])
    h2 = np.tanh(h1 @ p["W2"] + p["b2"])
    logits = h2 @ p["Wp"] + p["bp"]
    mean = h2 @ p["Wm"] + p["bm"]
    v = (h2 @ p["Wv"] + p["bv"])[:, 0]
    return h1, h2, logits, mean, v

def masked_logits(logits, mask):
    return np.where(mask, logits, -1e9)

def greedy_action_vector(p, obs):
    """obs (112,) -> 10-value V2 action vector (deterministic)."""
    x = np.asarray(obs, np.float32)[None]
    _, _, logits, mean, _ = forward(p, x)
    ml = masked_logits(logits, mask_from_obs(x))
    out = np.full(N_TASKS + 1 + N_CMD, 0.0, np.float32)
    out[int(np.argmax(ml[0]))] = 1.0
    out[N_TASKS + 1:] = np.clip(mean[0], -1, 1)
    return out
