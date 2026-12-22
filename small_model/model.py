"""A very small Transformer that reads text one character at a time."""
import numpy as np, jax, jax.numpy as jnp

L, H, D, N = 4, 4, 128, 128      # layers, heads, model dim, context length
dh = D // H


def load_corpus(path):
    text = open(path).read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int32)
    split = int(0.9 * len(data))
    return data[:split], data[split:], chars


def init(key, V):
    ks = iter(jax.random.split(key, 64))

    def w(shape, s=0.02):
        return jax.random.normal(next(ks), shape) * s

    p = {'wte': w((V, D)), 'wpe': w((N, D)), 'lnf_g': jnp.ones(D), 'lnf_b': jnp.zeros(D), 'head': w((D, V)), 'layers': []}
    for _ in range(L):
        p['layers'].append({
            'ln1_g': jnp.ones(D), 'ln1_b': jnp.zeros(D),
            'wq': w((D, D)), 'wk': w((D, D)), 'wv': w((D, D)), 'wo': w((D, D), 0.02 / np.sqrt(2 * L)),
            'ln2_g': jnp.ones(D), 'ln2_b': jnp.zeros(D),
            'w1': w((D, 4 * D)), 'b1': jnp.zeros(4 * D), 'w2': w((4 * D, D), 0.02 / np.sqrt(2 * L)), 'b2': jnp.zeros(D)})
    return p


def ln(x, g, b):
    m = x.mean(-1, keepdims=True)
    v = x.var(-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + 1e-5) * g + b


MASK = jnp.tril(jnp.ones((N, N), bool))


def attn_probs(lp, x):
    B, n, _ = x.shape
    sh = lambda t: t.reshape(B, n, H, dh).transpose(0, 2, 1, 3)
    q, k, v = sh(x @ lp['wq']), sh(x @ lp['wk']), sh(x @ lp['wv'])
    s = q @ k.transpose(0, 1, 3, 2) / jnp.sqrt(dh)
    s = jnp.where(MASK[:n, :n], s, -1e9)
    return jax.nn.softmax(s, -1), v


def lowrank(A, k):
    """Keep only the k largest parts of each attention matrix."""
    U, S, Vt = jnp.linalg.svd(A, full_matrices=False)
    keep = jnp.arange(S.shape[-1]) < k
    return (U * (S * keep)[..., None, :]) @ Vt


def forward(p, idx, rank=None, return_attn=False, ovr=None):
    """Run the model. rank and ovr let us change the attention of chosen layers."""
    B, n = idx.shape
    x = p['wte'][idx] + p['wpe'][:n]
    attns = []
    for li, lp in enumerate(p['layers']):
        h = ln(x, lp['ln1_g'], lp['ln1_b'])
        A, v = attn_probs(lp, h)
        if rank is not None:
            A = lowrank(A, rank[li])
        if ovr is not None:   # 0 = keep, 1 = remove, 2 = equal weight on all earlier characters
            Un = jnp.tril(jnp.ones((n, n))) / (jnp.arange(n)[:, None] + 1.0)
            A = jnp.where(ovr[li] == 1, 0.0, jnp.where(ovr[li] == 2, Un, A))
        if return_attn:
            attns.append(A)
        x = x + (A @ v).transpose(0, 2, 1, 3).reshape(B, n, D) @ lp['wo']
        h = ln(x, lp['ln2_g'], lp['ln2_b'])
        x = x + jax.nn.gelu(h @ lp['w1'] + lp['b1']) @ lp['w2'] + lp['b2']
    x = ln(x, p['lnf_g'], p['lnf_b'])
    logits = x @ p['head']
    return (logits, attns) if return_attn else logits


def loss_fn(p, idx, tgt, rank=None, ovr=None):
    logp = jax.nn.log_softmax(forward(p, idx, rank, ovr=ovr), -1)
    return -jnp.take_along_axis(logp, tgt[..., None], -1).mean()
