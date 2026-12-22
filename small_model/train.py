import sys, time, pickle, numpy as np, jax, jax.numpy as jnp
from model import *

steps = int(sys.argv[1]); out = sys.argv[2]
B, LR, WARM = 32, 3e-3, 100
train, val, chars = load_corpus('shakespeare.txt')
V = len(chars)
rng = np.random.default_rng(0)


def batch(data, bs, r):
    ix = r.integers(0, len(data) - N - 1, bs)
    return (jnp.array(np.stack([data[i:i + N] for i in ix])), jnp.array(np.stack([data[i + 1:i + N + 1] for i in ix])))


p = init(jax.random.PRNGKey(0), V)
m = jax.tree_util.tree_map(jnp.zeros_like, p)
v = jax.tree_util.tree_map(jnp.zeros_like, p)
tm = jax.tree_util.tree_map


@jax.jit
def step(p, m, v, t, idx, tgt, lr):
    loss, g = jax.value_and_grad(loss_fn)(p, idx, tgt)
    gn = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g)))
    g = tm(lambda x: x * jnp.minimum(1.0, 1.0 / (gn + 1e-6)), g)
    m = tm(lambda a, b: 0.9 * a + 0.1 * b, m, g)
    v = tm(lambda a, b: 0.95 * a + 0.05 * b ** 2, v, g)
    p = tm(lambda p_, m_, v_: p_ - lr * (m_ / (1 - 0.9 ** t)) / (jnp.sqrt(v_ / (1 - 0.95 ** t)) + 1e-8), p, m, v)
    return p, m, v, loss


vi, vt = batch(val, 64, np.random.default_rng(123))
eval_loss = jax.jit(loss_fn)
ckpt_steps = {0, 25, 100, 300, 600, 1000, steps}
ckpts = {}
if 0 in ckpt_steps:
    ckpts[0] = jax.device_get(p)
t0 = time.time()
log = []
for s in range(1, steps + 1):
    lr = LR * min(1.0, s / WARM) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * s / steps)))
    idx, tgt = batch(train, B, rng)
    p, m, v, loss = step(p, m, v, jnp.float32(s), idx, tgt, jnp.float32(lr))
    if s % 50 == 0 or s == steps:
        vl = float(eval_loss(p, vi, vt))
        log.append((s, float(loss), vl))
        print(f'step {s:5d} train {float(loss):.3f} val {vl:.3f}  {(time.time() - t0) / s:.3f}s/step', flush=True)
    if s in ckpt_steps:
        ckpts[s] = jax.device_get(p)
pickle.dump({'ckpts': ckpts, 'log': log, 'chars': chars}, open(out, 'wb'))
print('saved', out, 'total', round(time.time() - t0, 1), 's')
