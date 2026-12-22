import sys, pickle, json, numpy as np, jax, jax.numpy as jnp
from scipy.stats import spearmanr
from model import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.grid': True, 'grid.alpha': .25, 'savefig.dpi': 220, 'savefig.bbox': 'tight'})
stage = sys.argv[1]
R = pickle.load(open('run1.pkl', 'rb'))
ckpts, log = R['ckpts'], R['log']
train, val, chars = load_corpus('shakespeare.txt')
r = np.random.default_rng(123)
ix = r.integers(0, len(val) - N - 1, 64)
vi = jnp.array(np.stack([val[i:i + N] for i in ix]))
vt = jnp.array(np.stack([val[i + 1:i + N + 1] for i in ix]))
steps = sorted(ckpts)
final = steps[-1]
import os
os.makedirs('figs', exist_ok=True)


def metrics(A):
    s = np.linalg.svd(A, compute_uv=False)
    s2 = s ** 2
    stable = s2.sum(-1) / s2[..., 0]
    p = s / s.sum(-1, keepdims=True)
    eff = np.exp(-(p * np.log(p + 1e-30)).sum(-1))      # effective rank
    e1 = s2[..., 0] / s2.sum(-1)
    return s, stable, eff, e1


def get_attn(params):
    _, attns = forward(params, vi, return_attn=True)
    return [np.asarray(a, dtype=np.float64) for a in attns]


if stage == 'spec':
    res = {}
    spectra = {}
    for st in steps:
        A_l = get_attn(ckpts[st])
        eff = np.zeros((L, H)); stab = np.zeros((L, H)); e1 = np.zeros((L, H)); effsd = np.zeros((L, H))
        sink = np.zeros((L, H)); selfa = np.zeros((L, H)); prev = np.zeros((L, H)); ud = np.zeros((L, H))
        rows = np.arange(8, N)
        U = np.tril(np.ones((N, N)) / (np.arange(N)[:, None] + 1))
        for l, A in enumerate(A_l):
            s, sb, ef, en = metrics(A)
            eff[l] = ef.mean(0); effsd[l] = ef.std(0); stab[l] = sb.mean(0); e1[l] = en.mean(0)
            sink[l] = A[:, :, rows, 0].mean((0, 2)); selfa[l] = A[:, :, rows, rows].mean((0, 2)); prev[l] = A[:, :, rows, rows - 1].mean((0, 2))
            ud[l] = (np.linalg.norm(A - U, axis=(-2, -1)) / np.linalg.norm(U)).mean(0)
            if st == final:
                spectra[l] = s.mean(0)           # (H, N) mean singular values over sequences
        res[st] = dict(eff=eff, effsd=effsd, stable=stab, e1=e1, sink=sink, self=selfa, prev=prev, uniform_dist=ud)
    # simple patterns to compare against
    n = N
    U = np.tril(np.ones((n, n)) / (np.arange(n)[:, None] + 1))
    I = np.eye(n); S0 = np.zeros((n, n)); S0[:, 0] = 1
    P = np.zeros((n, n)); P[0, 0] = 1; P[np.arange(1, n), np.arange(0, n - 1)] = 1
    base = {}
    for nm, M in [('uniform', U), ('identity', I), ('sink', S0), ('prevtoken', P)]:
        s, sb, ef, en = metrics(M)
        base[nm] = dict(eff=float(ef), stable=float(sb), e1=float(en), sv=s.tolist())
    # how the result changes with text length
    A_l = get_attn(ckpts[final])
    pref = {}
    for npfx in [8, 16, 32, 64, 128]:
        row = []
        for l in range(L):
            _, _, ef, _ = metrics(A_l[l][..., :npfx, :npfx])
            row.append(float(ef.mean()))
        Un = np.tril(np.ones((npfx, npfx)) / (np.arange(npfx)[:, None] + 1))
        pref[npfx] = dict(layers=row, uniform=float(metrics(Un)[2]))
    # which measures move together
    rf = res[final]
    rho_sink = spearmanr(rf['eff'].ravel(), rf['sink'].ravel())
    rho_self = spearmanr(rf['eff'].ravel(), rf['self'].ravel())
    rho_unif = spearmanr(rf['eff'].ravel(), rf['uniform_dist'].ravel())
    out = dict(steps=steps, log=log, base=base, prefix=pref,
               corr=dict(sink=[rho_sink.statistic, rho_sink.pvalue], self=[rho_self.statistic, rho_self.pvalue], unif=[rho_unif.statistic, rho_unif.pvalue]),
               per_step={str(k): {kk: vv.tolist() for kk, vv in v.items()} for k, v in res.items()})
    json.dump(out, open('spec_results.json', 'w'))
    np.save('spectra_final.npy', np.stack([spectra[l] for l in range(L)]))

    # ---------- print summary
    np.set_printoptions(precision=2, suppress=True, linewidth=150)
    print('BASELINES (n=128):', {k: (round(v['eff'], 2), round(v['stable'], 2), round(v['e1'], 3)) for k, v in base.items()})
    for st in steps:
        print(f'step {st:5d} | mean eff.rank per layer {res[st]["eff"].mean(1)} | mean stable per layer {res[st]["stable"].mean(1)} | mean e1 per layer {res[st]["e1"].mean(1)}')
    print('\nFINAL eff rank (layer x head):\n', rf['eff'])
    print('FINAL stable rank:\n', rf['stable'])
    print('FINAL sigma1 energy fraction:\n', rf['e1'])
    print('FINAL sink score:\n', rf['sink'])
    print('FINAL self score:\n', rf['self'])
    print('FINAL prev-token score:\n', rf['prev'])
    print('FINAL dist to uniform:\n', rf['uniform_dist'])
    print('Spearman eff vs sink:', rho_sink, '\nSpearman eff vs self:', rho_self, '\nSpearman eff vs uniform-dist:', rho_unif)
    print('Prefix dependence:', json.dumps(pref))

    # ---------- figures
    cols = ['#1b6ca8', '#d95f02', '#1b9e77', '#7570b3']
    # Fig1: effective rank vs step, per layer
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for l in range(L):
        m = [res[s]['eff'][l].mean() for s in steps]
        lo = [res[s]['eff'][l].min() for s in steps]; hi = [res[s]['eff'][l].max() for s in steps]
        x = np.array(steps) + 1
        ax[0].plot(x, m, '-o', ms=3, color=cols[l], label=f'Layer {l + 1}')
        ax[0].fill_between(x, lo, hi, color=cols[l], alpha=.15)
        ms_ = [res[s]['e1'][l].mean() for s in steps]
        ax[1].plot(x, ms_, '-o', ms=3, color=cols[l], label=f'Layer {l + 1}')
    ax[0].axhline(base['uniform']['eff'], ls='--', color='k', lw=.8); ax[0].text(1.3, base['uniform']['eff'] + 1.5, 'uniform causal', fontsize=7)
    ax[0].set_xscale('log'); ax[1].set_xscale('log')
    ax[0].set_xlabel('training step + 1'); ax[0].set_ylabel('effective rank'); ax[0].legend(fontsize=6, ncol=2); ax[0].set_title('(a) Effective rank (band: min-max over heads)')
    ax[1].axhline(base['uniform']['e1'], ls='--', color='k', lw=.8)
    ax[1].set_xlabel('training step + 1'); ax[1].set_ylabel(r'$\sigma_1^2 / \sum_i \sigma_i^2$'); ax[1].set_title('(b) Energy of the first singular value')
    fig.tight_layout(); fig.savefig('figs/fig_rank_vs_step.png'); plt.close(fig)

    # Fig2: heatmaps at final
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 1.9))
    for a, (k, t) in zip(ax, [('eff', 'Effective rank'), ('stable', 'Stable rank'), ('sink', 'Mean weight on token 0')]):
        im = a.imshow(rf[k], cmap='viridis', aspect='auto')
        a.set_xticks(range(H)); a.set_xticklabels([f'H{h + 1}' for h in range(H)]); a.set_yticks(range(L)); a.set_yticklabels([f'L{l + 1}' for l in range(L)])
        for i in range(L):
            for j in range(H):
                a.text(j, i, f'{rf[k][i, j]:.1f}' if k != 'sink' else f'{rf[k][i, j]:.2f}', ha='center', va='center', color='w', fontsize=6)
        a.set_title(t); a.grid(False); fig.colorbar(im, ax=a, fraction=.046)
    fig.tight_layout(); fig.savefig('figs/fig_heatmaps.png'); plt.close(fig)

    # Fig3: spectra
    sp = np.load('spectra_final.npy')   # (L,H,N)
    flat = [(rf['eff'][l, h], l, h) for l in range(L) for h in range(H)]
    flat.sort()
    picks = [flat[0], flat[len(flat) // 2], flat[-1]]
    fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.5))
    for (e, l, h), c in zip(picks, ['#d95f02', '#7570b3', '#1b9e77']):
        s = sp[l, h]; ax.semilogy(np.arange(1, N + 1), s / s[0], color=c, label=f'L{l + 1}H{h + 1} (eff. rank {e:.1f})')
    for nm, ls in [('uniform', '--'), ('prevtoken', ':')]:
        s = np.array(base[nm]['sv']); ax.semilogy(np.arange(1, N + 1), np.maximum(s / s[0], 1e-6), ls, color='k', lw=.8, label=nm.replace('prevtoken', 'previous-token'))
    ax.set_ylim(1e-4, 1.5); ax.set_xlabel('index $i$'); ax.set_ylabel(r'$\sigma_i / \sigma_1$'); ax.legend(fontsize=5.5)
    fig.tight_layout(); fig.savefig('figs/fig_spectra.png'); plt.close(fig)

    # Fig4: scatter eff vs sink and vs uniform-dist
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for l in range(L):
        ax[0].scatter(rf['sink'][l], rf['eff'][l], color=cols[l], s=14, label=f'Layer {l + 1}')
        ax[1].scatter(rf['uniform_dist'][l], rf['eff'][l], color=cols[l], s=14)
    ax[0].set_xlabel('mean attention on token 0 ("sink score")'); ax[0].set_ylabel('effective rank'); ax[0].legend(fontsize=6)
    ax[1].set_xlabel('relative distance to uniform causal attention'); ax[1].set_ylabel('effective rank')
    fig.tight_layout(); fig.savefig('figs/fig_scatter.png'); plt.close(fig)

    # Fig5: prefix length
    fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.3))
    xs = sorted(pref)
    for l in range(L):
        ax.plot(xs, [pref[x]['layers'][l] for x in xs], '-o', ms=3, color=cols[l], label=f'Layer {l + 1}')
    ax.plot(xs, [pref[x]['uniform'] for x in xs], 'k--', lw=.8, label='uniform causal')
    ax.set_xlabel('sequence length $n$'); ax.set_ylabel('effective rank'); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig('figs/fig_prefix.png'); plt.close(fig)

elif stage == 'interv':
    p = ckpts[final]
    nv = 32
    idx, tgt = vi[:nv], vt[:nv]
    ev = jax.jit(lambda ks: loss_fn(p, idx, tgt, ks))
    base_loss = float(jax.jit(lambda: loss_fn(p, idx, tgt, None))())
    ks_list = [1, 2, 4, 8, 16, 32, 64, 128]
    out = dict(base=base_loss, ks=ks_list, per_layer={}, all_layers={})
    print('baseline loss', round(base_loss, 4), flush=True)
    for l in range(L):
        out['per_layer'][l] = []
        for k in ks_list:
            kk = [N] * L; kk[l] = k
            out['per_layer'][l].append(float(ev(jnp.array(kk, dtype=jnp.int32))))
        print('layer', l + 1, np.round(out['per_layer'][l], 4), flush=True)
    out['all_layers'] = [float(ev(jnp.array([k] * L, dtype=jnp.int32))) for k in ks_list]
    print('all layers', np.round(out['all_layers'], 4), flush=True)
    json.dump(out, open('interv_results.json', 'w'))
    cols = ['#1b6ca8', '#d95f02', '#1b9e77', '#7570b3']
    fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.4))
    for l in range(L):
        ax.plot(ks_list, out['per_layer'][l], '-o', ms=3, color=cols[l], label=f'only layer {l + 1}')
    ax.plot(ks_list, out['all_layers'], 'k-s', ms=3, label='all layers')
    ax.axhline(base_loss, color='gray', ls='--', lw=.8)
    ax.set_xscale('log', base=2); ax.set_xlabel('kept rank $k$'); ax.set_ylabel('validation loss (nats/char)'); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig('figs/fig_intervention.png'); plt.close(fig)
