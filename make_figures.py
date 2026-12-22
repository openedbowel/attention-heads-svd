"""Draw all the figures in the paper from the saved results."""
import json, os
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent
load = lambda p: json.loads((R / p).read_text())
wiki, shk = load('gpt2/gpt2_results_wiki.json'), load('gpt2/gpt2_results.json')
iv, toy = load('gpt2/gpt2_intervensi.json'), load('small_model/spec_results.json')
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman'], 'font.size': 8,
                     'axes.grid': True, 'grid.alpha': .25, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})

out = R / 'figures'
os.makedirs(out, exist_ok=True)

def save(fig, name):
    fig.tight_layout(); fig.savefig(out / f'{name}.png'); plt.close(fig)

# small model: during training
fig, ax = plt.subplots(figsize=(3.3, 2.2))
x = np.array(toy['steps']) + 1
for l in range(4):
    ax.plot(x, [np.mean(toy['per_step'][str(s)]['eff'][l]) for s in toy['steps']], '-o', ms=3, label=f'Layer {l + 1}')
ax.axhline(toy['base']['uniform']['eff'], ls='--', color='k', lw=.8, label='uniform')
ax.set_xscale('log'); ax.set_xlabel('training step + 1'); ax.set_ylabel('effective rank'); ax.legend(fontsize=6, ncol=2)
save(fig, 'latih')

# GPT-2: one square per head
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7))
for ax, key, title in zip(axes, ('eff', 'sink'), ('(a) Effective rank', '(b) Mean weight on the first token')):
    im = ax.imshow(wiki[key], cmap='viridis', aspect='auto')
    ax.set_xticks(range(12), range(1, 13)); ax.set_yticks(range(12), range(1, 13))
    ax.set_xlabel('head'); ax.set_ylabel('layer'); ax.set_title(title); ax.grid(False); fig.colorbar(im, ax=ax)
save(fig, 'peta')

# GPT-2: two kinds of text
fig, ax = plt.subplots(figsize=(3.3, 2.1))
for d, name, m in ((wiki, 'Wikipedia', '-o'), (shk, 'Shakespeare', '--s')):
    ax.plot(range(1, 13), np.mean(d['eff'], 1), m, ms=3, label=name)
ax.axhline(wiki['uniform_causal']['eff'], ls=':', color='k', lw=1, label='uniform')
ax.set_xticks(range(1, 13)); ax.set_xlabel('layer'); ax.set_ylabel('mean effective rank'); ax.legend(fontsize=6)
save(fig, 'teks')

# GPT-2: first-word attention vs effective rank
fig, ax = plt.subplots(figsize=(3.3, 2.2))
layer = np.repeat(np.arange(1, 13), 12)
sc = ax.scatter(np.ravel(wiki['sink']), np.ravel(wiki['eff']), c=layer, s=10, cmap='plasma')
fig.colorbar(sc, ax=ax, label='layer')
ax.set_xlabel('mean weight on the first token'); ax.set_ylabel('effective rank')
save(fig, 'sebar')

# GPT-2: after simplifying attention
fig, ax = plt.subplots(figsize=(3.3, 2.3))
ks = iv['ks']
ax.plot(ks, iv['all_layers'], 'k-s', ms=3, label='all layers')
for l in np.argsort([p[0] for p in iv['per_layer']])[::-1][:3]:
    ax.plot(ks, iv['per_layer'][l], '-o', ms=3, label=f'layer {l + 1} only')
ax.axhline(iv['base'], ls='--', color='gray', lw=.8, label='unmodified')
ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks(ks, ks); ax.set_yticks([3.5, 4, 5, 6, 7, 8], ['3.5', 4, 5, 6, 7, 8]); ax.minorticks_off()
ax.set_xlabel('retained rank k'); ax.set_ylabel('loss (nats/token)'); ax.legend(fontsize=6)
save(fig, 'intervensi')
# small model: three example heads
sp = np.load(R / 'small_model/spectra_final.npy')
eff = np.array(toy['per_step'][str(toy['steps'][-1])]['eff'])
order = np.argsort(eff, axis=None)
fig, ax = plt.subplots(figsize=(3.3, 2.3))
for flat in (order[0], order[len(order) // 2], order[-1]):
    l, h = np.unravel_index(flat, eff.shape)
    ax.semilogy(range(1, 129), sp[l, h] / sp[l, h, 0], label=f'L{l + 1}H{h + 1}')
for key, name, style in (('uniform', 'uniform', 'k--'), ('prevtoken', 'previous token', 'k:')):
    v = np.array(toy['base'][key]['sv']); ax.semilogy(range(1, 129), np.maximum(v / v[0], 1e-6), style, lw=.8, label=name)
ax.set_ylim(1e-3, 1.5); ax.set_xlabel('index i'); ax.set_ylabel('σᵢ / σ₁'); ax.legend(fontsize=6)
save(fig, 'spektrum')

# GPT-2: example attention matrices
z = np.load(R / 'gpt2/gpt2_contoh.npz')
names = [f'layer {l} head {h}' for l, h in z['heads']]
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.3))
for ax, a, name, tag in zip(axes, z['att'], names, 'abc'):
    im = ax.imshow(a[:32, :32], cmap='magma', vmin=0, vmax=1)
    ax.set_title(f'({tag}) {name}'); ax.grid(False); ax.set_xlabel('source token')
axes[0].set_ylabel('attending token')
fig.colorbar(im, ax=list(axes), shrink=.85)
fig.savefig(out / 'contoh.png'); plt.close(fig)
fig, ax = plt.subplots(figsize=(3.3, 2.1))
for v, name in zip(z['sv'], names):
    ax.semilogy(range(1, 129), v / v[0], label=name)
ax.set_ylim(1e-3, 1.5); ax.set_xlabel('index i'); ax.set_ylabel('σᵢ / σ₁'); ax.legend(fontsize=6)
save(fig, 'spektrum_gpt2')
print('done:', out)
