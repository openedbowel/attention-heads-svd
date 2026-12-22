"""Simplify GPT-2 attention matrices and see how much worse its predictions get.
Usage: python gpt2_intervensi.py wikitext.txt gpt2_intervensi.json
"""
import json, sys
import numpy as np, torch
import transformers.models.gpt2.modeling_gpt2 as g2
from transformers import AutoTokenizer, AutoModelForCausalLM

N, NPAR, BATCH = 128, 64, 8
KS = [1, 2, 4, 8, 16, 32, 64, 128]
MODE = {}  # layer number -> k, or 'uniform'


def lowrank(A, k):
    U, S, Vt = torch.linalg.svd(A, full_matrices=False)
    return (U[..., :k] * S[..., None, :k]) @ Vt[..., :k, :]


def attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    if scaling is None:
        scaling = query.size(-1) ** -0.5
    w = query @ key.transpose(-1, -2) * scaling
    if attention_mask is not None:
        w = w + attention_mask
    w = w.softmax(-1)
    m = MODE.get(module.layer_idx)
    if m == 'uniform':
        n = w.shape[-1]
        w = (torch.ones(n, n).tril() / torch.arange(1, n + 1)[:, None]).expand_as(w)
    elif m is not None:
        w = lowrank(w, m)
    return (w @ value).transpose(1, 2), w


g2.eager_attention_forward = attention
tok = AutoTokenizer.from_pretrained('gpt2')
model = AutoModelForCausalLM.from_pretrained('gpt2', attn_implementation='eager').eval()

seqs = []
for t in open(sys.argv[1], encoding='utf8').read().split('\n\n'):
    ids = tok(t.strip())['input_ids']
    if len(ids) >= N:
        seqs.append(ids[:N])
    if len(seqs) == NPAR:
        break
data = torch.tensor(seqs)


@torch.no_grad()
def loss(mode):
    MODE.clear()
    MODE.update(mode)
    tot = 0.0
    for b in data.split(BATCH):
        logits = model(b, use_cache=False).logits[:, :-1]
        tot += torch.nn.functional.cross_entropy(logits.flatten(0, 1), b[:, 1:].flatten(), reduction='sum').item()
    return tot / (len(data) * (N - 1))


L = model.config.n_layer
base = loss({})
# check: our replacement is really used, and keeping everything changes nothing
assert abs(loss({l: N for l in range(L)}) - base) < 1e-3
assert loss({0: 'uniform'}) > base
print('baseline', base, flush=True)

out = dict(paragraphs=len(data), base=base, ks=KS, per_layer=[], all_layers=[], uniform=[])
for l in range(L):
    out['per_layer'].append([loss({l: k}) for k in KS])
    out['uniform'].append(loss({l: 'uniform'}))
    print('layer', l + 1, np.round(out['per_layer'][l], 3), 'uniform', round(out['uniform'][l], 3), flush=True)
    json.dump(out, open(sys.argv[2], 'w'))
out['all_layers'] = [loss({l: k for l in range(L)}) for k in KS]
out['uniform_all'] = loss({l: 'uniform' for l in range(L)})
print('semua layer', np.round(out['all_layers'], 3), 'uniform', round(out['uniform_all'], 3))
json.dump(out, open(sys.argv[2], 'w'))
