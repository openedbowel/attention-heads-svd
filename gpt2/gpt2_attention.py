"""Measure how close each GPT-2 attention head is to low rank.
Usage: python gpt2_attention.py wikitext.txt gpt2_results_wiki.json
"""
import json, sys
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

N = 128


def metrics(A):
    s = np.linalg.svd(A, compute_uv=False)
    p = s / s.sum(-1, keepdims=True)
    eff = np.exp(-(p * np.log(p + 1e-30)).sum(-1))
    stable = (s ** 2).sum(-1) / s[..., 0] ** 2
    return eff, stable, 1 / stable


# check the formulas on matrices with a known answer
assert np.allclose(metrics(np.eye(4))[:2], 4)
assert np.allclose(metrics(np.ones((4, 4)))[:2], 1)

tok = AutoTokenizer.from_pretrained('gpt2')
model = AutoModelForCausalLM.from_pretrained('gpt2', attn_implementation='eager').eval()
paras = [t.strip() for t in open(sys.argv[1], encoding='utf8').read().split('\n\n') if len(t.strip()) > 400]

res = {k: [] for k in ('eff', 'stable', 'e1', 'sink')}
for t in paras:
    ids = tok(t, return_tensors='pt', truncation=True, max_length=N)
    if ids['input_ids'].shape[1] < N:
        continue
    with torch.no_grad():
        att = torch.stack(model(**ids, output_attentions=True).attentions)[:, 0].double().numpy()  # (layer, head, words, words)
    # check: every row adds up to 1 and nothing looks at later words
    assert np.allclose(att.sum(-1), 1, atol=1e-4) and np.abs(np.triu(att, 1)).max() < 1e-6
    for k, v in zip(('eff', 'stable', 'e1'), metrics(att)):
        res[k].append(v)
    res['sink'].append(att[:, :, 8:, 0].mean(-1))  # how much attention goes to the first word

U = np.tril(np.ones((N, N)) / (np.arange(N)[:, None] + 1))
base = dict(zip(('eff', 'stable', 'e1'), (float(x) for x in metrics(U))))
mean = {k: np.mean(v, 0) for k, v in res.items()}
n_used = len(res['eff'])
json.dump(dict(model='gpt2', n=N, paragraphs=n_used, uniform_causal=base,
               **{k: v.tolist() for k, v in mean.items()},
               eff_std=np.std(res['eff'], 0).tolist()),
          open(sys.argv[2] if len(sys.argv) > 2 else 'gpt2_results.json', 'w'))

np.set_printoptions(precision=2, suppress=True, linewidth=160)
print('paragraphs used:', n_used)
print('for comparison, equal attention:', {k: round(v, 3) for k, v in base.items()})
for k, v in mean.items():
    print(f'{k} (layer x head):\n{v}')
    print(f'{k} average per layer: {v.mean(1)}')
