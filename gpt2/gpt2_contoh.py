"""Save example attention matrices for three GPT-2 heads (used in the figures)."""
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

N, HEADS = 128, [(1, 2), (5, 12), (8, 3)]  # (layer, head), counted from 1
tok = AutoTokenizer.from_pretrained('gpt2')
model = AutoModelForCausalLM.from_pretrained('gpt2', attn_implementation='eager').eval()
seqs = [i[:N] for t in open('wikitext.txt', encoding='utf8').read().split('\n\n')
        for i in [tok(t.strip())['input_ids']] if len(i) >= N][:64]
att = []
with torch.no_grad():
    for b in torch.tensor(seqs).split(8):
        a = model(b, output_attentions=True, use_cache=False).attentions
        att.append(torch.stack([a[l - 1][:, h - 1] for l, h in HEADS], 1))
att = torch.cat(att).double().numpy()  # (paragraph, head, words, words)
assert np.allclose(att.sum(-1), 1, atol=1e-4)
sv = np.linalg.svd(att, compute_uv=False).mean(0)
np.savez('gpt2_contoh.npz', sv=sv, att=att[0], heads=HEADS)
rows = np.arange(8, N)
for k, (l, h) in enumerate(HEADS):
    a = att[:, k]
    print(f'L{l}H{h} itself={a[:, rows, rows].mean():.3f} previous={a[:, rows, rows - 1].mean():.3f} first={a[:, rows, 0].mean():.3f}')
