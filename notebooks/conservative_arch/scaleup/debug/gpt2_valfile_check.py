"""Score a GPT-2 baseline checkpoint on several validation files with the notebook's own evaluation.

The evaluation is the GPT-2 notebook's: 40 batches of 32 windows of 512 tokens, drawn with
np.random.default_rng(42) from the validation ids, mean cross-entropy over the batches. Each batch is
run in 4 chunks of 8 rows; the chunks have equal token counts, so the mean of the chunk losses equals
the batch loss. The model class is exec'd from the notebook's model cell.

usage: python gpt2_valfile_check.py NOTEBOOK CHECKPOINT VALFILE [VALFILE ...]
"""
import json, sys, time, hashlib, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

nb_path, ck_path, val_paths = sys.argv[1], sys.argv[2], sys.argv[3:]
nb = json.load(open(nb_path))
src = next(''.join(c['source']) for c in nb['cells'] if 'class GPT2(nn.Module):' in ''.join(c['source']))
ns = {'torch': torch, 'nn': nn, 'F': F, 'math': math, 'np': np}
exec(src, ns)
ck = torch.load(ck_path, map_location='cpu', weights_only=True)
cfg = ck['config']
model = ns['GPT2'](cfg['vocab_size'], cfg['d'], cfg['n_layers'], cfg['n_heads'], cfg['d_ff'], cfg['max_len'],
                   dropout=0.0, tie_embeddings=cfg['tie_embeddings'])
missing = model.load_state_dict(ck['model_state_dict'], strict=True)
model.eval()
print(f"checkpoint step {ck['step']}, logged val_loss {ck['val_loss']:.4f} (PPL {math.exp(ck['val_loss']):.2f})", flush=True)

BATCH, BLOCK, ITERS, CHUNK = 32, 512, 40, 8
for vp in val_paths:
    ids = np.load(vp, allow_pickle=False)
    md5 = hashlib.md5(open(vp, 'rb').read()).hexdigest()
    rng = np.random.default_rng(42)
    n = len(ids) - BLOCK - 1
    losses, t0 = [], time.time()
    with torch.no_grad():
        for _ in range(ITERS):
            starts = rng.integers(0, n, size=BATCH)
            x = np.stack([ids[s:s + BLOCK] for s in starts]).astype(np.int64)
            y = np.stack([ids[s + 1:s + 1 + BLOCK] for s in starts]).astype(np.int64)
            parts = []
            for c in range(0, BATCH, CHUNK):
                _, loss = model(torch.from_numpy(x[c:c + CHUNK]), torch.from_numpy(y[c:c + CHUNK]))
                parts.append(loss.item())
            losses.append(float(np.mean(parts)))
    L = float(np.mean(losses))
    print(f"val md5 {md5[:8]} ({len(ids):,} tokens): loss {L:.4f}  PPL {math.exp(L):.2f}  ({time.time() - t0:.0f} s)", flush=True)
