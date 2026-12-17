"""Extend the ladder's OpenWebText pool from 2B to 4B training tokens (2026-12-17), for SR2-NP-L8-4B.

    pip install "datasets<4" transformers numpy        # the dataset is loaded through its script, as in July
    python extend_owt_pool.py [data=/content/drive/MyDrive/semsimula_owt_gpt2/data] [work=~/owt_build]

The 2B pool (openwebtext_train_2000M.npy) is the first 2,000,000,000 tokens of one stream: Skylion007/openwebtext
in order, 50,000 documents at a time joined with a blank line, each joined chunk GPT-2-tokenised
(rebuild_owt_pool.py). On 2026-11-12 that stream reached 2,034,379,868 tokens after 1,800,000 documents, where
the rebuild stopped. This script continues the same stream, with the same procedure, from document 1,800,000 on,
and writes openwebtext_train_4000M.npy: the 2B pool followed by 2,000,000,000 tokens of the documents after it.

Three checks, each printed with its verdict; the file is written only if the first two pass.

1. The stream lines up. The chunk just before the extension (documents 1,750,000 to 1,799,999) is tokenised as
   well. Its last 2,000,000 tokens must equal openwebtext_val_2M_rebuild_fd5c.npy, the 2026-11-12 rebuild's
   validation tokens, which are the tail of the stream at document 1,800,000. If they do, the extension starts at
   the first document the 2B pool did not reach, so the two parts share no document.
2. The validation set stays out. Every run evaluates on openwebtext_val_2M.npy (token md5 132035c0...), which is
   not in the 2B pool (checked 2026-11-12) but may lie further down the stream: it is thought to be the tail of a
   4B build of July. The new tokens are searched for five 8-token pieces of it (at offsets 0, 0.5M, 1M, 1.5M and
   its end); a hit counts only if 1,000 tokens around it match too (short pieces also occur in boilerplate). At
   a confirmed hit the whole 2,000,000-token range it implies, widened by 100,000 tokens on each side, is removed,
   and the 2,000,000,000 new tokens are taken from what remains. The kept tokens are searched again.
3. The 4B file's first 2,000,000,000 tokens equal the 2B file's, compared in blocks.

The output is written on the local disk first, then copied into `data` (through the rclone mount it uploads in the
background), with openwebtext_train_4000M.json recording the document ranges, the checks and the md5s.
Peak memory is about 12 GB.
"""
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

OPTS = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
DATA = OPTS.get('data', '/content/drive/MyDrive/semsimula_owt_gpt2/data')
WORK = os.path.expanduser(OPTS.get('work', '~/owt_build'))
OLD_TOKENS = 2_000_000_000
NEW_TOKENS = int(OPTS.get('new', 2_000_000_000))
CHUNK_SIZE = 50_000
POOL_DOCS = 1_800_000                       # documents the 2026-11-12 stream used (36 chunks)
VAL_TOKENS = 2_000_000
MARGIN = 100_000
BUILD_TOKENS = NEW_TOKENS + 60_000_000     # room for a removed range; one chunk overshoots by up to ~60M anyway
VAL_TOKENS_MD5 = '132035c0a57c50bb71f7f5d2944910d6'   # openwebtext_val_2M.npy, the validation set of every run

import datasets
import transformers
from datasets import load_dataset
from transformers import AutoTokenizer

print(f'datasets {datasets.__version__}, transformers {transformers.__version__}, numpy {np.__version__}')
print(f'data: {DATA}\nwork: {WORK}', flush=True)
os.makedirs(WORK, exist_ok=True)
old_path = os.path.join(DATA, f'openwebtext_train_{OLD_TOKENS // 1_000_000}M.npy')
val_path = os.path.join(DATA, 'openwebtext_val_2M.npy')
rebuild_val_path = os.path.join(DATA, 'openwebtext_val_2M_rebuild_fd5c.npy')
total_tokens = OLD_TOKENS + NEW_TOKENS
out_name = f'openwebtext_train_{total_tokens // 1_000_000}M.npy'
out_local = os.path.join(WORK, out_name)
out_data = os.path.join(DATA, out_name)
assert not os.path.exists(out_data), f'{out_data} exists; move it away first'

old = np.load(old_path, mmap_mode='r')
assert old.dtype == np.uint16 and len(old) == OLD_TOKENS, (old.dtype, len(old))
val = np.load(val_path)
assert hashlib.md5(val.tobytes()).hexdigest() == VAL_TOKENS_MD5, 'openwebtext_val_2M.npy is not the runs\' validation set'
rebuild_val = np.load(rebuild_val_path)
assert len(val) == len(rebuild_val) == VAL_TOKENS

tok = AutoTokenizer.from_pretrained('gpt2')
ds = load_dataset('Skylion007/openwebtext', split='train', streaming=True, trust_remote_code=True)


def pieces(s, size=1_000_000):
    """s cut into pieces of about `size` characters, each cut where a non-space is followed by a space or newline."""
    out, i, n = [], 0, len(s)
    while i < n:
        j = min(i + size, n)
        while j < n and not (s[j] in ' \n' and not s[j - 1].isspace()):
            j += 1
        out.append(s[i:j])
        i = j
    return out


def encode_chunk(texts):
    """The tokens of '\\n\\n'.join(texts), as GPT-2's encode gives them for the whole string (rebuild_owt_pool.py)."""
    joined = '\n\n'.join(texts)
    ps = pieces(joined)
    assert sum(map(len, ps)) == len(joined)
    out = []
    for g in range(0, len(ps), 32):
        for ids in tok(ps[g:g + 32], add_special_tokens=False)['input_ids']:
            out.append(np.asarray(ids, dtype=np.uint16))
    return np.concatenate(out)


report = {'date': time.strftime('%Y-%m-%d'), 'source': 'Skylion007/openwebtext, streamed in order',
          'procedure': 'rebuild_owt_pool.py: 50,000 documents joined with a blank line per chunk, GPT-2 tokens',
          'versions': {'datasets': datasets.__version__, 'transformers': transformers.__version__,
                       'numpy': np.__version__},
          'part_1': f'tokens [0, {OLD_TOKENS:,}) = {os.path.basename(old_path)}, from documents [0, {POOL_DOCS:,})'}

# -- 1. skip to the chunk before the extension, tokenise it, check its tail -----------------------------------------
t0 = time.time()
it = iter(ds)
n_docs = 0
while n_docs < POOL_DOCS - CHUNK_SIZE:
    next(it)
    n_docs += 1
    if n_docs % 250_000 == 0:
        print(f'  skipped {n_docs:,} documents ({time.time() - t0:.0f}s)', flush=True)
align = encode_chunk([next(it)['text'] for _ in range(CHUNK_SIZE)])
n_docs += CHUNK_SIZE
aligned = len(align) >= VAL_TOKENS and np.array_equal(align[-VAL_TOKENS:], rebuild_val)
print(f'CHECK 1 (the stream lines up): the chunk of documents [{POOL_DOCS - CHUNK_SIZE:,}, {POOL_DOCS:,}) has '
      f'{len(align):,} tokens; its last {VAL_TOKENS:,} {"EQUAL" if aligned else "DIFFER FROM"} the rebuild\'s '
      f'validation tokens -> {"PASS" if aligned else "FAIL"}', flush=True)
report['check_1_stream_lines_up'] = bool(aligned)
assert aligned, 'the stream does not continue the 2B pool: stop; nothing is written'
del align

# -- the extension -----------------------------------------------------------------------------------------------------
buf = np.empty(BUILD_TOKENS + 100_000_000, dtype=np.uint16)
new_total, chunk = 0, []
t1 = time.time()
for example in it:
    chunk.append(example['text'])
    n_docs += 1
    if len(chunk) >= CHUNK_SIZE:
        ids = encode_chunk(chunk)
        buf[new_total:new_total + len(ids)] = ids
        new_total += len(ids)
        chunk = []
        el = time.time() - t1
        print(f'  {n_docs:,} docs  {new_total:,} new tokens  ({el:.0f}s, {new_total / el / 1e6:.2f}M tok/s, '
              f'ETA {(BUILD_TOKENS - new_total) / max(new_total / el, 1) / 60:.0f} min)', flush=True)
        if new_total >= BUILD_TOKENS:
            break
if chunk and new_total < BUILD_TOKENS:                  # only if the stream ran out first
    ids = encode_chunk(chunk)
    buf[new_total:new_total + len(ids)] = ids
    new_total += len(ids)
new = buf[:new_total]
report['extension_documents'] = [POOL_DOCS, n_docs]
print(f'extension: {new_total:,} tokens from documents [{POOL_DOCS:,}, {n_docs:,}) ({time.time() - t0:.0f}s in all)',
      flush=True)


# -- 2. keep the validation set out -------------------------------------------------------------------------------------
def find_val(arr):
    """Confirmed hits of the validation set in arr: (position in arr, offset in val)."""
    counts = np.bincount(arr[:100_000_000], minlength=65536)   # a sample is enough to pick a rare anchor
    hits = []
    for off in (0, 500_000, 1_000_000, 1_500_000, VAL_TOKENS - 8):
        probe = val[off:off + 8].astype(np.int64)
        k = int(np.argmin(counts[probe]))                # anchor on the rarest of the eight tokens
        cand = np.flatnonzero(arr == probe[k]) - k
        cand = cand[(cand >= 0) & (cand + 8 <= len(arr))]
        ok = np.ones(len(cand), dtype=bool)
        for j in range(8):
            ok &= arr[cand + j] == probe[j]
        for q in cand[ok]:
            a = max(0, off - 500)                        # 1,000 tokens around the hit, clipped to both arrays
            lo, hi = max(a, off - int(q)), min(off + 500, VAL_TOKENS, off + len(arr) - int(q))
            long_ok = np.array_equal(arr[int(q) - off + lo:int(q) - off + hi], val[lo:hi])
            print(f'    piece at val offset {off:,}: hit at {int(q):,}, 1,000-token check '
                  f'{"MATCHES" if long_ok else "differs (boilerplate)"}', flush=True)
            if long_ok:
                hits.append((int(q), off))
    return hits


hits = find_val(new)
keep = np.ones(new_total, dtype=bool)
removed = []
for q, off in hits:
    start, end = q - off, q - off + VAL_TOKENS
    lo, hi = max(0, start), min(new_total, end)
    if not np.array_equal(new[lo:hi], val[lo - start:hi - start]):
        print(f'    the range [{start:,}, {end:,}) implied by the hit at {q:,} does not match as a whole: not removed')
        continue
    a, b = max(0, start - MARGIN), min(new_total, end + MARGIN)
    keep[a:b] = False
    removed.append([a, b])
removed = sorted(set(map(tuple, removed)))
print(f'CHECK 2 (the validation set stays out): {len(removed)} range(s) found and removed {removed}', flush=True)
kept = new[keep]
del keep
assert len(kept) >= NEW_TOKENS, f'only {len(kept):,} new tokens after the removal; raise BUILD_TOKENS'
kept = kept[:NEW_TOKENS]
again = find_val(kept)
print(f'CHECK 2, again on the kept tokens: {len(again)} confirmed hit(s) -> {"PASS" if not again else "FAIL"}',
      flush=True)
report['check_2_validation_removed_ranges'] = [list(map(int, r)) for r in removed]
report['check_2_hits_after_removal'] = len(again)
assert not again, 'the validation set is still in the new tokens: nothing is written'
report['part_2'] = (f'tokens [{OLD_TOKENS:,}, {total_tokens:,}) = the first {NEW_TOKENS:,} tokens of the stream '
                    f'from document {POOL_DOCS:,} on, after the removal above')

# -- write, check 3, copy ------------------------------------------------------------------------------------------------
out = np.lib.format.open_memmap(out_local, mode='w+', dtype=np.uint16, shape=(total_tokens,))
B = 100_000_000
for s in range(0, OLD_TOKENS, B):
    out[s:s + B] = old[s:s + B]
out[OLD_TOKENS:] = kept
out.flush()
del out
chk = np.load(out_local, mmap_mode='r')
same = all(np.array_equal(chk[s:s + B], old[s:s + B]) for s in range(0, OLD_TOKENS, B))
tail_ok = np.array_equal(chk[OLD_TOKENS:], kept)
print(f'CHECK 3 (the first {OLD_TOKENS:,} tokens are the 2B pool): {"PASS" if same and tail_ok else "FAIL"}', flush=True)
report['check_3_prefix_is_2B_pool'] = bool(same and tail_ok)
assert same and tail_ok
report['md5_new_part_tokens'] = hashlib.md5(kept.tobytes()).hexdigest()
h = hashlib.md5()
with open(out_local, 'rb') as f:
    for block in iter(lambda: f.read(1 << 26), b''):
        h.update(block)
report['md5_file'] = h.hexdigest()
report['bytes'] = os.path.getsize(out_local)
print(f'{out_name}: {report["bytes"]:,} bytes, md5 {report["md5_file"]}; copying to {DATA} ...', flush=True)
shutil.copyfile(out_local, out_data)
with open(os.path.join(DATA, out_name.replace('.npy', '.json')), 'w') as f:
    json.dump(report, f, indent=1)
print(json.dumps(report, indent=1))
print(f'DONE ({(time.time() - t0) / 60:.0f} min). The copy uploads in the background: wait until '
      f'`rclone lsl gdrive:{os.path.basename(os.path.dirname(DATA.rstrip("/")))}/data` shows {report["bytes"]:,} bytes.')
