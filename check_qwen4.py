"""Qwen 4 does not fit in memory, so check the streamed states by what they say: next words must make sense."""
import json
import numpy as np
from transformers import AutoTokenizer
from extract import HOSTS
import sets
p = "cache/qwen4/"
tok = AutoTokenizer.from_pretrained(HOSTS["qwen4"][0])
hl, lm, mx = np.load(p + "hlast.npy"), np.load(p + "lm_head.npy", mmap_mode="r"), np.load(p + "mixer.npz")
rows = json.load(open(p + "rows.json"))
W = np.asarray(lm).astype(np.float32)
d = W.shape[1]
def logits(h):
    s = h.astype(np.float32).reshape(4, d)
    s = s / np.sqrt((s ** 2).mean(-1, keepdims=True) + 1e-6) * (1 + mx["norm"].astype(np.float32).reshape(4, d))
    z = s.reshape(-1) @ mx["down"].astype(np.float32).T / 4
    z = z / (1 + np.exp(-z)) @ mx["up"].astype(np.float32).T
    return W @ ((1 / (1 + np.exp(-z))).reshape(4, d) * s).mean(0)
txt = {"chat_train": sets.CHAT_TRAIN + sets.CHAT_TRAIN_RAW, "chat_test": sets.CHAT_TEST}
for r, (s, i) in enumerate(rows):
    if s in txt and (s == "chat_train" or i < 8):
        x = logits(hl[r]); q = np.exp(x - x.max()); q /= q.sum()
        top = np.argsort(-x)[:4]
        print(f"{txt[s][i][-60:]!r:64s} -> " + "  ".join(f"{tok.decode([t])!r} {q[t]:.2f}" for t in top))
