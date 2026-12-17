"""Check that layer-by-layer extraction gives the same answer as running the model normally (hosts that fit in memory)."""
import json, sys
import mlx.core as mx, numpy as np
from mlx_lm import load
from extract import HOSTS
h = sys.argv[1]
m, tok = load(HOSTS[h][0])
p = f"cache/{h}/"
ids, off, hl = np.load(p + "ids.npy"), np.load(p + "offsets.npy"), np.load(p + "hlast.npy")
lm, nz = np.load(p + "lm_head.npy").astype(np.float32), np.load(p + "norm.npz")
rows = json.load(open(p + "rows.json"))
pick = np.random.default_rng(0).choice(len(rows), 24, replace=False)
same, kl = 0, []
for r in pick:
    x = mx.array(ids[off[r]:off[r + 1]])[None]
    a = np.array(m(x)[0, -1].astype(mx.float32)).astype(np.float64)
    v = hl[r].astype(np.float32)
    v = v / np.sqrt((v ** 2).mean() + nz["eps"]) * nz["w"]
    b = (lm @ v).astype(np.float64)
    la, lb = a - np.logaddexp.reduce(a), b - np.logaddexp.reduce(b)
    same += int(a.argmax() == b.argmax()); kl.append((np.exp(la) * (la - lb)).sum())
print(f"{h}: same top token {same}/{len(pick)}, mean KL {np.mean(kl):.5f} nats, max {np.max(kl):.5f}")
