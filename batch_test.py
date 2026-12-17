"""Does a prompt's state depend on what else is in the batch? Compare one prompt alone with the same prompt batched."""
import json, gc
import mlx.core as mx, numpy as np
from mlx_vlm import load
from extract import HOSTS
p = "cache/qwen4/"
ids, off = np.load(p + "ids.npy"), np.load(p + "offsets.npy")
rows = [tuple(r) for r in json.load(open(p + "rows.json"))]
get = lambda k: ids[off[rows.index(k)]:off[rows.index(k) + 1]].tolist()
a = get(("deep", 0)); n = len(a)
others = [get(("deep", i)) for i in range(1, 8)]
long = get(("long", 100))
pad = lambda xs: mx.array([x + [0] * (max(map(len, xs)) - len(x)) for x in xs])
cases = {"alone": pad([a]), "alone again": pad([a]), "alone + 1 pad": mx.array([a + [0]]), "alone + 60 pads": mx.array([a + [0] * 60]),
         "8 copies, no pads": pad([a] * 8), "batch of 8 similar": pad([a] + others), "padded to 1000": mx.array([a + [0] * (1000 - n)])}
model = load(HOSTS["qwen4"][0], lazy=True)[0].language_model
st = {k: mx.tile(model.model.embed_tokens(x), (1, 1, 4)) for k, x in cases.items()}
print("prompt length", n, " layer types (L = linear, A = attention):", "".join("L" if l.is_linear else "A" for l in model.model.layers))
print("dtype", st["alone"].dtype)
print("layer  " + "  ".join(f"{k:>18s}" for k in cases if k != "alone"))
for li in range(len(model.model.layers)):
    l = model.model.layers[li]
    for k, x in cases.items():
        pos = mx.tile(mx.arange(x.shape[1])[None, None], (3, 1, 1))
        st[k] = l(st[k], x, mask=None if l.is_linear else "causal", cache=None, position_ids=pos)
        mx.eval(st[k])
    r = np.array(st["alone"][0, :n].astype(mx.float32))
    out = []
    for k in cases:
        if k == "alone": continue
        y = np.array(st[k][0, :n].astype(mx.float32))
        c = (r * y).sum(-1) / np.linalg.norm(r, axis=-1) / np.linalg.norm(y, axis=-1)
        out.append(f"{c.mean():9.4f} {c[-1]:8.4f}")
    if li < 6 or li % 4 == 3: print(f"{li:3d} {'L' if l.is_linear else 'A'}  " + "  ".join(f"{o:>18s}" for o in out), flush=True)
    model.model.layers[li] = None; del l; gc.collect(); mx.clear_cache()
