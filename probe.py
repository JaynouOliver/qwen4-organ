"""Where in the model does a made-up word get its meaning?

For every "A <verb> B" line, a linear read-out guesses keep or flip from the model's state on that line alone.
The verb's meaning is defined at the top of each prompt and is random per prompt, so knowing the verb does not help.
Fitted on train_rules, scored on dev_rules. No test puzzle is used.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from extract import HOSTS
from third_party.cortex_graft_o2 import build_punctuation_delim_ids, split_clause_spans

host = sys.argv[1]
p = Path(f"cache/{host}_layers")
tok = AutoTokenizer.from_pretrained(HOSTS[host][0])
P = json.load(open("cache/puzzles_rules.json"))["sets"]
ids, off, rows = np.load(p / "ids.npy"), np.load(p / "offsets.npy"), json.load(open(p / "rows.json"))
delims = build_punctuation_delim_ids(tok)
lines = []  # set, start, end, flip
for r, (s, i) in enumerate(rows):
    t = ids[off[r]:off[r + 1]].tolist()
    for a, b in split_clause_spans(t, delims, min_tokens=2, max_clauses=400, max_tok_per_clause=20):
        txt = tok.decode(t[a:b]).strip()
        w = txt.lstrip("- ").rstrip(".").split()
        if txt.startswith("-") and '"' not in txt and " ends " not in txt and len(w) >= 3:
            lines.append((s, off[r] + a, off[r] + b, int(any(f" {v} " in txt for v in P[s][i]["flip"]))))
y = np.array([2.0 * l[3] - 1 for l in lines])
tr = np.array([l[0] == "train_rules" for l in lines])
print(f"{host}: {tr.sum()} fitting lines, {(~tr).sum()} scoring lines, flip share {np.mean(y[~tr] > 0):.2f}")
out = {}
for f in sorted(p.glob("layer_*.npy"), key=lambda f: int(f.stem[6:])):
    H = np.load(f, mmap_mode="r")
    X = np.stack([np.concatenate([np.asarray(H[a:b], np.float32).mean(0), np.asarray(H[b - 2], np.float32)]) for _, a, b, _ in lines])
    X = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-3)
    A, B = torch.tensor(X[tr]).double(), torch.tensor(X[~tr]).double()
    G = A @ A.T
    w = torch.linalg.solve(G + 0.03 * G.diagonal().mean() * torch.eye(len(G)), torch.tensor(y[tr]))
    out[int(f.stem[6:])] = float((((B @ (A.T @ w)).numpy() > 0) == (y[~tr] > 0)).mean())
    print(f"  after layer {int(f.stem[6:]):2d}: {out[int(f.stem[6:])]:.3f}", flush=True)
json.dump(out, open(f"results/probe_{host}.json", "w"))
